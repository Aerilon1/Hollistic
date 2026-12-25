//! Hollistic's own project format version, `hollistic_format` in the project file,
//! inside upstream EffectCraft's project schema ([`crate::SCHEMA_VERSION`]).
//!
//! The schema belongs to EffectCraft (`craft_ecproj_format`): raising it makes upstream refuse the
//! file. This number belongs to Hollistic, which can raise it on its own. Upstream's `Project`
//! skips members it doesn't know, so it opens the file as it did before the number existed
//! (`fork_compat` lists what it then leaves out), and drops the member when it saves.
//!
//! - **0**: files saved before the number existed, by Hollistic or by upstream EffectCraft, and
//!   files a newer Hollistic wrote that upstream saved again (upstream drops the member).
//! - **1**: the first numbered format; the content is the same as 0.
//!
//! Opening ([`crate::Project::from_json_repaired`]): a number newer than [`HOLLISTIC_FORMAT`] is
//! refused, as a schema newer than `SCHEMA_VERSION` is, so this version never saves over what a
//! newer Hollistic wrote. An older number is brought up by the steps in `MIGRATIONS` (step `n`
//! turns format `n - 1` into `n`), and the project is then saved at [`HOLLISTIC_FORMAT`].
//!
//! To change the format: add a step to `MIGRATIONS`, raise [`HOLLISTIC_FORMAT`] (a compile-time
//! check keeps the two in step), and test that a file at the old number opens and a file at the
//! new one round-trips. **A step must be idempotent** (it looks at the content, not only at the
//! number): a file that upstream saved again reads as 0 although its content may already be in a
//! newer format, so every step runs again on it. If upstream can't open what the new format
//! writes (a value its enums don't have), add it to `effectcraft_engine::fork_compat`, which warns
//! when such a project is saved.

use crate::{Project, ProjectError};

/// The Hollistic project format this version writes, and the newest it opens.
pub const HOLLISTIC_FORMAT: u32 = 1;

/// One step: turns a project at format `n - 1` into format `n`. Must be idempotent (module doc).
type Step = fn(&mut Project);

/// `MIGRATIONS[i]` turns format `i` into `i + 1`.
const MIGRATIONS: &[Step] = &[from_0_to_1];

const _: () = assert!(MIGRATIONS.len() == HOLLISTIC_FORMAT as usize, "one migration step per Hollistic format after 0");

/// Format 1 only adds the number itself.
fn from_0_to_1(_: &mut Project) {}

/// Refuses a format newer than [`HOLLISTIC_FORMAT`], before a project is read or saved.
pub fn check(format: u32) -> Result<(), ProjectError> {
    if format > HOLLISTIC_FORMAT {
        return Err(ProjectError::Invalid(format!(
            "it was saved by a newer Hollistic (project format {format}; this version opens format {HOLLISTIC_FORMAT} and older). Open it with that version"
        )));
    }
    Ok(())
}

/// Brings a project read from a file up to [`HOLLISTIC_FORMAT`]; refuses a newer one.
pub fn migrate(p: &mut Project) -> Result<(), ProjectError> {
    migrate_with(p, MIGRATIONS)
}

fn migrate_with(p: &mut Project, steps: &[Step]) -> Result<(), ProjectError> {
    let newest = u32::try_from(steps.len()).unwrap_or(u32::MAX);
    if p.hollistic_format > newest {
        check(p.hollistic_format)?;
        return Err(ProjectError::Invalid(format!("project format {} is newer than this version opens ({newest})", p.hollistic_format)));
    }
    let from = usize::try_from(p.hollistic_format).unwrap_or(usize::MAX);
    for step in steps.iter().skip(from) {
        step(p);
    }
    p.hollistic_format = newest;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The project file's text without its `hollistic_format` member: a file from before it, or
    /// one upstream EffectCraft saved.
    fn without_format(text: &str) -> String {
        let mut v: serde_json::Value = serde_json::from_str(text).unwrap();
        assert!(v.as_object_mut().unwrap().remove("hollistic_format").is_some(), "{text}");
        serde_json::to_string_pretty(&v).unwrap()
    }

    #[test]
    fn new_projects_are_at_the_current_format_and_round_trip() {
        let p = Project::default();
        assert_eq!(p.hollistic_format, HOLLISTIC_FORMAT);
        let text = p.to_file_json().unwrap();
        assert!(text.contains(&format!("\"hollistic_format\": {HOLLISTIC_FORMAT}")), "{text}");
        let back = Project::from_json(&text).unwrap();
        assert_eq!(back, p);
        assert_eq!(back.to_file_json().unwrap(), text, "saved again byte for byte");
    }

    #[test]
    fn files_without_the_number_open_and_are_brought_up() {
        let p = Project::default();
        let old = without_format(&p.to_file_json().unwrap());
        assert_eq!(serde_json::from_str::<Project>(&old).unwrap().hollistic_format, 0, "an absent number reads as 0");
        let back = Project::from_json(&old).unwrap();
        assert_eq!(back.hollistic_format, HOLLISTIC_FORMAT);
        assert_eq!(back, p, "format 1 changes nothing but the number");
        assert!(back.to_file_json().unwrap().contains("\"hollistic_format\""), "saved at the current format");
    }

    #[test]
    fn a_newer_format_is_refused_on_open_and_on_save() {
        let newer = Project { hollistic_format: HOLLISTIC_FORMAT + 1, ..Project::default() };
        let text = Project::default()
            .to_file_json()
            .unwrap()
            .replace(&format!("\"hollistic_format\": {HOLLISTIC_FORMAT}"), &format!("\"hollistic_format\": {}", newer.hollistic_format));
        let e = Project::from_json(&text).unwrap_err().to_string();
        assert!(e.contains("saved by a newer Hollistic") && e.contains(&format!("format {}", HOLLISTIC_FORMAT + 1)), "{e}");
        let e = newer.to_file_json().unwrap_err().to_string();
        assert!(e.contains("saved by a newer Hollistic"), "{e}");
    }

    #[test]
    fn a_hostile_number_is_an_error_not_a_crash() {
        let text = Project::default().to_file_json().unwrap();
        for bad in ["-1", "4294967296", "1.5", "\"1\"", "null"] {
            let t = text.replace(&format!("\"hollistic_format\": {HOLLISTIC_FORMAT}"), &format!("\"hollistic_format\": {bad}"));
            assert!(Project::from_json(&t).is_err(), "{bad}");
        }
        let t = text.replace(&format!("\"hollistic_format\": {HOLLISTIC_FORMAT}"), &format!("\"hollistic_format\": {}", u32::MAX));
        assert!(Project::from_json(&t).is_err());
    }

    /// Upstream EffectCraft reads the envelope with `craft_ecproj_format` and the project with a
    /// `Project` that skips members it doesn't know: the number doesn't stop either.
    #[test]
    fn upstream_reads_a_file_with_the_number() {
        let text = Project::default().to_file_json().unwrap();
        let head = craft_ecproj_format::Head::read(&text).unwrap();
        assert_eq!(head.schema, crate::SCHEMA_VERSION);
        #[derive(serde::Deserialize)]
        #[allow(dead_code)]
        struct UpstreamProject {
            schema: u32,
            settings: serde_json::Value,
            items: serde_json::Value,
            next_id: u64,
        }
        let upstream: UpstreamProject = serde_json::from_str(&text).unwrap();
        assert_eq!(upstream.schema, crate::SCHEMA_VERSION);
    }

    #[test]
    fn the_steps_after_the_files_format_run_in_order() {
        fn one(p: &mut Project) {
            p.next_id = p.next_id * 10 + 1;
        }
        fn two(p: &mut Project) {
            p.next_id = p.next_id * 10 + 2;
        }
        fn three(p: &mut Project) {
            p.next_id = p.next_id * 10 + 3;
        }
        let steps: &[Step] = &[one, two, three];
        for (from, after) in [(0, 123), (1, 23), (2, 3), (3, 0)] {
            let mut p = Project { hollistic_format: from, next_id: 0, ..Project::default() };
            migrate_with(&mut p, steps).unwrap();
            assert_eq!((p.next_id, p.hollistic_format), (after, 3), "from {from}");
        }
        let mut p = Project { hollistic_format: 4, ..Project::default() };
        assert!(migrate_with(&mut p, steps).is_err(), "newer than the steps know");
    }
}
