//! Sequence names.

use effectcraft_project::Project;

pub fn unique_name(proj: &Project, base: &str) -> String {
    let mut name = base.to_string();
    let mut k = 2;
    // Chunk E review: only a number after a space is a count ("Sequence 1"); New
    // Sequence from Footage's "Shot 1.5" or "clip01" keep theirs ("Shot 1.5 2", not "Shot 1. 2").
    let stem = match base.rsplit_once(' ') {
        Some((a, n)) if !n.is_empty() && n.chars().all(|ch| ch.is_ascii_digit()) => a.trim_end(),
        _ => base,
    };
    while proj.items.values().any(|i| i.name == name) {
        name = format!("{stem} {k}");
        k += 1;
    }
    name
}
