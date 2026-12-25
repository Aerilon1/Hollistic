//! `docs/ml-protocol.md` names the wire fields the code sends: a kept list of the
//! ones the earlier sweep found missing (the earlier kernel facts, the splits and the sequence),
//! each as a backticked name in the doc. Add a field here when a command grows one.

const DOC: &str = include_str!("../../../../docs/ml-protocol.md");

#[test]
fn the_protocol_doc_names_the_fields_the_code_sends() {
    let fields = [
        // `ready` / `hello`
        "gpuName",
        "gpuUuid",
        "computeCap",
        "kernelArch",
        "kernelProbe",
        "pciBusId",
        "bf16",
        // `recognise`
        "split",
        "regions",
        "share",
        "precision",
        // `enhance`
        "chunks",
        "nOut",
        "chunkCount",
        "chunk",
        // `upscale`
        "sequence",
        "history",
        "replayed",
    ];
    for field in fields {
        assert!(DOC.contains(&format!("`{field}`")), "docs/ml-protocol.md does not name `{field}`");
    }
}

#[test]
fn the_upscale_sequence_and_the_ready_event_are_documented_where_they_belong() {
    let upscale = DOC.split("### `upscale`").nth(1).and_then(|t| t.split("### `restore`").next()).expect("the upscale section");
    for field in ["sequence", "after", "tag", "history", "replayed"] {
        assert!(upscale.contains(&format!("`{field}`")) || upscale.contains(&format!("{field}`")), "`{field}` is not in § upscale");
    }
    let ready = DOC.lines().find(|l| l.starts_with("| `ready`")).expect("the ready row");
    assert!(ready.contains("kernelProbe") && ready.contains("gpuName"), "{ready}");
}

/// The fields the first list only found in another row: the split plan's
/// reply fields have their own `recognise` reply row, and `enhance`'s `chunk` (the split's grid,
/// which the host sends) its own parameter row.
#[test]
fn the_split_reply_fields_and_the_sidon_chunk_have_rows_of_their_own() {
    let row = |start: &str| DOC.lines().any(|l| l.starts_with(start));
    assert!(row("| `pieces`, `regions` |"), "the recognise reply's split plan fields");
    assert!(row("| `chunk` |"), "enhance's chunk");
}
