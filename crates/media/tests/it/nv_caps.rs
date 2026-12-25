//! The reason NVENC isn't used for a format on a GPU without its encoder.
#![cfg(windows)]

use effectcraft_media::nv_caps::{format_of, nvenc_missing};
use effectcraft_project::render_queue::OutputFormat;

/// A GPU without AV1 (the deny list's or Turing's list) gives the reason for AV1 only; an
/// unknown list and the formats NVENC doesn't apply to give none.
#[test]
fn the_reason_names_the_missing_codec() {
    let turing: Vec<OutputFormat> = ["h264", "hevc"].into_iter().filter_map(format_of).collect();
    assert_eq!(nvenc_missing(OutputFormat::Av1, Some(&turing)).as_deref(), Some("this GPU's NVENC has no AV1 encoder"));
    assert_eq!(nvenc_missing(OutputFormat::Hevc, Some(&turing)), None);
    assert_eq!(nvenc_missing(OutputFormat::Av1, None), None);
    assert_eq!(nvenc_missing(OutputFormat::ProRes, Some(&[])), None);
}
