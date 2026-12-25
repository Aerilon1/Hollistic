//! Named Rust checks of the dialogue and round-trip workflows (registered with the
//! others in [`crate::hooks::runner`]).
//!
//! | hook | checks |
//! |---|---|
//! | `dialogue_captions` | the caption words are the scripts' words, starting within a tolerance of them |
//! | `dialogue_cut` | every Remove Silence cut lies in a scripted pause and shortens no word |
//! | `dialogue_mix` | the EQ took the hum (a tone) down by at least n dB against an earlier checkpoint's mix |
//! | `dialogue_export` | the loudness-normalised export's note, the movie's frame count and its audio against the mix |
//! | `voice_isolation_real` | the GPU tier's Voice Isolation: SI-SDR against the clean take at least 6 dB over the mix's, ECAPA speaker similarity at least the mix's |
//! | `roundtrip` | every captured frame, mix and layer is the same after save / reopen, undo-all / redo-all, an auto-save |
//! | `sequence_match` | 1720 / 1730 - two sequences (or a sequence and a literal list) have the same tracks and bars: lane, in / out within n frames, transition |
//! | `cutout_iou` | Remove Background's mask on every source frame the layer shows against the generator's alpha (W6): mean and worst IoU |
//! | `cutout_jf` | W6: the masks' mean J&F against the generator's alpha reaches 0.95 within 3 scripted clicks (the pick counted) |
//! | `beat_markers` | Detect Beats on a `beat_bed`: the bpm within 0.5 %, a marker within a frame of every beat and none elsewhere, ≥ 90 % of the downbeats |
//! | `determinism` | the sampled frames, rendered again from an empty layer cache in a shuffled order and on four threads, equal the in-order render byte for byte (W7) |
//!
//! and two hook steps: `autosave_folder` (the session's auto-save folder, a field no command
//! sets) and `audio_layers` (the layers with sound, which Remove Silence splits into new ones).

pub mod beats;
pub mod cutout;
pub mod dialogue;
pub mod roundtrip;
pub mod sequence;
pub mod signature;

use crate::workflow::Check;

fn fail(name: &str, detail: impl Into<String>) -> Vec<Check> {
    vec![Check::structure(name, false, detail)]
}
