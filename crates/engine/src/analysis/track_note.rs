//! The Track Motion finish toast names the frames the tracker was unsure of.

use super::tracking::TrackProgress;

/// The toast for a track that ran to its end (`Tracked N frame(s) in S s`, plus the frames whose
/// confidence fell below the threshold and where the first was).
pub(crate) fn finished_message(st: &TrackProgress) -> String {
    let base = format!("Tracked {} frame(s) in {:.1} s", st.done, st.elapsed);
    match st.low_from {
        Some(from) if st.low_frames > 0 => {
            format!("Tracked {} frame(s), {} below {:.0} % confidence (from frame {}) in {:.1} s", st.done, st.low_frames, st.threshold, from, st.elapsed)
        }
        _ => base,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn low_confidence_frames_are_reported() {
        let st = TrackProgress { done: 120, elapsed: 3.0, low_frames: 7, low_from: Some(88), threshold: 80.0, ..Default::default() };
        assert_eq!(finished_message(&st), "Tracked 120 frame(s), 7 below 80 % confidence (from frame 88) in 3.0 s");
    }

    #[test]
    fn a_clean_track_keeps_the_old_message() {
        let st = TrackProgress { done: 120, elapsed: 3.0, ..Default::default() };
        assert_eq!(finished_message(&st), "Tracked 120 frame(s) in 3.0 s");
    }
}
