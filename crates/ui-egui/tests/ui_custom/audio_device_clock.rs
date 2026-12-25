//! The audio device clock on a real device: a full output queue behind a device that
//! stopped calling back says so in the log. No window is drawn.

use effectcraft_ui_egui::audio::queue_full_message;

#[test]
fn a_full_queue_behind_a_stalled_device_names_the_device() {
    let busy = queue_full_message(96_000, Some(12));
    assert!(busy.contains("the output queue is full") && !busy.contains("stopped calling back"), "{busy}");
    let stalled = queue_full_message(96_000, Some(1500));
    assert!(stalled.contains("the audio device stopped calling back (1500 ms since its last pull)"), "{stalled}");
    let never = queue_full_message(96_000, None);
    assert!(never.contains("the audio device stopped calling back (it never pulled)"), "{never}");
}
