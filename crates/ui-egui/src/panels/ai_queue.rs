//! AI Add-ons ▸ Details for experts ▸ Memory, the queue (it was Window ▸ AI Engine ▸ Status ▸ Queue): what the ML worker is doing now, what waits
//! for it, who keeps it loaded and how many AI frames and other AI steps wait inside Hollistic.
//!
//! The panel reads `worker_info().queue_view()` once a frame (a quiet poll the host repeats every
//! second; it never starts the worker) and passes it in. Cancel runs `ai.cancelJob` (the panel runs
//! the actions it collects through `menus::invoke`, as every button of the panel does).
//!
//! Automation ids: `aiFrames.queue.state` ("No AI jobs", "Not available in this worker version"),
//! `aiFrames.queue.order` ("This worker runs jobs in arrival order"), `aiFrames.queue.running`
//! (the running job's line) with `aiFrames.queue.cancel.0`, `aiFrames.queue.outer`
//! (a long job paused for the running one), `aiFrames.queue.row.<n>` with
//! `aiFrames.queue.cancel.<n>` (n from 1 in the order shown), `aiFrames.queue.host` and
//! `aiFrames.queue.keptBy`.

use effectcraft_engine::render::ai::{QueueRow, QueueView};
use egui::{RichText, Ui};
use serde_json::{Value, json};

use super::{heading, small};
use crate::EffectcraftApp;

/// "7 s", "2 min 05 s", "1 h 03 min".
fn span_text(ms: u64) -> String {
    let s = ms / 1000;
    match s {
        0..=59 => format!("{s} s"),
        60..=3599 => format!("{} min {:02} s", s / 60, s % 60),
        _ => format!("{} h {:02} min", s / 3600, s % 3600 / 60),
    }
}

/// "<label> · <command> · <class> · <n %> · <elapsed>" (the parts the job has).
fn running_line(r: &QueueRow) -> String {
    let mut parts = vec![r.label.clone(), r.command.clone(), r.class.clone()];
    if let Some(f) = r.fraction {
        parts.push(format!("{} %", (f.clamp(0.0, 1.0) * 100.0).round()));
    }
    if let Some(ms) = r.elapsed_ms {
        parts.push(span_text(ms));
    }
    parts.join(" · ")
}

/// "<paused label> paused for <running label>".
fn paused_line(outer: &QueueRow, running: Option<&QueueRow>) -> String {
    match running {
        Some(r) => format!("{} paused for {}", outer.label, r.label),
        None => format!("{} paused", outer.label),
    }
}

/// "<label> · <class> · waited <t>".
fn waiting_line(r: &QueueRow) -> String {
    format!("{} · {} · waited {}", r.label, r.class, span_text(r.waited_ms))
}

fn plural(n: usize, one: &str, many: &str) -> String {
    format!("{n} {}", if n == 1 { one } else { many })
}

/// "In Hollistic: 3 AI frames, 1 other AI step waiting".
fn host_line(frames: usize, steps: usize) -> String {
    format!("In Hollistic: {}, {} waiting", plural(frames, "AI frame", "AI frames"), plural(steps, "other AI step", "other AI steps"))
}

/// A state line (no job to draw under it).
fn state_line(app: &mut EffectcraftApp, ui: &mut Ui, id: &str, text: &str) {
    let r = ui.label(small(&app.tokens, text));
    app.auto.add(id, r.rect, text);
}

/// A Cancel button for job `job` (automation id `aiFrames.queue.cancel.<n>`).
fn cancel_button(app: &mut EffectcraftApp, ui: &mut Ui, n: usize, job: u64, actions: &mut Vec<(String, Value)>) {
    let r = ui.small_button("Cancel").on_hover_text("Stop this job: whatever started it sees it cancelled");
    app.auto.add(&format!("aiFrames.queue.cancel.{n}"), r.rect, "Cancel");
    if r.clicked() {
        actions.push(("ai.cancelJob".to_string(), json!({"id": job})));
    }
}

/// The Queue section. `view` is `None` while no worker runs. Cancel clicks go to `actions`.
pub fn section(app: &mut EffectcraftApp, ui: &mut Ui, view: Option<&QueueView>, actions: &mut Vec<(String, Value)>) {
    heading(ui, "Queue");
    let Some(v) = view else {
        state_line(app, ui, "aiFrames.queue.state", "No AI jobs");
        return;
    };
    if v.unsupported {
        state_line(app, ui, "aiFrames.queue.state", "Not available in this worker version");
    } else {
        if v.running.is_none() && v.waiting.is_empty() {
            state_line(app, ui, "aiFrames.queue.state", "No AI jobs");
        }
        // A long job paused at a checkpoint for the running one.
        if let Some(o) = &v.outer {
            let text = paused_line(o, v.running.as_ref());
            let l = ui.label(small(&app.tokens, &text)).on_hover_text(format!("{} (job {})", o.command, o.id));
            app.auto.add("aiFrames.queue.outer", l.rect, &text);
        }
        if let Some(r) = &v.running {
            ui.horizontal(|ui| {
                let text = running_line(r);
                let l = ui.label(&text);
                let l = match &r.message {
                    Some(m) => l.on_hover_text(m),
                    None => l,
                };
                app.auto.add("aiFrames.queue.running", l.rect, &text);
                cancel_button(app, ui, 0, r.id, actions);
            });
        }
        if !v.waiting.is_empty() {
            ui.add_space(4.0);
            ui.label(RichText::new(format!("Waiting ({})", v.waiting.len())).strong().size(12.0));
            for (i, r) in v.waiting.iter().enumerate() {
                let n = i + 1;
                ui.horizontal(|ui| {
                    let text = waiting_line(r);
                    let l = ui.label(&text).on_hover_text(format!("{} (job {})", r.command, r.id));
                    app.auto.add(&format!("aiFrames.queue.row.{n}"), l.rect, &text);
                    cancel_button(app, ui, n, r.id, actions);
                });
            }
        }
        if !v.scheduler {
            state_line(app, ui, "aiFrames.queue.order", "This worker runs jobs in arrival order");
        }
    }
    if v.interp_waiting + v.gate_waiting > 0 {
        ui.add_space(4.0);
        state_line(app, ui, "aiFrames.queue.host", &host_line(v.interp_waiting, v.gate_waiting));
    }
    if !v.kept_by.is_empty() {
        state_line(app, ui, "aiFrames.queue.keptBy", &format!("Kept loaded by: {}", v.kept_by.join(", ")));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row() -> QueueRow {
        QueueRow { id: 3, label: "Auto Captions".into(), command: "recognise".into(), class: "user".into(), ..QueueRow::default() }
    }

    #[test]
    fn spans_read_in_the_largest_units() {
        assert_eq!([0, 999, 7_400, 59_999].map(span_text), ["0 s", "0 s", "7 s", "59 s"]);
        assert_eq!([60_000, 125_000, 3_599_000].map(span_text), ["1 min 00 s", "2 min 05 s", "59 min 59 s"]);
        assert_eq!([3_600_000, 3_780_000].map(span_text), ["1 h 00 min", "1 h 03 min"]);
    }

    #[test]
    fn the_lines_name_what_a_job_has() {
        let running = QueueRow { fraction: Some(0.625), elapsed_ms: Some(41_200), ..row() };
        assert_eq!(running_line(&running), "Auto Captions · recognise · user · 63 % · 41 s");
        // No progress yet: the percentage is left out.
        assert_eq!(running_line(&QueueRow { elapsed_ms: Some(2_000), ..row() }), "Auto Captions · recognise · user · 2 s");
        assert_eq!(waiting_line(&QueueRow { waited_ms: 8_800, label: "AI frames".into(), class: "viewer".into(), ..row() }), "AI frames · viewer · waited 8 s");
        assert_eq!(host_line(3, 1), "In Hollistic: 3 AI frames, 1 other AI step waiting");
        assert_eq!(host_line(1, 0), "In Hollistic: 1 AI frame, 0 other AI steps waiting");
        let frame = QueueRow { label: "AI frames".into(), ..row() };
        assert_eq!(paused_line(&row(), Some(&frame)), "Auto Captions paused for AI frames");
        assert_eq!(paused_line(&row(), None), "Auto Captions paused");
    }
}
