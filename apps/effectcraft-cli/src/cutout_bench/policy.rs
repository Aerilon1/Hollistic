//! The scripted user: after each action it scores every ground-truth frame and
//! clicks the centre of the largest error region of the worst frame (positive on missed
//! foreground, negative on kept background; Roto Brush gets the equivalent dot stroke), until the
//! clip's mean J&F reaches the target, the method takes no more prompts, or
//! [`MAX_ACTIONS`](super::metrics::MAX_ACTIONS) actions.

use std::time::Instant;

use effectcraft_effects::autocutout::score::{Click, next_click};

use super::metrics::{self, Mask};

/// What a method does with the scripted user's actions.
pub trait Subject {
    /// Apply `click` on ground-truth frame `gt` (its index among the clip's ground-truth frames);
    /// `Ok(false)`: the method takes no more prompts (the run stops there).
    fn act(&mut self, gt: usize, click: &Click) -> Result<bool, String>;
    /// The current masks of the ground-truth frames, in their order.
    fn masks(&mut self) -> Result<Vec<Mask>, String>;
}

/// One method's run on one clip.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Run {
    /// The mean J&F after each action.
    pub curve: Vec<f64>,
    /// The mean J and F after the last action.
    pub j: f64,
    pub f: f64,
    /// Seconds of compute for each action (the method's work and reading its masks back).
    pub seconds: Vec<f64>,
    /// Why the run stopped before the target, if it did.
    pub stopped: Option<String>,
    /// The method failed (an error, not the end of its prompts): its curve
    /// says nothing about how good it is.
    pub failed: bool,
}

impl Run {
    /// Seconds until the target was reached (`None`: never).
    pub fn seconds_to(&self, target: f64) -> Option<f64> {
        metrics::actions_to(&self.curve, target).map(|k| self.seconds.iter().take(k).sum())
    }

    pub fn total_seconds(&self) -> f64 {
        self.seconds.iter().sum()
    }
}

/// Run the scripted user on `subject` against `truths` (one per ground-truth frame).
pub fn run(subject: &mut dyn Subject, truths: &[Mask], target: f64, max_actions: usize) -> Run {
    let mut out = Run::default();
    let mut masks: Vec<Mask> = truths.iter().map(|t| Mask::empty(t.w, t.h)).collect();
    for _ in 0..max_actions {
        // The worst frame and its largest error.
        let scores: Vec<f64> = truths.iter().enumerate().map(|(i, t)| masks.get(i).map_or(0.0, |m| metrics::frame_score(m, t).jf())).collect();
        let Some((gt, _)) = scores.iter().enumerate().min_by(|a, b| a.1.total_cmp(b.1)) else { break };
        let (Some(truth), Some(pred)) = (truths.get(gt), masks.get(gt)) else { break };
        let Some(click) = next_click(&pred.on, &truth.on, truth.w, truth.h) else { break };
        let t0 = Instant::now();
        let step = subject.act(gt, &click).and_then(|more| subject.masks().map(|m| (more, m)));
        out.seconds.push(t0.elapsed().as_secs_f64());
        match step {
            Ok((more, m)) => {
                masks = m;
                let (j, f, jf) = metrics::clip_score(&masks, truths);
                (out.j, out.f) = (j, f);
                out.curve.push(jf);
                if !more {
                    out.stopped = Some("the method takes no more prompts".into());
                    break;
                }
                if jf >= target {
                    break;
                }
            }
            Err(e) => {
                out.seconds.pop();
                out.stopped = Some(e);
                out.failed = true;
                break;
            }
        }
    }
    out
}
