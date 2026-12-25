//! A composition's AI options in Composition Settings: Fill frames (Off / Auto),
//! its Quality (Neural, Good, Best), Upscale (Off / Auto / Whole composition to 4K UHD / At render)
//! and the upscaling model. [`AiDraft`] rides in `CompDraft.ai`; OK sends it as the `ai` object of
//! the same `comp.new` / `comp.settings` call, so a composition keeps its options.
//!
//! The dialog's **AI** tab that edited them is gone (the options stay settable by
//! `comp.settings {ai}` and the flow code behind Fill frames stays).

use effectcraft_engine::project::Comp;
use effectcraft_engine::project::comp_ai::{Fill, FillQuality};
use serde_json::{Value, json};

/// The working copy of a composition's AI options.
#[derive(Clone, Debug, PartialEq)]
pub struct AiDraft {
    pub fill: Fill,
    /// Neural or Good.
    pub quality: FillQuality,
}

impl Default for AiDraft {
    fn default() -> Self {
        AiDraft { fill: Fill::Off, quality: FillQuality::Neural }
    }
}

impl AiDraft {
    /// The draft of a composition's stored options. A leftover upscale flag is not edited here.
    pub fn of(c: &Comp) -> AiDraft {
        match &c.ai {
            Some(a) => AiDraft { fill: a.fill, quality: a.fill_quality },
            None => AiDraft::default(),
        }
    }

    /// The `ai` object of `comp.new` / `comp.settings`.
    pub fn params(&self) -> Value {
        json!({"fill": self.fill.id(), "fillQuality": self.quality.id()})
    }
}

#[cfg(test)]
mod tests {
    use effectcraft_engine::project::comp_ai::{CompAi, Upscale};
    use effectcraft_engine::time::{FrameRate, Tick};

    use super::*;

    #[test]
    fn the_draft_reads_the_comp_and_writes_the_command_fields() {
        let mut c = Comp::new(64, 64, FrameRate::FPS_24, Tick::from_seconds_f64(1.0));
        assert_eq!(AiDraft::of(&c), AiDraft::default());
        c.ai = Some(CompAi { fill: Fill::Auto, upscale: Upscale::Render, upscale_model: "span".into(), ..CompAi::default() });
        let d = AiDraft::of(&c);
        assert_eq!(d, AiDraft { fill: Fill::Auto, quality: FillQuality::Neural });
        assert_eq!(d.params(), json!({"fill": "auto", "fillQuality": "neural"}));
        // Good round-trips.
        c.ai = Some(CompAi { fill: Fill::Auto, fill_quality: FillQuality::Good, ..CompAi::default() });
        assert_eq!(AiDraft::of(&c).params()["fillQuality"], json!("good"));
    }
}
