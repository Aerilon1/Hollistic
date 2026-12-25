//! Composition Settings ▸ AI: two choices a
//! composition makes for its layers without an effect, set by `comp.aiOptions`.
//!
//! - **Fill frames ▸ Auto:** every slowed or lower-rate footage / precomp layer shows AI
//!   in-betweens (the renderer treats it as Frame Blending ▸ AI while the comp's Frame Blending
//!   switch is on). A layer's own Frame Blending mode and a Flow Retime effect win.
//!   at quality Good the in-betweens are Flow Retime's Cel Synth (an implicit instance).
//! - **Upscale:** Auto (footage layers drawn larger than their pixels are upscaled by an AI model
//!   after their effects; an AI Upscale effect wins), Whole composition to 4K UHD (the command
//!   resizes the comp and stores Auto), At render (new Render Queue items get AI upscale output).
//!
//! Stored on [`crate::Comp::ai`] (left out of files while unset, so older projects and upstream
//! read them as before). It changes pixels: [`crate::Comp::same_pixels`] compares it.

use serde::{Deserialize, Serialize};

/// The composition's AI options.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct CompAi {
    pub fill: Fill,
    pub fill_quality: FillQuality,
    pub upscale: Upscale,
    /// `"auto"` (AI Engine ▸ Defaults ▸ Default upscaler) or an upscaling model id.
    pub upscale_model: String,
}

impl Default for CompAi {
    fn default() -> Self {
        CompAi { fill: Fill::Off, fill_quality: FillQuality::Neural, upscale: Upscale::Off, upscale_model: AUTO_MODEL.to_string() }
    }
}

/// [`CompAi::upscale_model`]'s Auto.
pub const AUTO_MODEL: &str = "auto";

/// Fill frames.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Fill {
    #[default]
    Off,
    Auto,
}

/// Fill frames' quality (Good: Flow Retime's Cel Synth; Best: the
/// same at Quality ▸ Best). Append only.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum FillQuality {
    #[default]
    Neural,
    /// An implicit Flow Retime (Cel Synth, Quality Good, Drawings Auto).
    Good,
    /// The implicit Flow Retime at Quality ▸ Best (the fused flow).
    Best,
}

/// Upscale.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Upscale {
    #[default]
    Off,
    Auto,
    /// Whole composition to 4K UHD: `comp.aiOptions` resizes the comp and stores [`Upscale::Auto`];
    /// a stored `Uhd` (written by hand) reads as Auto.
    Uhd,
    /// At render: new Render Queue items get AI upscale output.
    Render,
}

impl Fill {
    pub const ALL: [Fill; 2] = [Fill::Off, Fill::Auto];
    pub fn id(self) -> &'static str {
        match self {
            Fill::Off => "off",
            Fill::Auto => "auto",
        }
    }
    pub fn parse(s: &str) -> Option<Fill> {
        Fill::ALL.into_iter().find(|f| f.id().eq_ignore_ascii_case(s))
    }
}

impl FillQuality {
    pub const ALL: [FillQuality; 3] = [FillQuality::Neural, FillQuality::Good, FillQuality::Best];
    pub fn id(self) -> &'static str {
        match self {
            FillQuality::Neural => "neural",
            FillQuality::Good => "good",
            FillQuality::Best => "best",
        }
    }
    pub fn parse(s: &str) -> Option<FillQuality> {
        FillQuality::ALL.into_iter().find(|q| q.id().eq_ignore_ascii_case(s))
    }
}

impl Upscale {
    pub const ALL: [Upscale; 4] = [Upscale::Off, Upscale::Auto, Upscale::Uhd, Upscale::Render];
    pub fn id(self) -> &'static str {
        match self {
            Upscale::Off => "off",
            Upscale::Auto => "auto",
            Upscale::Uhd => "uhd",
            Upscale::Render => "render",
        }
    }
    pub fn parse(s: &str) -> Option<Upscale> {
        Upscale::ALL.into_iter().find(|u| u.id().eq_ignore_ascii_case(s))
    }
}

impl CompAi {
    /// Fill frames ▸ Auto.
    pub fn fill_auto(&self) -> bool {
        self.fill == Fill::Auto
    }

    /// Upscale ▸ Auto (a stored Whole composition to 4K UHD too: later layers get Auto).
    pub fn upscale_auto(&self) -> bool {
        matches!(self.upscale, Upscale::Auto | Upscale::Uhd)
    }

    /// `None` when every option is at its default (nothing to store).
    pub fn normalized(self) -> Option<CompAi> {
        (self != CompAi::default()).then_some(self)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use effectcraft_time::{FrameRate, Tick};

    use super::*;
    use crate::{Comp, ItemKind, Project};

    fn project() -> (Project, crate::ItemId) {
        let mut p = Project::default();
        let comp = Comp::new(1920, 1080, FrameRate::FPS_24, Tick::from_seconds_f64(2.0));
        let cid = p.add_item("Main", effectcraft_color::Label::Sandstone, None, ItemKind::Comp(comp.into()));
        (p, cid)
    }

    /// A project without AI options is written without the field and reads back to the same text.
    #[test]
    fn an_old_project_loads_and_saves_unchanged() {
        let (p, cid) = project();
        let text = p.to_file_json().unwrap();
        assert!(!text.contains("\"ai\""), "{text}");
        let q = Project::from_json(&text).unwrap();
        assert_eq!(q.comp(cid).unwrap().ai, None);
        assert_eq!(q.to_file_json().unwrap(), text);
    }

    #[test]
    fn comp_ai_round_trips() {
        let (mut p, cid) = project();
        let ai = CompAi { fill: Fill::Auto, fill_quality: FillQuality::Neural, upscale: Upscale::Render, upscale_model: "span".into() };
        p.comp_mut(cid).unwrap().ai = Some(ai.clone());
        let text = p.to_file_json().unwrap();
        assert!(text.contains("\"upscale\": \"render\"") || text.contains("\"upscale\":\"render\""), "{text}");
        let q = Project::from_json(&text).unwrap();
        assert_eq!(q.comp(cid).unwrap().ai, Some(ai));
        // A partial object (written by hand) takes the defaults for what it leaves out.
        let v: CompAi = serde_json::from_str(r#"{"fill":"auto"}"#).unwrap();
        assert_eq!(v, CompAi { fill: Fill::Auto, ..CompAi::default() });
        assert_eq!(v.upscale_model, AUTO_MODEL);
    }

    #[test]
    fn same_pixels_is_false_when_only_ai_differs() {
        let (p, cid) = project();
        let a = p.comp(cid).unwrap().clone();
        let mut b = a.clone();
        b.ai = Some(CompAi { fill: Fill::Auto, ..CompAi::default() });
        assert!(a.same_pixels(&a));
        assert!(!a.same_pixels(&b));
        assert!(!b.same_pixels(&a));
    }

    #[test]
    fn ids_parse_back_and_defaults_normalize_away() {
        for f in Fill::ALL {
            assert_eq!(Fill::parse(f.id()), Some(f));
        }
        for u in Upscale::ALL {
            assert_eq!(Upscale::parse(u.id()), Some(u));
        }
        assert_eq!(FillQuality::parse("neural"), Some(FillQuality::Neural));
        // Good (appended).
        for q in FillQuality::ALL {
            assert_eq!(FillQuality::parse(q.id()), Some(q));
        }
        assert_eq!(FillQuality::parse("GOOD"), Some(FillQuality::Good));
        assert_eq!(serde_json::to_string(&FillQuality::Good).unwrap(), "\"good\"");
        // Best appended.
        assert_eq!(FillQuality::parse("best"), Some(FillQuality::Best));
        assert_eq!(serde_json::to_string(&FillQuality::Best).unwrap(), "\"best\"");
        assert_eq!(CompAi::default().normalized(), None);
        assert!(CompAi { upscale: Upscale::Uhd, ..CompAi::default() }.upscale_auto());
        assert!(!CompAi { upscale: Upscale::Render, ..CompAi::default() }.upscale_auto());
    }
}
