//! The named constants the retime bench's sweeps tune: one
//! [`Tuning`] that the stages read for their defaults, so `retime-bench sweep` can move them and
//! a frozen winner is one edit of [`Tuning::DEFAULT`].
//!
//! - The fail-safe hold: its rule ([`HoldRule`]: the flow's confidence, or how much Cel Synth's
//!   two splats disagree), its threshold (Flow Retime's Hold Below Confidence) and whether the
//!   held tiles grow by a tile (the 3 × 3 dilation) or only by the feathered seam.
//! - Cel Synth's look: Line Layer and Palette Snap (ΔE76) for new instances.
//! - The occlusion rule of the Good flow without Tracking Prep ▸ Lines (the strict round trip,
//!   [`crate::OccOpts::on`], or Sundaram's plain rule) and Tracking Prep for new instances.
//!
//! [`Tuning::DEFAULT`] is what the app runs: the bench's untuned rows, the effect's parameter
//! defaults and [`SynthOpts::default`] all come from it. A sweep's trial is a JSON object of
//! these fields (camelCase) over the defaults ([`Tuning::with`]).

use serde::{Deserialize, Serialize};

use crate::estimate::FlowOpts;
use crate::structure::Prep;
use crate::synth::SynthOpts;

/// The fail-safe hold's rule: which tiles are unmatchable.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum HoldRule {
    /// A tile whose mean flow confidence (each pixel's better direction) is below
    /// the threshold.
    #[default]
    Confidence,
    /// A tile where Cel Synth's forward and backward splats disagree: the mean agreement
    /// `exp(−(d / DISAGREE_SIGMA)²)` of the pixels both reach (`d`: the largest colour
    /// difference of the two sides) below the threshold (FLOW decision 15, option 3). Motion
    /// Weighted, which has no splats, keeps [`HoldRule::Confidence`].
    Disagreement,
}

/// The colour difference (premultiplied, 0..1 per channel) at which two splats
/// agree to `exp(−1)` under [`HoldRule::Disagreement`].
pub const DISAGREE_SIGMA: f32 = 0.1;

/// The tunable constants (module docs).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default, deny_unknown_fields)]
pub struct Tuning {
    /// The fail-safe hold's rule.
    pub hold_rule: HoldRule,
    /// Hold Below Confidence (0: never hold).
    pub hold_below: f32,
    /// The held tiles grow by one tile (a 3 × 3 dilation) before the feathered seam.
    pub hold_dilate: bool,
    /// Cel Synth's Line Layer for new instances.
    pub line_layer: bool,
    /// Cel Synth's Palette Snap (ΔE76; 0: off) for new instances.
    pub palette_snap: f32,
    /// The strict round trip ([`crate::OccOpts::on`]) for flows without Tracking Prep ▸ Lines too (Lines
    /// always has it).
    pub strict_occ: bool,
    /// The strict round trip's multiple of Sundaram's threshold (the 20 ×;
    /// [`crate::OccOpts::on`] reads it).
    pub occ_scale: f32,
    /// Tracking Prep for new instances.
    pub tracking_prep: Prep,
}

impl Default for Tuning {
    fn default() -> Self {
        Tuning::DEFAULT
    }
}

impl Tuning {
    /// What the app runs, frozen from the sweeps: the hold by
    /// [`HoldRule::Disagreement`] (the threshold and dilation kept), Palette Snap ΔE 12 (was
    /// 6), the strict round trip for every flow (Lines only) and Tracking Prep ▸ Lines for
    /// new instances (None). Line Layer stays on.
    pub const DEFAULT: Tuning = Tuning {
        hold_rule: HoldRule::Disagreement,
        hold_below: 0.35,
        hold_dilate: true,
        line_layer: true,
        palette_snap: 12.0,
        strict_occ: true,
        occ_scale: 20.0,
        tracking_prep: Prep::Lines,
    };

    /// These settings with the fields of `patch` (a JSON object of camelCase field names) over
    /// them; an unknown field or a value of the wrong type is an error naming it.
    pub fn with(&self, patch: &serde_json::Value) -> Result<Tuning, String> {
        let mut v = serde_json::to_value(self).map_err(|e| e.to_string())?;
        let (Some(base), Some(p)) = (v.as_object_mut(), patch.as_object()) else { return Err("a tuning patch is a JSON object".into()) };
        for (k, x) in p {
            base.insert(k.clone(), x.clone());
        }
        serde_json::from_value(v).map_err(|e| format!("tuning: {e}"))
    }

    /// The Good flow's options with Tracking Prep `prep` under these settings
    /// ([`FlowOpts::prepped`], plus the strict round trip when [`Tuning::strict_occ`]).
    pub fn flow_opts_for(&self, prep: Prep) -> FlowOpts {
        let mut o = FlowOpts::prepped_occ(prep, self.strict_occ);
        if o.occ.enabled() && self.occ_scale.is_finite() && self.occ_scale > 0.0 {
            o.occ.round_trip_scale = self.occ_scale;
        }
        o
    }

    /// [`Tuning::flow_opts_for`] at [`Tuning::tracking_prep`].
    pub fn flow_opts(&self) -> FlowOpts {
        self.flow_opts_for(self.tracking_prep)
    }

    /// Cel Synth's options for images `k` times the working size ([`SynthOpts::scaled`]) with
    /// this hold and look.
    pub fn synth_opts(&self, k: f64) -> SynthOpts {
        SynthOpts { hold_rule: self.hold_rule, hold_dilate: self.hold_dilate, ..SynthOpts::scaled(self.hold_below, k) }
            .with_cel(self.line_layer, self.palette_snap)
    }
}
