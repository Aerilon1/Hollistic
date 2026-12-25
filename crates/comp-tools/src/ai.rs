//! Composition Settings ▸ AI (`comp.aiOptions`) without the session: the options a call sets, the
//! model a choice resolves to, and the Render Queue's default for At render. The patch is parsed
//! from command parameters in the engine (`commands/comp_ai.rs`).

use effectcraft_effects::ai_auto::{self, AutoKind};
use effectcraft_ml_protocol::{DEFAULT_UPSCALE_MODEL, UPSCALE_MODELS};
use effectcraft_project::Comp;
use effectcraft_project::comp_ai::{AUTO_MODEL, CompAi, Fill, FillQuality, Upscale};
use effectcraft_project::render_queue::OutputUpscale;

/// The 4K UHD frame size.
pub const UHD: (u32, u32) = (3840, 2160);

/// The options a call sets (the others keep their value).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AiPatch {
    pub fill: Option<Fill>,
    pub fill_quality: Option<FillQuality>,
    pub upscale: Option<Upscale>,
    pub model: Option<String>,
}

impl AiPatch {
    pub fn is_empty(&self) -> bool {
        *self == AiPatch::default()
    }

    /// Whole composition to 4K UHD is asked.
    pub fn uhd(&self) -> bool {
        self.upscale == Some(Upscale::Uhd)
    }

    /// Set on `c`: 4K UHD is stored as Auto (the resize is the caller's); options all at their
    /// defaults leave nothing stored.
    pub fn apply(&self, c: &mut Comp) {
        let mut a = c.ai.take().unwrap_or_default();
        if let Some(f) = self.fill {
            a.fill = f;
        }
        if let Some(q) = self.fill_quality {
            a.fill_quality = q;
        }
        if let Some(u) = self.upscale {
            // Auto, 4K and At render are retired. They store Off. Fill is unchanged.
            a.upscale = match u {
                Upscale::Off => Upscale::Off,
                Upscale::Auto | Upscale::Uhd | Upscale::Render => Upscale::Off,
            };
        }
        if let Some(m) = &self.model {
            a.upscale_model = m.clone();
        }
        c.ai = a.normalized();
    }
}

/// The model that runs for a choice: a known model as it is, Auto what AI Engine ▸ Defaults
/// resolves to. Classic (no AI) as it is too, and what Auto means when no upscaler
/// is installed (`ai_upscale::auto_model_of`); a resolver answer that isn't an upscaler: the
/// default upscaler.
pub fn resolved_model(choice: &str) -> String {
    if is_upscaler(choice) {
        return choice.to_string();
    }
    let id = effectcraft_effects::ai_upscale::auto_model_of(ai_auto::resolve(AutoKind::Upscale));
    if is_upscaler(&id) { id } else { DEFAULT_UPSCALE_MODEL.to_string() }
}

/// Whether `id` names an upscaler a step, a comp or an output may use: one of the
/// worker's ([`UPSCALE_MODELS`]) or Classic (no AI), which runs without the worker.
pub fn is_upscaler(id: &str) -> bool {
    UPSCALE_MODELS.contains(&id) || effectcraft_effects::ai_upscale::is_classic_id(id)
}

/// The upscalers [`is_upscaler`] knows, for error messages ("compact, …, classic").
pub fn upscaler_list() -> String {
    let mut v: Vec<&str> = UPSCALE_MODELS.to_vec();
    v.push(effectcraft_effects::ai_upscale::CLASSIC.0);
    v.join(", ")
}

/// The upscale model choice stored on `c` (Auto when it has no options).
pub fn model_of(c: &Comp) -> String {
    c.ai.as_ref().map_or_else(|| AUTO_MODEL.to_string(), |a| a.upscale_model.clone())
}

/// What At render gives a new Render Queue item of `c`: AI upscale output to 4K UHD (factor 2 up
/// to a 2× step from the comp's longer side, else 4). `None`: the option isn't At render, or the
/// comp is 4K UHD or larger already.
pub fn render_upscale(_c: &Comp) -> Option<OutputUpscale> {
    // At render no longer stamps a queue item. Render Settings carries the export upscale.
    None
}

/// Whether `c` has options stored (for the save note: upstream opens the project without them).
pub fn has_options(c: &Comp) -> bool {
    c.ai.as_ref().is_some_and(|a| *a != CompAi::default())
}
