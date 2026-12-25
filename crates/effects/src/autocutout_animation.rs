//! Remove Background on animation and Roto Brush 4.0.
//!
//! - **Animation Assist** [Auto, On, Off]: on an anchor's first decode the animation matte model's
//!   foreground (isnet-anime, `crate::ai_matte`) inside the object's box (else the matte's parts
//!   under its positive points) goes to SAM 2.1 as its mask prompt with the points
//!   (`effectcraft_track::cutout::animation`). Auto: on when the shot looks like animation (the
//!   per-shot verdict, [`crate::autocutout::edges::shot_verdict`]).
//! - **Auto ▾ All Characters** ([`characters_of`]): one object per character the matte finds.
//! - **Roto Brush 4.0's engine** ([`set_roto_engine`]): Roto Brush's `MaskModel` over Auto
//!   Cutout's model (the renderer's `cutout_fallback::SamMaskModel`, installed by the engine).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, PoisonError, RwLock};

use effectcraft_keyframe::Value;
use effectcraft_raster::Image;
use effectcraft_segment::MaskModel;
pub use effectcraft_track::cutout::animation::{Character, MIN_SHARE};

use super::edges::Verdict;
use super::{Anchor, Params};
use crate::warp_stab::param;

/// Animation Assist (append-only: the index is saved; Auto first).
pub const ANIMATION_ASSIST: [&str; 3] = ["Auto", "On", "Off"];
/// The animation matte model (the ML worker's `segment` model).
pub const ANIMATION_MODEL: &str = "isnet-anime";

/// The instance's Animation Assist: `Some(on)` chosen, `None` Auto.
pub fn assist_pick(params: &Params) -> Option<bool> {
    match param(params, "animeAssist").map(Value::as_enum).unwrap_or(0) {
        1 => Some(true),
        2 => Some(false),
        _ => None,
    }
}

/// What Animation Assist means for an instance now.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Assist {
    pub on: bool,
    pub auto: bool,
    /// The shot's verdict Auto went by (`None`: chosen, or no frame read yet).
    pub verdict: Option<Verdict>,
}

impl Assist {
    /// The Auto popup's closed text: "Auto: On (animation)" (translations tabled).
    pub fn auto_text(&self) -> String {
        let state = if self.on { "On" } else { "Off" };
        match self.verdict {
            Some(v) if v.animation() => format!("Auto: {state} (animation)"),
            Some(_) => format!("Auto: {state} (live action)"),
            None => format!("Auto: {state}"),
        }
    }

    /// The Auto popup's tooltip.
    pub fn tip(&self) -> String {
        match self.verdict {
            Some(v) => format!(
                "{}: {:.0} % flat colour, {:.1} % ink lines",
                if v.animation() {
                    "looks like animation, so the animation matte guides each first click"
                } else {
                    "looks like live action: no animation matte"
                },
                v.flat * 100.0,
                v.lines * 100.0
            ),
            None => "on when the shot looks like animation".into(),
        }
    }
}

/// Animation Assist for `pick` ([`assist_pick`]) on a shot whose verdict is `verdict`: Auto is on
/// for animation only (and off while no frame was read).
pub fn resolve(pick: Option<bool>, verdict: Option<Verdict>) -> Assist {
    match pick {
        Some(on) => Assist { on, auto: false, verdict: None },
        None => Assist { on: verdict.is_some_and(|v| v.animation()), auto: true, verdict },
    }
}

/// Animation Assist for `pick` on source frame `frame` of `host`'s layer: Auto reads the verdict of
/// the frames around it (per anchor, so each shot of a mixed clip gets its own
/// answer; the detector, kept) only then.
pub fn assisted(pick: Option<bool>, host: &dyn crate::EffectHost, frame: i64) -> Assist {
    if pick.is_some() {
        return resolve(pick, None);
    }
    let verdict = host.source_frame_at(frame).and_then(|sf| super::edges::verdict_near(host, &sf));
    resolve(None, verdict)
}

fn assists() -> &'static Mutex<HashMap<u64, Assist>> {
    static A: OnceLock<Mutex<HashMap<u64, Assist>>> = OnceLock::new();
    A.get_or_init(Default::default)
}

/// Note what instance `uid`'s last decode resolved Animation Assist to (the Auto popup's text).
pub fn note_assist(uid: u64, a: Assist) {
    let mut m = assists().lock().unwrap_or_else(PoisonError::into_inner);
    if m.len() > 4096 {
        m.clear();
    }
    m.insert(uid, a);
}

/// What instance `uid`'s last decode resolved Animation Assist to.
pub fn last_assist(uid: u64) -> Option<Assist> {
    assists().lock().unwrap_or_else(PoisonError::into_inner).get(&uid).copied()
}

/// [`frame_matte`]'s error when the animation matte model isn't on this PC.
pub const NOT_INSTALLED: &str = "finding drawn characters needs the AI matte add-on (Help ▸ AI Add-ons)";

/// The animation matte of `frame` (the frame's size, 0..1): from `ai_matte`'s cache, else made now
/// and cached only with `keep` (a frame read without a failed AI step keeps nothing).
pub fn frame_matte(frame: &Image, keep: bool) -> Result<Arc<crate::ai_matte::Matte>, String> {
    let Some(m) = crate::ai_matte::matter() else {
        return Err("the animation matte needs the AI runtime (Help ▸ AI Add-ons)".into());
    };
    // Asked before the model runs: a run without its files marks the whole decode as failed, and
    // a click on a drawn character then gave nothing at all where it can go without the hint.
    if !m.installed(ANIMATION_MODEL) {
        return Err(NOT_INSTALLED.into());
    }
    crate::ai_matte::matte_map_kept(ANIMATION_MODEL, frame, keep)
        .ok_or_else(|| "the animation matte failed (Help > AI Add-ons > Details for experts shows why)".into())
}

/// The assist's mask prompt for `anchor` on a `size` frame from its matte `m` (`None`: the
/// anchor points at no part of the matte).
pub fn prior_for(anchor: &Anchor, m: &crate::ai_matte::Matte, size: (u32, u32)) -> Option<Vec<f32>> {
    let positives: Vec<[f32; 2]> = anchor.points.iter().filter(|p| p.positive).map(|p| [p.x, p.y]).collect();
    effectcraft_track::cutout::animation::prior(&m.data, m.width as usize, m.height as usize, &anchor.boxes, &positives, size)
}

/// Auto ▾ All Characters: the characters on `frame` (a `size` source frame), largest first.
pub fn characters_of(m: &crate::ai_matte::Matte, size: (u32, u32)) -> Vec<Character> {
    effectcraft_track::cutout::animation::characters(&m.data, m.width as usize, m.height as usize, size, MIN_SHARE)
}

// ---------------------------------------------------------------- Roto Brush 4.0

/// What makes Roto Brush 4.0's model for Roto Brush's Quality index (`None`: Remove Background's model
/// isn't installed: the classic engine, as 2.0 / 3.0 without a trained model).
pub type RotoEngine = fn(quality: u32) -> Option<Arc<dyn MaskModel>>;

fn engine_slot() -> &'static RwLock<Option<RotoEngine>> {
    static S: OnceLock<RwLock<Option<RotoEngine>>> = OnceLock::new();
    S.get_or_init(|| RwLock::new(None))
}

/// Install Roto Brush 4.0's engine (the engine installs the renderer's at start).
pub fn set_roto_engine(f: Option<RotoEngine>) {
    *engine_slot().write().unwrap_or_else(PoisonError::into_inner) = f;
}

/// Roto Brush 4.0's model for Quality index `quality` (`crate::roto::model_for`'s Version 4.0 line).
pub fn roto_engine(quality: u32) -> Option<Arc<dyn MaskModel>> {
    let f = *engine_slot().read().unwrap_or_else(PoisonError::into_inner);
    f.and_then(|f| f(quality))
}
