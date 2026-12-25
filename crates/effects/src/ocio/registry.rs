use super::effects::{PROFILES, color_stabilizer, profile_converter, spec};
use super::{EffectSpec, ParamUi, Value, num, p, popup, slider};

pub fn specs() -> Vec<EffectSpec> {
    let cc = "Color Correction";
    vec![
        spec(
            "ec.color.colorstabilizer",
            "Color Stabilizer",
            cc,
            vec![
                // The pivot frame (After Effects' Set Frame button stores it).
                p("referenceFrame", "Reference Frame (s)", num(0.0), slider(-100000.0, 100000.0, 0.0, 60.0, 2)),
                p("stabilize", "Stabilize", Value::Enum(0), popup(&["Brightness", "Levels", "Curves"])),
                p("blackPoint", "Black Point", Value::Vec2([0.25, 0.75]), ParamUi::Point),
                p("midPoint", "Mid Point", Value::Vec2([0.5, 0.5]), ParamUi::Point),
                p("whitePoint", "White Point", Value::Vec2([0.75, 0.25]), ParamUi::Point),
                p("sampleSize", "Sample Size", num(5.0), slider(1.0, 100.0, 1.0, 50.0, 0)),
            ],
            color_stabilizer,
        ),
        spec(
            "ec.utility.colorprofileconverter",
            "Color Profile Converter",
            "Utility",
            vec![
                p("inputProfile", "Input Profile", Value::Enum(0), popup(PROFILES)),
                p("linearizeInputProfile", "Linearize Input Profile", Value::Bool(false), ParamUi::Checkbox),
                p("outputProfile", "Output Profile", Value::Enum(1), popup(PROFILES)),
                p("linearizeOutputProfile", "Linearize Output Profile", Value::Bool(false), ParamUi::Checkbox),
                p("intent", "Intent", Value::Enum(1), popup(&["Perceptual", "Relative Colorimetric", "Saturation", "Absolute Colorimetric"])),
                // Our built-in profiles share a zero black point and none is scene-referred, so
                // these two are kept for compatibility and do not change the result.
                p("useBlackPointCompensation", "Use Black Point Compensation", Value::Bool(true), ParamUi::Checkbox),
                p("sceneRefCompensation", "Scene-ref. Profile Compensation", Value::Enum(2), popup(&["On", "Off", "Use Project Setting"])),
            ],
            profile_converter,
        ),
    ]
}
