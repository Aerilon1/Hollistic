//! Hollistic: what an effect starts with when the user adds it to a clip.
//!
//! Many effects are neutral at their defaults (a blur of 0, a wipe at 0 %), so adding one changed
//! nothing and looked broken. When the interface adds an effect it asks for a visible start
//! (`effect.apply {starter: true}`): [`apply`] then sets the values of [`STARTERS`]. The defaults
//! themselves stay as they were: scripts, presets, saved projects and **Reset** still get the
//! neutral effect. Correction tools (Levels, Curves, Hue/Saturation …) are not listed: they are
//! meant to start neutral.
//!
//! [`place_in_time`] is for every new instance: effects that count from a time get the clip's, so
//! they start with a trimmed clip and not with its source file.

use effectcraft_keyframe::Value;
use effectcraft_project::PropGroup;

/// The start time parameter of [`place_in_time`]'s effects (seconds of layer time).
pub const START_TIME: &str = "startTime";

/// A starting value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Start {
    Num(f64),
    /// Pixels on a 1080-line layer, in proportion on another.
    Px(f64),
    On(bool),
    Pick(u32),
    /// A point, as fractions of the layer size.
    At([f64; 2]),
    Colour([f64; 4]),
}
use Start::{At, Colour, Num, On, Pick, Px};

/// Effect id → the parameters it starts with (the others keep their defaults).
#[rustfmt::skip]
pub const STARTERS: &[(&str, &[(&str, Start)])] = &[
    ("ec.audio.distortion", &[("volume", Num(3.0))]),
    ("ec.audio.pitch", &[("semitones", Num(-4.0))]),
    ("ec.audio.stereowidth", &[("width", Num(150.0))]),
    ("ec.blur.bokeh", &[("extras/edges", Pick(1))]),
    ("ec.blur.channel", &[("redBlurriness", Px(60.0))]),
    ("ec.blur.directional", &[("length", Px(60.0))]),
    ("ec.blur.fastbox", &[("radius", Px(20.0)), ("repeatEdge", On(true))]),
    ("ec.blur.gaussian", &[("blurriness", Px(40.0)), ("repeatEdge", On(true))]),
    ("ec.blur.sharpen", &[("amount", Num(60.0))]),
    ("ec.blur.unsharp", &[("amount", Num(120.0)), ("radius", Px(3.0))]),
    ("ec.channel.minimax", &[("radius", Px(6.0))]),
    ("ec.color.cccoloroffset", &[("redPhase", Num(60.0))]),
    ("ec.color.changetocolor", &[("toleranceGroup/hue", Num(15.0)), ("softness", Num(10.0))]),
    ("ec.color.colorlink", &[("blendingMode", Pick(4)), ("opacity", Num(60.0))]),
    ("ec.color.leavecolor", &[("amount", Num(100.0)), ("tolerance", Num(25.0)), ("edgeSoftness", Num(15.0))]),
    ("ec.color.vibrance", &[("vibrance", Num(60.0))]),
    ("ec.distort.bulge", &[("hradius", Px(300.0)), ("vradius", Px(300.0))]),
    ("ec.distort.ccbender", &[("amount", Num(20.0))]),
    ("ec.distort.ccbendit", &[("bend", Num(20.0))]),
    ("ec.distort.ccgriddler", &[("horizontalScale", Num(80.0)), ("verticalScale", Num(80.0)), ("rotation", Num(12.0)), ("cutTiles", On(true))]),
    ("ec.distort.cclens", &[("size", Num(100.0))]),
    ("ec.distort.ccslant", &[("slant", Num(25.0))]),
    ("ec.distort.offset", &[("shift", At([0.75, 0.5]))]),
    ("ec.distort.opticscompensation", &[("fieldOfView", Num(80.0))]),
    ("ec.distort.polar", &[("interpolation", Num(100.0))]),
    ("ec.distort.spherize", &[("radius", Px(350.0))]),
    ("ec.distort.twirl", &[("angle", Num(90.0))]),
    ("ec.distort.warp", &[("bend", Num(40.0))]),
    ("ec.generate.ccgluegun", &[("strokeWidth", Px(120.0))]),
    ("ec.generate.checkerboard", &[("width", Px(120.0)), ("blendingMode", Pick(4)), ("opacity", Num(50.0))]),
    ("ec.generate.circle", &[("radius", Px(200.0)), ("blendingMode", Pick(1))]),
    ("ec.generate.ellipse", &[("width", Px(500.0)), ("height", Px(500.0)), ("compositeOnOriginal", On(true))]),
    ("ec.generate.grid", &[("width", Px(120.0)), ("border", Px(4.0)), ("blendingMode", Pick(1))]),
    ("ec.generate.paintbucket", &[("tolerance", Num(40.0))]),
    ("ec.generate.scribble", &[("composite", Pick(0))]),
    ("ec.generate.vegas", &[("segments", Num(1.0)), ("length", Num(1.0)), ("width", Px(6.0))]),
    ("ec.generate.writeon", &[("brushSize", Px(30.0))]),
    ("ec.matte.simplechoker", &[("chokeMatte", Px(4.0))]),
    ("ec.noise.median", &[("radius", Px(8.0))]),
    ("ec.noise.noise", &[("amount", Num(20.0))]),
    ("ec.noise.noisealpha", &[("amount", Num(25.0))]),
    ("ec.noise.noisehls", &[("lightness", Num(15.0))]),
    ("ec.noise.noisehlsauto", &[("lightness", Num(15.0))]),
    ("ec.perspective.bevelalpha", &[("edgeThickness", Px(12.0)), ("lightIntensity", Num(0.8))]),
    ("ec.perspective.cccylinder", &[("radius", Num(150.0))]),
    ("ec.perspective.ccsphere", &[("radius", Px(420.0))]),
    ("ec.perspective.ccspotlight", &[("coneAngle", Num(50.0)), ("edgeSoftness", Num(60.0)), ("from", At([0.5, 0.0]))]),
    ("ec.perspective.dropshadow", &[("distance", Px(14.0)), ("softness", Px(18.0)), ("opacity", Num(70.0))]),
    ("ec.perspective.radialshadow", &[("softness", Px(20.0)), ("projectionDistance", Num(30.0))]),
    ("ec.sim.carddance", &[("zPosition/zPosSource", Pick(1)), ("zPosition/zPosMultiplier", Num(2.0)), ("yPosition/yPosSource", Pick(1)), ("yPosition/yPosMultiplier", Num(0.3))]),
    ("ec.sim.ccballaction", &[("gridSpacing", Px(14.0)), ("ballSize", Num(150.0))]),
    ("ec.sim.ccdrizzle", &[("displacement", Num(30.0)), ("light/lightIntensity", Num(150.0))]),
    ("ec.sim.ccpixelpolly", &[("gridSpacing", Num(20.0)), ("startTime", Num(1.0))]),
    ("ec.sim.ccrainfall", &[("opacity", Num(50.0)), ("size", Px(3.0))]),
    ("ec.sim.ccscatterize", &[("scatter", Num(12.0))]),
    ("ec.sim.ccsnowfall", &[("size", Px(12.0))]),
    ("ec.stylize.brushstrokes", &[("brushSize", Num(5.0)), ("strokeLength", Num(20.0))]),
    ("ec.stylize.ccblockload", &[("completion", Num(60.0))]),
    ("ec.stylize.ccburnfilm", &[("burn", Num(15.0))]),
    ("ec.stylize.cchextile", &[("radius", Px(160.0))]),
    ("ec.stylize.ccrepetile", &[("expandRight", Px(200.0)), ("expandLeft", Px(200.0))]),
    ("ec.stylize.glow", &[("threshold", Num(75.0)), ("radius", Px(40.0)), ("intensity", Num(0.6)), ("glowOperation", Pick(3))]),
    ("ec.stylize.motiontile", &[("tileWidth", Num(50.0)), ("tileHeight", Num(50.0)), ("mirrorEdges", On(true))]),
    ("ec.stylize.outline", &[("size", Px(10.0))]),
    ("ec.stylize.peakglow", &[("exposure", Num(0.3)), ("threshold", Num(60.0))]),
    ("ec.stylize.radiantglow", &[("amount", Num(100.0)), ("threshold", Num(0.4))]),
    ("ec.stylize.roughenedges", &[("border", Px(24.0))]),
    ("ec.stylize.scatter", &[("amount", Px(40.0))]),
    ("ec.stylize.strobe", &[("strobeDuration", Num(0.1)), ("strobePeriod", Num(0.3))]),
    ("ec.text.numbers", &[("size", Px(160.0)), ("fillAndStroke/fillColor", Colour([1.0, 1.0, 1.0, 1.0]))]),
    ("ec.time.echo", &[("numberOfEchoes", Num(4.0)), ("decay", Num(0.6)), ("echoOperator", Pick(1))]),
    ("ec.time.timedifference", &[("timeOffset", Num(-0.1)), ("contrast", Num(50.0)), ("alphaChannel", Pick(4))]),
    ("ec.transition.blockdissolve", &[("completion", Num(50.0)), ("blockWidth", Px(40.0)), ("blockHeight", Px(40.0))]),
    ("ec.transition.cardwipe", &[("completion", Num(50.0))]),
    ("ec.transition.ccglasswipe", &[("completion", Num(50.0))]),
    ("ec.transition.ccgridwipe", &[("completion", Num(50.0))]),
    ("ec.transition.ccimagewipe", &[("completion", Num(50.0))]),
    ("ec.transition.ccjaws", &[("completion", Num(50.0))]),
    ("ec.transition.cclightwipe", &[("completion", Num(50.0))]),
    ("ec.transition.cclinesweep", &[("completion", Num(50.0))]),
    ("ec.transition.ccradialscalewipe", &[("completion", Num(50.0))]),
    ("ec.transition.ccscalewipe", &[("stretch", Px(60.0))]),
    ("ec.transition.cctwister", &[("completion", Num(35.0))]),
    ("ec.transition.ccwarpomatic", &[("completion", Num(50.0))]),
    ("ec.transition.gradientwipe", &[("completion", Num(50.0)), ("softness", Num(20.0))]),
    ("ec.transition.iriswipe", &[("outerRadius", Px(400.0))]),
    ("ec.transition.linearwipe", &[("completion", Num(50.0)), ("feather", Px(60.0))]),
    ("ec.transition.radialwipe", &[("completion", Num(50.0))]),
    ("ec.transition.venetian", &[("completion", Num(50.0)), ("width", Px(60.0))]),
];

/// The starting values of effect `id` (empty when it starts at its defaults).
pub fn of(id: &str) -> &'static [(&'static str, Start)] {
    STARTERS.iter().find(|(e, _)| *e == id).map_or(&[], |(_, v)| v)
}

/// Give the new instance `g` its starting values on a layer of `size` pixels.
pub fn apply(g: &mut PropGroup, size: [f64; 2]) {
    let scale = size[0].min(size[1]) / 1080.0;
    let scale = if scale.is_finite() && scale > 0.0 { scale } else { 1.0 };
    for (id, start) in of(&g.match_id.clone()) {
        let Some(pr) = g.prop_mut(id) else { continue };
        pr.value = match *start {
            Num(v) => Value::Scalar(v),
            Px(v) => Value::Scalar((v * scale * 10.0).round().max(1.0) / 10.0),
            On(v) => Value::Bool(v),
            Pick(v) => Value::Enum(v),
            At(f) => Value::Vec2([f[0] * size[0], f[1] * size[1]]),
            Colour(c) => Value::Color(c.map(|v| v as _)),
        };
    }
}

/// Where a new (or reset) instance sits in time: `clip_start` and `now` are layer times in seconds
/// (the clip's in point and the playhead, kept inside the clip), `fps` the composition's.
/// Timewarp retimes from the clip's in point; Shatter and Pixel Shatter break up from it, or
/// from the playhead with `at_playhead`; Object Matte looks for the object on the playhead's frame.
pub fn place_in_time(g: &mut PropGroup, clip_start: f64, now: f64, fps: f64, at_playhead: bool) {
    let (id, value) = match g.match_id.as_str() {
        "ec.time.timewarp" => (START_TIME, clip_start),
        "ec.sim.shatter" | "ec.sim.ccpixelpolly" => (START_TIME, if at_playhead { now } else { clip_start }),
        crate::object_matte::ID => ("objectTracking/referenceFrame", (now * fps).round()),
        _ => return,
    };
    if value.is_finite()
        && let Some(pr) = g.prop_mut(id)
    {
        pr.value = Value::Scalar(value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ParamUi, find};

    /// Every group of settings has a name to read, not its id ("palette", "waveMotion").
    #[test]
    fn groups_of_settings_have_names() {
        fn check(g: &PropGroup, effect: &str, bad: &mut Vec<String>) {
            for c in g.groups() {
                if !c.name.starts_with(|c: char| c.is_uppercase() || c.is_ascii_digit()) {
                    bad.push(format!("{effect}: {}", c.name));
                }
                check(c, effect, bad);
            }
        }
        let mut bad = Vec::new();
        let mut next = 1;
        for spec in crate::registry() {
            check(&crate::instantiate(spec, &mut effectcraft_project::build::Ids(&mut next), spec.name, [960.0, 540.0]), spec.id, &mut bad);
        }
        assert!(bad.is_empty(), "groups without a name: {bad:#?}");
    }

    #[test]
    fn starters_name_real_parameters_and_change_them() {
        for (id, values) in STARTERS {
            let spec = find(id).unwrap_or_else(|| panic!("no effect {id}"));
            for (pid, start) in *values {
                let ps = spec.params.iter().find(|p| p.id == *pid).unwrap_or_else(|| panic!("{id} has no {pid}"));
                let fits = match (start, &ps.ui) {
                    (Pick(n), ParamUi::Popup { options }) => (*n as usize) < options.len(),
                    (On(_), ParamUi::Checkbox) | (At(_), ParamUi::Point) | (Colour(_), ParamUi::Color) => true,
                    (Num(v) | Px(v), ParamUi::Slider { min, max, .. }) => (*min..=*max).contains(v),
                    (Num(_) | Px(_), _) => matches!(ps.default, Value::Scalar(_)),
                    _ => false,
                };
                assert!(fits, "{id}/{pid}: {start:?} for {:?}", ps.ui);
            }
        }
        let mut ids: Vec<_> = STARTERS.iter().map(|(id, _)| *id).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), STARTERS.len(), "listed once each");
    }

    #[test]
    fn a_started_effect_follows_the_layer_size_and_the_clip() {
        let mut next = 1;
        let mut new = |id: &str| {
            let spec = find(id).unwrap();
            crate::instantiate(spec, &mut effectcraft_project::build::Ids(&mut next), spec.name, [960.0, 540.0])
        };
        let mut g = new("ec.blur.gaussian");
        apply(&mut g, [960.0, 540.0]);
        assert_eq!(g.get("blurriness").unwrap().value, Value::Scalar(20.0));
        let mut g = new("ec.color.levels");
        let before = g.clone();
        apply(&mut g, [960.0, 540.0]);
        assert_eq!(g, before, "correction tools start neutral");
        let start = |g: &PropGroup| g.get(START_TIME).unwrap().value.as_f64();
        let mut g = new("ec.time.timewarp");
        assert_eq!(start(&g), 0.0);
        place_in_time(&mut g, 60.0, 63.0, 24.0, true);
        assert_eq!(start(&g), 60.0);
        for (at_playhead, t) in [(true, 63.0), (false, 60.0)] {
            let mut g = new("ec.sim.shatter");
            place_in_time(&mut g, 60.0, 63.0, 24.0, at_playhead);
            assert_eq!(start(&g), t);
        }
    }
}
