//! The on-screen handle table. An effect that wants a draggable ring, box, angle arm or
//! picked point in the Composition viewer declares it here as data (parameter ids, no code); the
//! viewer's `fx_handles` module draws and edits whatever the row says. A parameter a row names as
//! a point is **claimed**: the viewer then draws the row's handle instead of the generic ⊕ for it.
//!
//! Effects without a row have an empty slice and keep today's ⊕ points. New kinds are added to
//! [`Handle`] by their first user (Orbit, Arrow, a 1-D width); add a row to [`ROWS`] per effect.

/// What a [`Handle::Pick`] reads out beside its point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Show {
    /// A depth value (a provider registered in `custom_fx_ui::READOUTS`).
    Depth,
    /// The colour of the shown frame under the point ("R G B").
    Colour,
    /// Any other value a provider reports.
    Value,
}

/// One declared handle. Parameter ids are the effect's own (`center`, `radius`, `a/b` for a
/// parameter inside a group).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Handle {
    /// A plain draggable point.
    Point { p: &'static str },
    /// A box: `center` (a point) and `size` (a point-valued [width, height]).
    Box { center: &'static str, size: &'static str },
    /// A picked point with an optional readout beside it.
    Pick { p: &'static str, show: Show },
    /// A ring of `radius` (a number, in effect pixels) around `center`.
    Radius { center: &'static str, radius: &'static str },
    /// An arm of `len` effect pixels from `center`; `angle` in degrees, 0 = up, clockwise (the
    /// angle dial's convention).
    Angle { center: &'static str, angle: &'static str, len: f64 },
    /// A horizontal extent of `param` (a number: the full width) centred on the
    /// point `origin` (`None`: the effect's origin), a grip at either end. Its first user is the
    /// caption track's line width (`fx_handles::draw_with`, no effect parameter).
    Width { param: &'static str, origin: Option<&'static str> },
    /// An orbit camera's three numbers: a drag in the viewer turns `orbit`
    /// (degrees, x) and `tilt` (degrees, y); Alt-drag changes `distance` (not the wheel: the viewer zooms). Its first
    /// user is Pin Field 3D (`fx_handles::orbit_edit`, a ring around the effect's `target`).
    Orbit { orbit: &'static str, tilt: &'static str, distance: &'static str, target: &'static str },
    /// An arrow `strength` × [`ARROW_SCALE`] effect pixels long pointing at `angle`
    /// (degrees, 0 = up, clockwise) from the point `origin` (`None`: the layer's centre, which
    /// the viewer reads as [`LAYER_CENTRE`]); its tip sets both. Its first user is Vapor Trail's
    /// wind (a global direction, no point of its own: it claims nothing).
    Arrow { angle: &'static str, strength: &'static str, origin: Option<&'static str> },
}

/// Effect pixels of an [`Handle::Arrow`] per unit of its strength.
pub const ARROW_SCALE: f64 = 10.0;
/// The pseudo parameter an [`Handle::Arrow`] without an origin is drawn from: the
/// viewer answers it with the centre of the layer's effect bounds.
pub const LAYER_CENTRE: &str = "@layerCentre";

impl Handle {
    /// The point-valued parameters this handle edits.
    pub fn points(&self) -> [Option<&'static str>; 2] {
        match *self {
            Handle::Point { p } | Handle::Pick { p, .. } => [Some(p), None],
            Handle::Box { center, size } => [Some(center), Some(size)],
            Handle::Radius { center, .. } | Handle::Angle { center, .. } => [Some(center), None],
            Handle::Width { origin, .. } | Handle::Arrow { origin, .. } => [origin, None],
            Handle::Orbit { .. } => [None, None], // The target keeps its ⊕
        }
    }
}

/// One row per effect with handles.
pub const ROWS: &[(&str, &[Handle])] = &[
    // Generate > Circle: a draggable radius ring.
    ("ec.generate.circle", &[Handle::Radius { center: "center", radius: "radius" }]),
    // Flow Retime ▸ Follow ▸ Box: drag the box around the subject (layer pixels;
    // shown only while Follow is Box, see [`visible`]).
    // And its guide points (each shown while it is on).
    (
        crate::flow_retime::ID,
        &[
            Handle::Box { center: "followBox/center", size: "followBox/size" },
            Handle::Point { p: crate::flow_guides::POINT_IDS[0].2 },
            Handle::Point { p: crate::flow_guides::POINT_IDS[1].2 },
            Handle::Point { p: crate::flow_guides::POINT_IDS[2].2 },
            Handle::Point { p: crate::flow_guides::POINT_IDS[3].2 },
            Handle::Point { p: crate::flow_guides::POINT_IDS[4].2 },
            Handle::Point { p: crate::flow_guides::POINT_IDS[5].2 },
            Handle::Point { p: crate::flow_guides::POINT_IDS[6].2 },
            Handle::Point { p: crate::flow_guides::POINT_IDS[7].2 },
            Handle::Point { p: crate::flow_guides::POINT_IDS[8].2 },
            Handle::Point { p: crate::flow_guides::POINT_IDS[9].2 },
            Handle::Point { p: crate::flow_guides::POINT_IDS[10].2 },
            Handle::Point { p: crate::flow_guides::POINT_IDS[11].2 },
        ],
    ),
    // Bokeh Blur ▸ Blur Map ▸ Focus From ▸ Point: click the subject; the map value
    // under the point reads out beside it (shown only with a map layer and Point, see [`visible`]).
    (crate::bokeh::ID, &[Handle::Pick { p: crate::bokeh_map::FOCUS_POINT, show: Show::Value }]),
    // Pin Field 3D: drag in the viewer to orbit its camera.
    (
        crate::pinfield::ID,
        &[Handle::Orbit { orbit: crate::pinfield::ORBIT, tilt: crate::pinfield::TILT, distance: crate::pinfield::DISTANCE, target: crate::pinfield::TARGET }],
    ),
];

/// Is row `index` of `effect_id`'s handles drawn now? `value` reads the effect's
/// parameters by id. A row without a rule is always shown; Flow Retime's box only while Follow is
/// Box. (The point stays *claimed* either way, so the generic ⊕ never appears for it.)
pub fn visible(effect_id: &str, index: usize, value: &dyn Fn(&str) -> Option<effectcraft_keyframe::Value>) -> bool {
    match (effect_id, index) {
        (crate::flow_retime::ID, 0) => value("follow").is_some_and(|v| v.as_enum() == 1),
        // Guide point `index` while its checkbox is on.
        (crate::flow_retime::ID, i) => {
            i.checked_sub(1).and_then(|k| crate::flow_guides::POINT_IDS.get(k)).is_some_and(|(on, ..)| value(on).is_some_and(|v| v.as_bool()))
        }
        // Bokeh Blur's focus pick while it has a map layer and Focus From ▸ Point.
        (crate::bokeh::ID, 0) => {
            value(crate::bokeh_map::LAYER).is_some_and(|v| v.as_layer().is_some())
                && value("blurMap/focusFrom").is_some_and(|v| v.as_enum() == crate::bokeh_map::FOCUS_POINT_MODE)
        }
        // Pin Field's orbit ring only while Use Comp Camera is off (its rows
        // are hidden then, and the ring would edit a camera nobody sees).
        (crate::pinfield::ID, 0) => !value(crate::pinfield::USE_COMP_CAMERA).is_some_and(|v| v.as_bool()),
        _ => true,
    }
}

/// The handles `effect_id` declares (empty for every effect without a row).
pub fn handles(effect_id: &str) -> &'static [Handle] {
    ROWS.iter().find(|(id, _)| *id == effect_id).map(|(_, h)| *h).unwrap_or(&[])
}

/// Is `param_id` a point some handle of `effect_id` edits (so the generic ⊕ is not drawn for it)?
pub fn claims(effect_id: &str, param_id: &str) -> bool {
    handles(effect_id).iter().any(|h| h.points().contains(&Some(param_id)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use effectcraft_project::ParamUi;

    fn ui_of(effect: &str, param: &str) -> Option<ParamUi> {
        crate::find(effect)?.params.iter().find(|p| p.id == param).map(|p| p.ui.clone())
    }

    /// Every row names real parameters of its effect with the UI the handle needs, and `claims`
    /// is true exactly for the named points.
    #[test]
    fn table_names_real_params() {
        let mut seen = std::collections::HashSet::new();
        for (effect, rows) in ROWS {
            assert!(seen.insert(*effect), "{effect} has two rows");
            assert!(crate::find(effect).is_some(), "{effect} is not a registered effect");
            assert!(!rows.is_empty(), "{effect}: an empty row");
            for h in *rows {
                let point = |id: &str| assert!(matches!(ui_of(effect, id), Some(ParamUi::Point)), "{effect}: `{id}` is not a Point parameter");
                match *h {
                    Handle::Point { p } | Handle::Pick { p, .. } => point(p),
                    Handle::Box { center, size } => {
                        point(center);
                        point(size);
                    }
                    Handle::Radius { center, radius } => {
                        point(center);
                        assert!(
                            matches!(ui_of(effect, radius), Some(ParamUi::Number | ParamUi::Slider { .. } | ParamUi::Pixels)),
                            "{effect}: `{radius}` is not a number"
                        );
                    }
                    Handle::Angle { center, angle, len } => {
                        point(center);
                        assert!(matches!(ui_of(effect, angle), Some(ParamUi::Angle)), "{effect}: `{angle}` is not an Angle");
                        assert!(len > 0.0, "{effect}: the arm has no length");
                    }
                    Handle::Orbit { orbit, tilt, distance, target } => {
                        point(target);
                        assert!(matches!(ui_of(effect, orbit), Some(ParamUi::Angle)), "{effect}: `{orbit}` is not an Angle");
                        for id in [tilt, distance] {
                            assert!(matches!(ui_of(effect, id), Some(ParamUi::Number | ParamUi::Slider { .. })), "{effect}: `{id}` is not a number");
                        }
                    }
                    Handle::Arrow { angle, strength, origin } => {
                        if let Some(o) = origin {
                            point(o);
                        }
                        assert!(matches!(ui_of(effect, angle), Some(ParamUi::Angle)), "{effect}: `{angle}` is not an Angle");
                        assert!(
                            matches!(ui_of(effect, strength), Some(ParamUi::Number | ParamUi::Slider { .. } | ParamUi::Pixels)),
                            "{effect}: `{strength}` is not a number"
                        );
                    }
                    Handle::Width { param, origin } => {
                        if let Some(o) = origin {
                            point(o);
                        }
                        assert!(
                            matches!(ui_of(effect, param), Some(ParamUi::Number | ParamUi::Slider { .. } | ParamUi::Pixels)),
                            "{effect}: `{param}` is not a number"
                        );
                    }
                }
            }
        }
        for spec in crate::all() {
            for param in &spec.params {
                let named = handles(spec.id).iter().any(|h| h.points().contains(&Some(param.id)));
                assert_eq!(claims(spec.id, param.id), named, "{}: claims({})", spec.id, param.id);
            }
        }
        assert!(claims("ec.generate.circle", "center"));
        assert!(!claims("ec.generate.circle", "radius"), "the radius is a number, not a point");
        // The Follow box, shown only while Follow is Box.
        assert!(claims(crate::flow_retime::ID, "followBox/center") && claims(crate::flow_retime::ID, "followBox/size"));
        let follow = |n: u32| move |id: &str| (id == "follow").then_some(effectcraft_keyframe::Value::Enum(n));
        assert!(!visible(crate::flow_retime::ID, 0, &follow(0)), "Whole frame: no box");
        assert!(visible(crate::flow_retime::ID, 0, &follow(1)), "Box");
        assert!(!visible(crate::flow_retime::ID, 0, &follow(2)), "Matte layer: no box");
        assert!(visible("ec.generate.circle", 0, &|_| None), "a row without a rule is always shown");
        assert!(handles("ec.generate.gradientramp").is_empty());
        // A width claims its origin point only (the width is a number).
        let w = Handle::Width { param: "w", origin: Some("c") };
        assert_eq!(w.points(), [Some("c"), None]);
        assert_eq!(Handle::Width { param: "w", origin: None }.points(), [None, None]);
        assert!(!claims("ec.generate.gradientramp", "start"));
        // The twelve guide points, each drawn while it is on.
        let fr = crate::flow_retime::ID;
        let points: Vec<&str> = handles(fr).iter().filter(|h| matches!(h, Handle::Point { .. })).filter_map(|h| h.points()[0]).collect();
        let want: Vec<&str> = crate::flow_guides::POINT_IDS.iter().map(|ids| ids.2).collect();
        assert_eq!(points, want);
        for (i, (on, ..)) in crate::flow_guides::POINT_IDS.iter().enumerate() {
            assert!(claims(fr, want[i]));
            assert!(!visible(fr, i + 1, &|_| None), "off by default");
            assert!(visible(fr, i + 1, &|id: &str| (id == *on).then_some(effectcraft_keyframe::Value::Bool(true))));
            assert!(!visible(fr, i + 1, &|id: &str| (id != *on).then_some(effectcraft_keyframe::Value::Bool(true))), "another guide's checkbox");
        }
        // An arrow without an origin claims nothing: no ⊕ is suppressed or added.
        assert_eq!(Handle::Arrow { angle: "a", strength: "s", origin: None }.points(), [None, None]);
        assert_eq!(Handle::Arrow { angle: "a", strength: "s", origin: Some("o") }.points(), [Some("o"), None]);
        assert!(!visible(fr, crate::flow_guides::POINTS + 1, &|_| Some(effectcraft_keyframe::Value::Bool(true))), "past the table");
        // Bokeh Blur's focus pick: claimed, drawn with a map layer and Point only.
        let bk = crate::bokeh::ID;
        assert!(claims(bk, crate::bokeh_map::FOCUS_POINT));
        let pick = |layer: Option<u64>, from: u32| {
            move |id: &str| match id {
                crate::bokeh_map::LAYER => Some(effectcraft_keyframe::Value::Layer(layer)),
                "blurMap/focusFrom" => Some(effectcraft_keyframe::Value::Enum(from)),
                _ => None,
            }
        };
        assert!(visible(bk, 0, &pick(Some(3), 1)));
        assert!(!visible(bk, 0, &pick(None, 1)), "no map layer");
        assert!(!visible(bk, 0, &pick(Some(3), 0)), "Focus From ▸ Value");
        // Pin Field's orbit claims no point (its target keeps the generic ⊕).
        let pf = crate::pinfield::ID;
        assert!(matches!(handles(pf), [Handle::Orbit { .. }]), "{:?}", handles(pf));
        assert!(!claims(pf, crate::pinfield::TARGET));
        assert!(visible(pf, 0, &|_| None));
    }
}
