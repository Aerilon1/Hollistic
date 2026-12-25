//! Which effects this build has, which it offers, and the
//! Essentials list the Effects page opens on.
//!
//! - [`REMOVED`]: out of the build. [`crate::registry`] drops them, so they can't be applied, and a
//!   project that still holds one opens, draws the layer as if the effect were not there and keeps
//!   the effect's saved values when it is saved again (the load test in
//!   `engine/tests/it/tests_removed_effects_more.rs`).
//! - [`HIDDEN`]: still in the build, so old projects render them and scripts can apply them, but
//!   no menu or list offers them ([`offered`]).
//! - [`ESSENTIALS`]: the short list, by group, that the Effects page shows until "All effects" is
//!   picked. Searching always covers every offered effect.

/// Effects deleted from this build (§9): Obsolete, Immersive Video, 3D Channel, OCIO, the legacy
/// Twirl and Median, the heavy CPU-only effects, the heaviest simulations and Liquify (its brush
/// was never in the app).
pub const REMOVED: &[&str] = &[
    // Obsolete
    "ec.obsolete.basic3d",
    "ec.obsolete.basictext",
    "ec.key.colorkey",
    "ec.obsolete.gaussianlegacy",
    "ec.obsolete.lightning",
    "ec.key.luma",
    "ec.obsolete.pathtext",
    "ec.blur.reduceflicker",
    "ec.key.spill",
    // Immersive Video
    "ec.vr.blur",
    "ec.vr.chromaticaberrations",
    "ec.vr.colorgradients",
    "ec.vr.converter",
    "ec.vr.denoise",
    "ec.vr.digitalglitch",
    "ec.vr.fractalnoise",
    "ec.vr.glow",
    "ec.vr.planetosphere",
    "ec.vr.rotatesphere",
    "ec.vr.sharpen",
    "ec.vr.spheretoplane",
    // 3D Channel (with 3D Layer Instance)
    "ec.3d.channelextract",
    "ec.3d.instance3d",
    "ec.3d.cryptomatte",
    "ec.3d.depthmatte",
    "ec.3d.depthoffield",
    "ec.3d.extractor",
    "ec.3d.fog3d",
    "ec.3d.idmatte",
    "ec.3d.identifier",
    // OCIO
    "ec.color.ociocdl",
    "ec.color.ociocolorspace",
    "ec.color.ociodisplay",
    "ec.color.ociofile",
    "ec.color.ociolook",
    // Legacy versions
    "ec.distort.twirllegacy",
    "ec.noise.medianlegacy",
    // Heavy CPU-only effects
    "ec.distort.rollingshutterrepair",
    "ec.blur.camerashakedeblur",
    "ec.noise.matchgrain",
    "ec.generate.fractal",
    // The heaviest simulations
    "ec.sim.ccmrmercury",
    "ec.sim.foam",
    "ec.sim.caustics",
    "ec.sim.waveworld",
    "ec.sim.particleplayground",
    // No brush for it in the app
    "ec.distort.liquify",
];

/// Effects kept for old projects and scripts but not offered: Roto Brush and Object Matte
/// (Remove Background replaces them, §2), AI Matte and the animation line filters (§10), and the CPU
/// Detail-preserving Upscale (AI Upscale's Classic mode covers it, §2).
pub const HIDDEN: &[&str] = &["ec.matte.rotobrush", "ec.matte.objectmatte", "ec.ai.matte", "ec.ai.linedarken", "ec.ai.linethin", "ec.distort.upscale"];

/// Is effect `id` offered in the menus and the Effects page? (False for hidden ones; removed ones
/// aren't in the registry at all.)
pub fn offered(id: &str) -> bool {
    !HIDDEN.contains(&id) && !REMOVED.contains(&id)
}

/// The Essentials group that lists every audio effect.
pub const AUDIO_GROUP: &str = "Audio";

/// The Essentials list: (group, effect ids). The "Audio" group ([`AUDIO_GROUP`]) lists every
/// audio effect instead.
pub const ESSENTIALS: &[(&str, &[&str])] = &[
    (
        "Color",
        &[
            "ec.color.brightnesscontrast",
            "ec.color.exposure",
            "ec.color.huesaturation",
            "ec.color.vibrance",
            "ec.color.curves",
            "ec.color.levels",
            "ec.color.colorbalance",
            "ec.color.tint",
            "ec.color.blackwhite",
            "ec.color.gammapedestalgain",
            "ec.color.photofilter",
            "ec.color.shadowhighlight",
            "ec.color.autocolor",
            "ec.color.autocontrast",
            "ec.color.autolevels",
            "ec.utility.applylut",
            "ec.channel.invert",
        ],
    ),
    (
        "Blur & Sharpen",
        &["ec.blur.gaussian", "ec.blur.directional", "ec.blur.radial", "ec.blur.bokeh", "ec.blur.sharpen", "ec.blur.unsharp", "ec.blur.faceblur"],
    ),
    (
        "Keying",
        &[
            "ec.matte.autocutout",
            "ec.keying.keylight",
            "ec.key.colorrange",
            "ec.key.linearcolor",
            "ec.key.differencematte",
            "ec.key.unmult",
            "ec.key.advancedspill",
        ],
    ),
    (
        "Stylize",
        &[
            "ec.stylize.glow",
            "ec.stylize.radiantglow",
            "ec.stylize.ccvignette",
            "ec.perspective.dropshadow",
            "ec.stylize.outline",
            "ec.stylize.posterize",
            "ec.stylize.mosaic",
            "ec.stylize.cartoon",
            "ec.stylize.findedges",
            "ec.stylize.strobe",
            "ec.stylize.ccburnfilm",
            "ec.stylize.cckaleida",
            "ec.distort.mirror",
        ],
    ),
    (
        "Distort",
        &[
            "ec.distort.transform",
            "ec.distort.offset",
            "ec.distort.twirl",
            "ec.distort.bulge",
            "ec.distort.ripple",
            "ec.distort.wavewarp",
            "ec.distort.cclens",
            "ec.distort.displacementmap",
            "ec.distort.cornerpin",
            "ec.distort.warpstabilizer",
            "ec.distort.autoreframe",
        ],
    ),
    ("Noise & Grain", &["ec.noise.addgrain", "ec.noise.removegrain", "ec.noise.dustscratches"]),
    ("Time", &["ec.time.echo", "ec.time.posterizetime", "ec.time.timewarp", "ec.time.pixelmotionblur"]),
    (
        "Generate",
        &[
            "ec.generate.lensflare",
            "ec.generate.cclightrays",
            "ec.generate.gradientramp",
            "ec.generate.fill",
            "ec.generate.circle",
            "ec.generate.grid",
            "ec.generate.audiospectrum",
            "ec.generate.audiowaveform",
        ],
    ),
    ("Simulation", &["ec.sim.ccsnowfall", "ec.sim.ccrainfall", "ec.sim.ccbubbles", "ec.sim.ccstarburst"]),
    (
        "Transition",
        &[
            "ec.transition.linearwipe",
            "ec.transition.radialwipe",
            "ec.transition.iriswipe",
            "ec.transition.gradientwipe",
            "ec.transition.blockdissolve",
            "ec.transition.ccglasswipe",
            "ec.transition.cclightwipe",
        ],
    ),
    ("AI", &["ec.ai.upscale", "ec.ai.restore", "ec.ai.sharpen"]),
    ("Matte & Text", &["ec.matte.mattechoker", "ec.matte.simplechoker", "ec.text.timecode"]),
    (AUDIO_GROUP, &[]),
];

/// The Essentials groups with their effects (registry entries, in the list's order; the Audio
/// group: every offered audio effect by name).
pub fn essentials() -> Vec<(&'static str, Vec<&'static crate::EffectSpec>)> {
    ESSENTIALS
        .iter()
        .map(|(group, ids)| {
            let fx: Vec<&'static crate::EffectSpec> = if *group == AUDIO_GROUP {
                let mut v: Vec<_> = crate::registry().iter().filter(|e| crate::audio_fx::is_audio_effect(e.id) && offered(e.id)).collect();
                v.sort_by_key(|e| e.name.to_lowercase());
                v
            } else {
                ids.iter().filter_map(|id| crate::find(id)).filter(|e| offered(e.id)).collect()
            };
            (*group, fx)
        })
        .collect()
}

/// Is effect `id` on the Essentials list?
pub fn is_essential(id: &str) -> bool {
    ESSENTIALS.iter().any(|(_, ids)| ids.contains(&id)) || (crate::audio_fx::is_audio_effect(id) && offered(id))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn removed_effects_are_out_of_the_build() {
        for id in REMOVED {
            assert!(crate::find(id).is_none(), "{id} is still in the build");
            assert!(crate::registry().iter().all(|e| e.id != *id), "{id}");
        }
    }

    #[test]
    fn hidden_effects_still_load_but_are_not_offered() {
        for id in HIDDEN {
            assert!(crate::find(id).is_some(), "{id} must stay loadable for old projects");
            assert!(!offered(id), "{id}");
        }
    }

    #[test]
    fn every_essential_effect_exists_and_is_offered() {
        let mut seen = std::collections::HashSet::new();
        for (group, ids) in ESSENTIALS {
            for id in *ids {
                assert!(crate::find(id).is_some(), "{group}: {id} is not an effect");
                assert!(offered(id), "{group}: {id} is hidden");
                assert!(seen.insert(*id), "{id} is listed twice");
            }
        }
        let groups = essentials();
        assert!(groups.iter().all(|(_, fx)| !fx.is_empty()), "every group has effects");
        let audio = groups.iter().find(|(g, _)| *g == AUDIO_GROUP).map(|(_, fx)| fx.len()).unwrap_or(0);
        assert!(audio > 10, "the Audio group lists the audio effects ({audio})");
        // Expression Controls stay in the build (expressions and rigs use them).
        assert!(crate::registry().iter().any(|e| e.category == "Expression Controls"));
        assert!(crate::find("ec.paint.paint").is_some(), "the Paint effect stays");
    }
}
