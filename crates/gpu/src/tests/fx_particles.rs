//! GPU particle render passes (`fx_particles`) vs the CPU effects (the oracle): the frame's
//! plan is shared, the raster runs on each side. Direct on a buffer (full and half resolution)
//! and composited at 8 and 32 bpc (`tests_fx_sim`'s harness).

use effectcraft_keyframe::Value;
use effectcraft_project::{BitDepth, LayerSource, build};
use effectcraft_render::RenderOpts;
use effectcraft_time::Tick;

use crate::tests::fx_sim::{case, e, off};
use crate::tests::{Scene, check, compare_at, n, opts, set};

#[test]
fn particle_world_types_and_modes() {
    for kind in 0..9 {
        case(
            "ec.sim.ccparticleworld",
            &[("birthRate", n(1.5)), ("particle/particleType", e(kind)), ("particle/transferMode", e(kind % 4)), ("particle/birthSize", n(0.3))],
            1.0,
            0.0,
        );
    }
    for anim in [1, 2, 5, 6, 8] {
        case("ec.sim.ccparticleworld", &[("physics/animation", e(anim)), ("particle/particleType", e(1)), ("particle/sizeVariation", n(40.0))], 0.8, 0.0);
    }
    // Nothing born yet: the layer as is.
    case("ec.sim.ccparticleworld", &[("birthRate", n(0.0))], 0.0, 0.0);
}

/// CC Particle World seen through a camera layer (the plan is shared, so the GPU follows
/// the camera with the CPU).
#[test]
fn particle_world_through_the_comp_camera() {
    for depth in [BitDepth::Bpc8, BitDepth::Bpc32] {
        let mut s = Scene::new(depth);
        let mut l = s.footage(70, 44);
        s.effect(&mut l, "ec.sim.ccparticleworld", &[("birthRate", n(1.5)), ("particle/particleType", e(1)), ("particle/birthSize", n(0.3))]);
        s.push(l);
        let mut cam = build::layer(&mut s.p, &s.comp, "Camera", LayerSource::Camera, (97, 61), None);
        set(&mut cam, "transform/position", Value::Vec3([75.0, 15.0, -120.0]));
        s.push(cam);
        let at = Tick::from_seconds_f64(1.0);
        check(&format!("comp camera {depth:?}"), compare_at(&s, opts(), at), 0.0);
        check(&format!("comp camera {depth:?} half"), compare_at(&s, RenderOpts { scale: 0.5, ..opts() }, at), 0.0);
    }
}

#[test]
fn particle_systems_ii_types_and_modes() {
    for kind in 0..9 {
        case("ec.sim.ccparticlesystems2", &[("birthRate", n(3.0)), ("particle/particleType", e(kind)), ("particle/transferMode", e(kind % 4))], 1.0, 0.0);
    }
    case("ec.sim.ccparticlesystems2", &[("physics/animation", e(4)), ("producer/radiusX", n(8.0)), ("physics/direction", n(70.0))], 1.3, 0.0);
}

#[test]
fn ball_action_pixel_polly_scatterize() {
    case("ec.sim.ccballaction", &[], 0.0, 0.0);
    case(
        "ec.sim.ccballaction",
        &[("scatter", n(20.0)), ("rotationAxis", e(6)), ("rotation", n(40.0)), ("twistProperty", e(3)), ("twistAngle", n(90.0))],
        0.0,
        0.0,
    );
    case("ec.sim.ccballaction", &[("gridSpacing", n(2.0)), ("ballSize", n(80.0)), ("instabilityState", n(45.0)), ("twistProperty", e(2))], 0.0, 0.0);
    for object in 0..4 {
        case("ec.sim.ccpixelpolly", &[("object", e(object)), ("gridSpacing", n(6.0))], 0.6, 0.0);
    }
    case("ec.sim.ccpixelpolly", &[("enableDepthSort", off()), ("spinning", n(90.0)), ("gravity", n(2.0))], 1.0, 0.0);
    case("ec.sim.ccpixelpolly", &[("startTime", n(1.0))], 0.5, 0.0);
    case("ec.sim.ccscatterize", &[("scatter", n(10.0))], 0.0, 0.0);
    case("ec.sim.ccscatterize", &[("rightTwist", n(60.0)), ("leftTwist", n(-30.0)), ("transferMode", e(1)), ("scatter", n(4.0))], 0.0, 0.0);
    case("ec.sim.ccscatterize", &[], 0.0, 0.0);
}

#[test]
fn curl_noise() {
    case("ec.noise.curlnoise", &[], 0.0, 0.0);
    case("ec.noise.curlnoise", &[("view", e(1))], 0.0, 0.0);
    case(
        "ec.noise.curlnoise",
        &[("edgeBehavior", e(1)), ("steps", n(8.0)), ("displacementAmount", n(60.0)), ("scale", n(20.0)), ("rotation", n(30.0)), ("evolution", n(90.0))],
        0.0,
        0.0,
    );
    case("ec.noise.curlnoise", &[("displacementAmount", n(0.0))], 0.0, 0.0);
}
