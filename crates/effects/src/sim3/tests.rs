use super::*;
use crate::{EffectEnv, run_fx};

#[test]
fn cc_hair_grows_from_opaque_pixels() {
    let mut img = Image::new(60, 60);
    for y in 20..40 {
        for x in 20..40 {
            img.set(x, y, [0.8, 0.6, 0.4, 1.0]);
        }
    }
    let out = run_fx("ec.sim.cchair", &[("length", num(12.0)), ("density", num(300.0))], img.clone(), 0.0, EffectEnv::default());
    // Hair reaches beyond the square (above it: hair leans up, then droops).
    let outside: f32 = (0..60).flat_map(|x| (0..20).map(move |y| (x, y))).map(|(x, y)| out.img.get(x, y)[3]).sum();
    assert!(outside > 1.0, "{outside}");
    // Nothing grows from transparent areas far away.
    assert_eq!(out.img.get(2, 58)[3], 0.0);
    let again = run_fx("ec.sim.cchair", &[("length", num(12.0)), ("density", num(300.0))], img.clone(), 3.0, EffectEnv::default());
    assert_eq!(out.img.data, again.img.data);
    let none = run_fx("ec.sim.cchair", &[("length", num(0.0))], img.clone(), 0.0, EffectEnv::default());
    assert_eq!(none.img.data, img.data);
}
