//! CC Particle World emitted from a 3D layer (`effectcraft_effects::emit3d`): the
//! sampler's surface, edge and volume points lie where they should and repeat with the seed; the
//! simulation places its births on the host's mesh at each step, a moving emitter carries them,
//! and a changed emitter (its definition or its motion) re-keys the cached simulation.

use effectcraft_effects::emit3d::{self, EmitFrom, Mesh, Sampler};
use effectcraft_effects::{CompScene, EffectCtx, EffectEnv, EffectHost, LayerPixels, Params, default_value, find, particle_state};
use effectcraft_keyframe::Value;

const PW: &str = "ec.sim.ccparticleworld";

/// A cube of half size `s` centred at `c`, split per face (24 vertices, as meshes are for normals).
fn cube(c: [f32; 3], s: f32) -> Mesh {
    let mut m = Mesh::default();
    for axis in 0..3 {
        for sign in [-1.0f32, 1.0] {
            let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
            let base = m.positions.len() as u32;
            for (a, b) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                let mut p = c;
                p[axis] += sign * s;
                p[u] += a * s;
                p[v] += b * s;
                m.positions.push(p);
            }
            m.triangles.push([base, base + 1, base + 2]);
            m.triangles.push([base, base + 2, base + 3]);
        }
    }
    m
}

/// A unit-radius UV sphere fine enough that no fold reaches the edge angle.
fn sphere() -> Mesh {
    let (rings, segs) = (24u32, 48u32);
    let mut m = Mesh::default();
    for i in 0..=rings {
        let th = std::f32::consts::PI * i as f32 / rings as f32;
        for j in 0..=segs {
            let ph = std::f32::consts::TAU * j as f32 / segs as f32;
            m.positions.push([th.sin() * ph.cos(), th.cos(), th.sin() * ph.sin()]);
        }
    }
    let at = |i: u32, j: u32| i * (segs + 1) + j;
    for i in 0..rings {
        for j in 0..segs {
            m.triangles.push([at(i, j), at(i + 1, j), at(i + 1, j + 1)]);
            m.triangles.push([at(i, j), at(i + 1, j + 1), at(i, j + 1)]);
        }
    }
    m
}

/// A deterministic stream of uniforms for point `i`.
fn rand(i: u32, seed: u32) -> impl Fn(u32) -> f32 {
    move |k| {
        let mut x = (i as u64) << 32 | (k as u64) << 8 | seed as u64;
        x = (x ^ (x >> 33)).wrapping_mul(0xff51_afd7_ed55_8ccd);
        x = (x ^ (x >> 33)).wrapping_mul(0xc4ce_b9fe_1a85_ec53);
        ((x ^ (x >> 33)) >> 40) as f32 / (1u64 << 24) as f32
    }
}

fn points(s: &Sampler, n: u32, seed: u32) -> Vec<[f32; 3]> {
    (0..n).map(|i| s.point(rand(i, seed))).collect()
}

/// How far `p` is outside (> 0) or inside (< 0) the cube's faces, per axis.
fn rel(p: [f32; 3], c: [f32; 3], s: f32) -> [f32; 3] {
    std::array::from_fn(|k| (p[k] - c[k]).abs() - s)
}

#[test]
fn surface_points_lie_on_the_mesh_and_cover_every_face() {
    let (c, s) = ([3.0, -2.0, 5.0], 1.5);
    let sm = Sampler::new(&cube(c, s), EmitFrom::Surface).unwrap();
    let pts = points(&sm, 3000, 1);
    let mut faces = [0u32; 6];
    for p in &pts {
        let r = rel(*p, c, s);
        assert!(r.iter().all(|v| *v < 1e-4), "inside or on the cube: {p:?}");
        let on: Vec<usize> = (0..3).filter(|k| r[*k].abs() < 1e-4).collect();
        assert!(!on.is_empty(), "on a face: {p:?} ({r:?})");
        faces[on[0] * 2 + usize::from(p[on[0]] > c[on[0]])] += 1;
    }
    // Area-weighted: each face gets about a sixth.
    assert!(faces.iter().all(|f| (350..650).contains(f)), "every face emits: {faces:?}");
}

#[test]
fn the_same_seed_gives_the_same_points() {
    for mode in [EmitFrom::Surface, EmitFrom::Edges, EmitFrom::Volume] {
        let a = Sampler::new(&cube([0.0; 3], 1.0), mode).unwrap();
        let b = Sampler::new(&cube([0.0; 3], 1.0), mode).unwrap();
        assert_eq!(points(&a, 200, 7), points(&b, 200, 7), "{mode:?}");
        assert_ne!(points(&a, 200, 7), points(&a, 200, 8), "{mode:?}: another seed, other points");
    }
}

#[test]
fn edge_points_lie_on_the_cubes_twelve_edges() {
    let (c, s) = ([0.0, 0.0, 0.0], 1.0);
    let sm = Sampler::new(&cube(c, s), EmitFrom::Edges).unwrap();
    assert_eq!(sm.emits_from(), EmitFrom::Edges);
    let pts = points(&sm, 2000, 3);
    for p in &pts {
        let r = rel(*p, c, s);
        assert!(r.iter().filter(|v| v.abs() < 1e-4).count() >= 2, "on an edge (not a face diagonal): {p:?}");
    }
    // A flat card's outline, not its diagonal.
    let card = Mesh { positions: vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 1.0, 0.0], [0.0, 1.0, 0.0]], triangles: vec![[0, 1, 2], [0, 2, 3]] };
    let sm = Sampler::new(&card, EmitFrom::Edges).unwrap();
    for p in points(&sm, 500, 4) {
        let on = p[0].abs() < 1e-5 || (p[0] - 2.0).abs() < 1e-5 || p[1].abs() < 1e-5 || (p[1] - 1.0).abs() < 1e-5;
        assert!(on, "on the card's outline: {p:?}");
    }
    // A smooth sphere has no edge: it emits from its surface.
    let sm = Sampler::new(&sphere(), EmitFrom::Edges).unwrap();
    assert_eq!(sm.emits_from(), EmitFrom::Surface);
}

#[test]
fn volume_points_fill_a_closed_mesh_and_an_open_one_emits_from_its_surface() {
    let (c, s) = ([1.0, 2.0, 3.0], 2.0);
    let sm = Sampler::new(&cube(c, s), EmitFrom::Volume).unwrap();
    assert_eq!(sm.emits_from(), EmitFrom::Volume);
    let pts = points(&sm, 2000, 5);
    let deep = pts.iter().filter(|p| rel(**p, c, s).iter().all(|v| *v < -0.5 * s)).count();
    for p in &pts {
        assert!(rel(*p, c, s).iter().all(|v| *v <= 1e-4), "inside: {p:?}");
    }
    // The inner half-size cube holds an eighth of the volume.
    assert!((180..330).contains(&deep), "uniform in the volume: {deep} of 2000 deep inside");
    // The sphere: inside the unit ball, about uniformly (half the points within r = 0.794).
    let sm = Sampler::new(&sphere(), EmitFrom::Volume).unwrap();
    let pts = points(&sm, 2000, 6);
    let r = |p: &[f32; 3]| (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
    assert!(pts.iter().all(|p| r(p) <= 1.0 + 1e-4));
    let inner = pts.iter().filter(|p| r(p) < 0.794).count();
    assert!((850..1150).contains(&inner), "{inner} of 2000 within r 0.794");
    // An open box (a face missing) has no inside.
    let mut open = cube(c, s);
    open.triangles.truncate(10);
    assert_eq!(Sampler::new(&open, EmitFrom::Volume).unwrap().emits_from(), EmitFrom::Surface);
    assert!(Sampler::new(&Mesh::default(), EmitFrom::Surface).is_none(), "no triangle, no sampler");
}

// ------------------------------------------------------------------ through CC Particle World

const LW: f64 = 200.0;
const LH: f64 = 100.0;
const EMITTER: u64 = 42;

/// A host serving a cube of half size `s` (effect pixels) at x = `x0` + `speed` × layer time.
struct Host {
    x0: f32,
    speed: f32,
    s: f32,
    /// Salt of the definition key (a changed emitter).
    def: u64,
}

impl Host {
    fn centre(&self, t: f64) -> [f32; 3] {
        [self.x0 + self.speed * t as f32, 50.0, 40.0]
    }
}

impl EffectHost for Host {
    fn layer(&self, _: u64, _: bool) -> Option<LayerPixels> {
        None
    }
    fn audio(&self, _: u64, _: f64, _: usize, _: u32) -> Option<Vec<f32>> {
        None
    }
    fn comp_scene(&self) -> Option<CompScene> {
        // The default view: effect pixels straight through (no camera layer).
        Some(CompScene { camera: Some([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]), camera_layer: false, light: None })
    }
    fn layer_mesh(&self, id: u64, t: f64) -> Option<Mesh> {
        (id == EMITTER).then(|| cube(self.centre(t), self.s))
    }
    fn layer_mesh_keys(&self, id: u64, times: &[f64]) -> Option<(u64, Vec<u64>)> {
        let k = |t: f64| (self.centre(t)[0].to_bits() as u64) << 1 | 1;
        (id == EMITTER).then(|| (self.def ^ self.s.to_bits() as u64, times.iter().map(|t| if self.speed == 0.0 { 1 } else { k(*t) }).collect()))
    }
}

/// CC Particle World emitting from the Emitter Layer (`layer`), still particles (no velocity or
/// gravity), Longevity 10 s, seed `seed`.
fn params(layer: Option<u64>, emitter: u32, from: u32, seed: f64) -> Params {
    let spec = find(PW).unwrap();
    let mut p = Params { values: spec.params.iter().map(|ps| (ps.id.to_string(), default_value(ps, [LW, LH]))).collect() };
    for (k, v) in [
        ("birthRate", Value::Scalar(1.0)),
        ("longevity", Value::Scalar(10.0)),
        ("physics/velocity", Value::Scalar(0.0)),
        ("physics/gravity", Value::Scalar(0.0)),
        ("physics/extra", Value::Scalar(0.0)),
        ("extras/randomSeed", Value::Scalar(seed)),
        (emit3d::PW_EMITTER, Value::Enum(emitter)),
        (emit3d::PW_EMIT_FROM, Value::Enum(from)),
        (emit3d::PW_EMITTER_LAYER, Value::Layer(layer)),
    ] {
        p.values.insert(k.to_string(), v);
    }
    p
}

/// The live particles at layer time `t`, in effect pixels, with their ages.
fn emitted(p: &Params, t: f64, host: &Host) -> Vec<([f32; 3], f32)> {
    let env = EffectEnv { host: Some(host), ..Default::default() };
    let ctx = EffectCtx { params: p, time: t, layer_size: [LW, LH], seed: 1, adjustment: false, env };
    let to_px = |q: [f32; 3]| [q[0] * LW as f32 + LW as f32 * 0.5, q[1] * LW as f32 + LH as f32 * 0.5, q[2] * LW as f32];
    particle_state(PW, &ctx).unwrap().into_iter().map(|q| (to_px(q.p), q.age)).collect()
}

#[test]
fn particle_world_births_lie_on_the_emitter_layer() {
    let host = Host { x0: 100.0, speed: 0.0, s: 10.0, def: 1 };
    for (from, name) in [(0, "surface"), (1, "edges"), (2, "volume")] {
        let p = params(Some(EMITTER), emit3d::EMITTER_LAYER, from, 3.0);
        let parts = emitted(&p, 0.75, &host);
        assert!(parts.len() > 50, "{name}: born: {}", parts.len());
        for (q, _) in &parts {
            let r = rel(*q, host.centre(0.0), host.s);
            assert!(r.iter().all(|v| *v < 1e-3), "{name}: in the cube: {q:?}");
            match from {
                0 => assert!(r.iter().any(|v| v.abs() < 1e-3), "on its surface: {q:?}"),
                1 => assert!(r.iter().filter(|v| v.abs() < 1e-3).count() >= 2, "on an edge: {q:?}"),
                _ => {}
            }
        }
        if from == 2 {
            assert!(parts.iter().any(|(q, _)| rel(*q, host.centre(0.0), host.s).iter().all(|v| *v < -2.0)), "volume: some well inside");
        }
        // The same seed, the same particles (a fresh run of another cache entry).
        let again = emitted(&params(Some(EMITTER), emit3d::EMITTER_LAYER, from, 3.0), 0.75, &Host { def: 99, ..host });
        assert_eq!(parts, again, "{name}: deterministic");
    }
}

#[test]
fn a_moving_emitter_carries_its_births() {
    let host = Host { x0: 40.0, speed: 100.0, s: 8.0, def: 2 };
    let p = params(Some(EMITTER), emit3d::EMITTER_LAYER, 0, 4.0);
    let t = 1.0;
    let dt = 1.0 / 60.0;
    let parts = emitted(&p, t, &host);
    assert!(parts.len() > 50);
    for (q, age) in &parts {
        // Born at the end of a step `age - frac` before now (frac < one step).
        let born = t - *age as f64 + 0.5 * dt;
        let r = rel(*q, host.centre(born), host.s);
        let tol = host.speed * 0.5 * dt as f32 + 1e-3;
        assert!(r[0] < tol && r[1] < 1e-3 && r[2] < 1e-3, "on the cube where it was at its birth ({born:.3} s): {q:?}, {r:?}");
    }
    let newest = parts.iter().filter(|(_, a)| (*a as f64) < dt).count();
    let first = parts.iter().filter(|(q, _)| q[0] < 60.0).count();
    let last = parts.iter().filter(|(q, _)| q[0] > 120.0).count();
    assert!(newest > 0 && first > 5 && last > 5, "a trail from where it started to where it is: {first} early, {last} late");
}

#[test]
fn a_changed_emitter_re_keys_the_cached_simulation() {
    let p = params(Some(EMITTER), emit3d::EMITTER_LAYER, 0, 5.0);
    let at = |host: &Host| emitted(&p, 0.6, host);
    let a = at(&Host { x0: 60.0, speed: 0.0, s: 6.0, def: 3 });
    // Another definition key: the cube elsewhere.
    let b = at(&Host { x0: 150.0, speed: 0.0, s: 6.0, def: 4 });
    assert!(b.iter().all(|(q, _)| q[0] > 140.0), "the new place, not the cached run's");
    // The same definition, other motion (its step keys): re-simulated too.
    let c = at(&Host { x0: 60.0, speed: 50.0, s: 6.0, def: 3 });
    assert_ne!(a, c);
    assert!(c.iter().any(|(q, _)| q[0] > 80.0), "moved with the emitter");
    // And back: the first run again.
    assert_eq!(a, at(&Host { x0: 60.0, speed: 0.0, s: 6.0, def: 3 }));
}

#[test]
fn without_an_emitter_layer_the_producer_emits_as_before() {
    let host = Host { x0: 100.0, speed: 0.0, s: 10.0, def: 5 };
    let producer = emitted(&params(None, 0, 0, 6.0), 0.5, &host);
    assert!(!producer.is_empty());
    assert_eq!(emitted(&params(None, emit3d::EMITTER_LAYER, 0, 6.0), 0.5, &host), producer, "Layer (3D) without a layer");
    assert_eq!(emitted(&params(Some(EMITTER), 0, 0, 6.0), 0.5, &host), producer, "a layer chosen but Emitter ▸ Producer");
    // Saved instances (no Emitter parameters) read Producer.
    let mut saved = params(None, 0, 0, 6.0);
    for id in [emit3d::PW_EMITTER, emit3d::PW_EMIT_FROM, emit3d::PW_EMITTER_LAYER] {
        saved.values.remove(id);
    }
    assert_eq!(emitted(&saved, 0.5, &host), producer, "a saved instance");
}

#[test]
fn a_layer_emitter_renders_on_the_cpu_and_shows_its_controls() {
    let host = Host { x0: 100.0, speed: 0.0, s: 10.0, def: 6 };
    let ctx_of = |p: &Params| {
        let env = EffectEnv { host: Some(&host), ..Default::default() };
        let ctx = EffectCtx { params: p, time: 0.5, layer_size: [LW, LH], seed: 1, adjustment: false, env };
        effectcraft_effects::catalog::gpu_supported(PW, &ctx)
    };
    assert!(!ctx_of(&params(Some(EMITTER), emit3d::EMITTER_LAYER, 0, 1.0)), "Layer (3D): CPU");
    assert!(ctx_of(&params(None, 0, 0, 1.0)), "Producer: GPU as before");
    let shown = |emitter: u32, id: &str| effectcraft_effects::catalog::param_shown(PW, id, &|k| (k == emit3d::PW_EMITTER).then_some(Value::Enum(emitter)));
    for id in [emit3d::PW_EMIT_FROM, emit3d::PW_EMITTER_LAYER] {
        assert!(shown(emit3d::EMITTER_LAYER, id) && !shown(0, id), "{id} only with Layer (3D)");
    }
    assert!(shown(0, emit3d::PW_EMITTER));
}
