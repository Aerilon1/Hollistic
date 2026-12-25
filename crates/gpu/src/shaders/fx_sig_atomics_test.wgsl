// Test kernels of the atomics module (`fx_sig/atomics_tests.rs`): a family of its
// own, so the module's reuse by another family is what the tests exercise.

struct Params {
    u: array<vec4<u32>, 4>,
    f: array<vec4<f32>, 8>,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> r0: array<f32>;
@group(0) @binding(2) var<storage, read> r1: array<f32>;
@group(0) @binding(3) var<storage, read> r2: array<f32>;
@group(0) @binding(4) var<storage, read> r3: array<f32>;
@group(0) @binding(5) var<storage, read_write> w0: array<f32>;
@group(0) @binding(6) var<storage, read_write> w1: array<f32>;

// Global stage: value r0[i] (× one, P.f[0].x) added to sum u32(r1[i]). u[0] = (w, h).
@compute @workgroup_size(16, 16, 1)
fn at_test_sum(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = P.u[0].x;
    let h = P.u[0].y;
    if (g.x >= w || g.y >= h) {
        return;
    }
    let i = g.y * w + g.x;
    at_add(u32(r1[i]), at_q(r0[i], P.f[0].x));
}

var<workgroup> at_t_bins: array<atomic<i32>, 4>;

// Two stages: a 16 × 16 tile sums its values (× one) per bin (u32(r1[i]) < 4) in workgroup
// memory, then each bin's partial goes to the global sum. u[0] = (w, h).
@compute @workgroup_size(16, 16, 1)
fn at_test_tile(@builtin(global_invocation_id) g: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let w = P.u[0].x;
    let h = P.u[0].y;
    if (li < 4u) {
        atomicStore(&at_t_bins[li], 0);
    }
    workgroupBarrier();
    if (g.x < w && g.y < h) {
        let i = g.y * w + g.x;
        let bin = min(u32(r1[i]), 3u);
        atomicAdd(&at_t_bins[bin], i32(round(r0[i] * P.f[0].x)));
    }
    workgroupBarrier();
    if (li < 4u) {
        let v = atomicLoad(&at_t_bins[li]);
        if (v != 0) {
            at_add_i32(li, v);
        }
    }
}

// Sum i as f32 (`at_f32`) → w0[i]. u[0].x = sums.
@compute @workgroup_size(64, 1, 1)
fn at_test_read(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= P.u[0].x) {
        return;
    }
    w0[g.x] = at_f32(at_get(g.x));
}
