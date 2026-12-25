// ---------------------------------------------------------------- fx_sig test kernels (test builds only, fx_sig.rs `test_effect`)

// The kit's pass-through effect: colour × f[0].x (a value of the signal), alpha kept.
@compute @workgroup_size(16, 16)
fn sig_test_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = sig_pixel(gid);
    if (p.x < 0) {
        return;
    }
    let s = textureLoad(src, p, 0);
    let g = P.f[0].x;
    textureStore(out, p, vec4<f32>(s.x * g, s.y * g, s.z * g, s.w));
}

// A pyramid prepass: pixels below luma f[0].x become transparent black.
@compute @workgroup_size(16, 16)
fn sig_test_threshold(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = sig_pixel(gid);
    if (p.x < 0) {
        return;
    }
    let s = textureLoad(src, p, 0);
    textureStore(out, p, select(vec4<f32>(0.0), s, sig_luma(s) >= P.f[0].x));
}

// A pyramid composite: src + f[0].x · aux.
@compute @workgroup_size(16, 16)
fn sig_test_composite(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = sig_pixel(gid);
    if (p.x < 0) {
        return;
    }
    textureStore(out, p, textureLoad(src, p, 0) + textureLoad(aux, p, 0) * P.f[0].x);
}

// Deliberately unbuildable: a valid module, but a workgroup far over every device's limits, so
// its pipeline fails like a kernel a driver's compiler rejects (`a_failing_fx_sig_kernel_falls_back`).
@compute @workgroup_size(1024, 1024, 1)
fn sig_test_broken(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = sig_pixel(gid);
    if (p.x < 0) {
        return;
    }
    textureStore(out, p, vec4<f32>(1.0, 0.0, 1.0, 1.0));
}
