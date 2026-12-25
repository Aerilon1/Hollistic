// ---------------------------------------------------------------- Facet Trace's plan input (fx_sig/facet.rs)
//
// `effectcraft_effects::facet::plan::luma_of` on the GPU: one output texel per plan cell of
// g × g source pixels, (r, g, b, luma) as integer-valued floats 0..255. Each channel is
// quantised first (`round(clamp(c, 0, 1) · 255)`, ties to even), then summed and averaged in
// integers, so the bytes read back equal the CPU's.
// Uniforms: u[0] = (g, source width, source height, 0).

@compute @workgroup_size(16, 16)
fn ft_luma(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = textureDimensions(out);
    if (gid.x >= d.x || gid.y >= d.y) {
        return;
    }
    let g = P.u[0].x;
    let w = P.u[0].y;
    let h = P.u[0].z;
    var n = 0u;
    var r = 0u;
    var gg = 0u;
    var b = 0u;
    var l = 0u;
    for (var y = gid.y * g; y < min((gid.y + 1u) * g, h); y = y + 1u) {
        for (var x = gid.x * g; x < min((gid.x + 1u) * g, w); x = x + 1u) {
            let c = textureLoad(src, vec2<i32>(i32(x), i32(y)), 0);
            let qr = u32(round(clamp(c.x, 0.0, 1.0) * 255.0));
            let qg = u32(round(clamp(c.y, 0.0, 1.0) * 255.0));
            let qb = u32(round(clamp(c.z, 0.0, 1.0) * 255.0));
            r = r + qr;
            gg = gg + qg;
            b = b + qb;
            l = l + 2126u * qr + 7152u * qg + 722u * qb;
            n = n + 1u;
        }
    }
    if (n == 0u) {
        textureStore(out, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(0.0));
        return;
    }
    let m = vec4<u32>(min((r + n / 2u) / n, 255u), min((gg + n / 2u) / n, 255u), min((b + n / 2u) / n, 255u), min((l + n * 5000u) / (n * 10000u), 255u));
    textureStore(out, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(f32(m.x), f32(m.y), f32(m.z), f32(m.w)));
}
