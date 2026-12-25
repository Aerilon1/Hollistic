// ---------------------------------------------------------------- classic (no-AI) upscaling (fx_sig/upscale_classic.rs)
//
// AI Upscale ▸ Model ▸ Classic (no AI) on the GPU: `effectcraft_effects::upscale_classic::upscale`
// step for step — the clamped Lanczos-3 (`uc_rows`, then `uc_cols` with the anti-ring clamp to
// the four nearest input pixels' range), then the robust sharpening (`uc_sharpen`). The taps are
// the CPU's own (`upscale_classic::lanczos3_taps`), in `data`: per output index
// [first, count, floor, w0 … w(K-1)] at a fixed stride per axis, the columns' after the rows'.
//
// u[0] = (row stride, column stride, first column entry, 0)
// f[0] = (anti-ring 0..1, sharpness 0..1, the strongest negative lobe, a flat channel's span)
//
// Direct3D 12 / FXC: no vector component is written by a dynamic index; channels are spelled out.

// The most taps an entry may name (the CPU's Lanczos-3 has at most 25, at its widest minify).
const UC_MAX_TAPS: u32 = 64u;

fn uc_finite(v: f32) -> bool {
    return v == v && abs(v) <= 3.4028234e38;
}

fn uc_chan(v: f32) -> f32 {
    if (uc_finite(v)) {
        return max(v, 0.0);
    }
    return 0.0;
}

// upscale_classic::tidy: no negative channel, alpha in 0..1, non-finite values 0.
fn uc_tidy(p: vec4<f32>) -> vec4<f32> {
    var a = 0.0;
    if (uc_finite(p.w)) {
        a = clamp(p.w, 0.0, 1.0);
    }
    return vec4<f32>(uc_chan(p.x), uc_chan(p.y), uc_chan(p.z), a);
}

// The horizontal pass: `src` (the input) to the output width, the input's rows.
@compute @workgroup_size(16, 16)
fn uc_rows(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = sig_pixel(gid);
    if (p.x < 0) {
        return;
    }
    let base = u32(p.x) * P.u[0].x;
    let first = i32(data[base]);
    let n = min(u32(data[base + 1u]), UC_MAX_TAPS);
    var acc = vec4<f32>(0.0);
    for (var j = 0u; j < n; j = j + 1u) {
        acc = acc + tex_get_clamped(src, first + i32(j), p.y) * data[base + 3u + j];
    }
    textureStore(out, p, acc);
}

// The vertical pass: `src` (the rows' result) to the output size, then the anti-ring clamp to
// the range of the four input (`aux`) pixels around the output pixel's input point.
@compute @workgroup_size(16, 16)
fn uc_cols(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = sig_pixel(gid);
    if (p.x < 0) {
        return;
    }
    let bx = u32(p.x) * P.u[0].x;
    let by = P.u[0].z + u32(p.y) * P.u[0].y;
    let first = i32(data[by]);
    let n = min(u32(data[by + 1u]), UC_MAX_TAPS);
    var acc = vec4<f32>(0.0);
    for (var j = 0u; j < n; j = j + 1u) {
        acc = acc + tex_get_clamped(src, p.x, first + i32(j)) * data[by + 3u + j];
    }
    var o = uc_tidy(acc);
    let ring = P.f[0].x;
    if (ring > 0.0) {
        let x0 = i32(data[bx + 2u]);
        let y0 = i32(data[by + 2u]);
        let q0 = tex_get_clamped(aux, x0, y0);
        let q1 = tex_get_clamped(aux, x0 + 1, y0);
        let q2 = tex_get_clamped(aux, x0, y0 + 1);
        let q3 = tex_get_clamped(aux, x0 + 1, y0 + 1);
        let mn = min(min(min(q0, q1), q2), q3);
        let mx = max(max(max(q0, q1), q2), q3);
        o = o + (clamp(o, mn, mx) - o) * ring;
    }
    textureStore(out, p, uc_tidy(o));
}

// upscale_classic::sharpen's per-channel limit of the lobe `l`: the result stays in the range of
// the centre `c` and its four neighbours; a channel flat to within `flat` (upscale_classic::FLAT) doesn't limit it.
fn uc_lim(l: f32, c: f32, n0: f32, n1: f32, n2: f32, n3: f32, flat: f32) -> f32 {
    var o = l;
    let sum = n0 + n1 + n2 + n3;
    let mn = min(min(min(min(c, n0), n1), n2), n3);
    let mx = max(max(max(max(c, n0), n1), n2), n3);
    if (mx - mn <= flat * max(abs(mx), 1.0)) {
        return o;
    }
    let lo = sum - 4.0 * mn;
    if (lo > 1e-7) {
        o = max(o, (mn - c) / lo);
    }
    let hi = sum - 4.0 * mx;
    if (hi < -1e-7) {
        o = max(o, (mx - c) / hi);
    }
    return o;
}

// The robust sharpening (same size): (c + l·(n + s + e + w)) / (1 + 4l), l limited per channel.
@compute @workgroup_size(16, 16)
fn uc_sharpen(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = sig_pixel(gid);
    if (p.x < 0) {
        return;
    }
    let c = tex_get_clamped(src, p.x, p.y);
    let n0 = tex_get_clamped(src, p.x, p.y - 1);
    let n1 = tex_get_clamped(src, p.x, p.y + 1);
    let n2 = tex_get_clamped(src, p.x - 1, p.y);
    let n3 = tex_get_clamped(src, p.x + 1, p.y);
    var l = -P.f[0].z;
    l = uc_lim(l, c.x, n0.x, n1.x, n2.x, n3.x, P.f[0].w);
    l = uc_lim(l, c.y, n0.y, n1.y, n2.y, n3.y, P.f[0].w);
    l = uc_lim(l, c.z, n0.z, n1.z, n2.z, n3.z, P.f[0].w);
    l = uc_lim(l, c.w, n0.w, n1.w, n2.w, n3.w, P.f[0].w);
    l = min(l, 0.0) * P.f[0].y;
    let d = 1.0 + 4.0 * l;
    if (d <= 1e-3) {
        textureStore(out, p, c);
        return;
    }
    textureStore(out, p, uc_tidy((c + l * (n0 + n1 + n2 + n3)) / d));
}
