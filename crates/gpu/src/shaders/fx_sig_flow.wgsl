// GPU dense optical flow (`fx_sig/flow`): the Good tier of `crates/flow` on the
// GPU. A self-contained module (its own shader module, bind group layout and pipelines): a
// compile error here disables GPU flow only (the CPU reference runs instead), never the
// compositor's kernels.
//
// Everything works on single-channel f32 planes and interleaved packs in storage buffers:
// - plane: one f32 per pixel (the structure image's luma);
// - pack: [img, gx, gy] per pixel (a pyramid level, `flow::Level`);
// - pack2: [gxx, gxy, gyy] per pixel (the level's second derivatives, `refine::second`);
// - a structure image of `ch` channels (Tracking Prep ▸ Edge / Lines): planes are
//   channel-planar (channel c at c·w·h), packs interleave the channels per pixel (pixel i,
//   channel c, component j at 3·(i·ch + c) + j; one channel: the layout above), and the DIS,
//   refinement and consistency kernels sum the channels with their weights (`ofl_wt`);
// - field: [u, v] per pixel; sys: [a11, a12, a22, b1, b2, ps] per pixel.
//
// Direct3D 12 / FXC rules: no write to a dynamically indexed vector component (every write is a
// whole array element of an f32 array, or a whole vec4 in workgroup memory), no function-local
// arrays, barriers only in uniform control flow (loops bounded by constants or uniforms, the
// data-dependent steps masked instead of breaking). Determinism: no atomics; every reduction runs
// in a fixed tree order.

struct Params {
    u: array<vec4<u32>, 4>,
    f: array<vec4<f32>, 8>,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> r0: array<f32>;
@group(0) @binding(2) var<storage, read> r1: array<f32>;
@group(0) @binding(3) var<storage, read> r2: array<f32>;
@group(0) @binding(4) var<storage, read> r3: array<f32>;
@group(0) @binding(5) var<storage, read> r4: array<f32>;
@group(0) @binding(6) var<storage, read> r5: array<f32>;
@group(0) @binding(7) var<storage, read_write> w0: array<f32>;
@group(0) @binding(8) var<storage, read_write> w1: array<f32>;

// ---------------------------------------------------------------- helpers

fn ofl_finite(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

// Bilinear corners of continuous plane coordinates (`fx` = x − 0.5, `fy` = y − 0.5) on a w × h
// grid, edges repeated (`track::Plane::sample` and `flow::field::sample` agree everywhere).
struct Bil {
    i00: u32,
    i10: u32,
    i01: u32,
    i11: u32,
    tx: f32,
    ty: f32,
};

fn ofl_bil(fx: f32, fy: f32, w: u32, h: u32) -> Bil {
    let x0f = floor(fx);
    let y0f = floor(fy);
    let tx = fx - x0f;
    let ty = fy - y0f;
    let wm = i32(w) - 1;
    let hm = i32(h) - 1;
    // Far-away coordinates clamp before the integer conversion.
    let x0 = i32(clamp(x0f, -2.0, f32(w) + 1.0));
    let y0 = i32(clamp(y0f, -2.0, f32(h) + 1.0));
    let xa = u32(clamp(x0, 0, wm));
    let xb = u32(clamp(x0 + 1, 0, wm));
    let ya = u32(clamp(y0, 0, hm));
    let yb = u32(clamp(y0 + 1, 0, hm));
    var b: Bil;
    b.i00 = ya * w + xa;
    b.i10 = ya * w + xb;
    b.i01 = yb * w + xa;
    b.i11 = yb * w + xb;
    b.tx = tx;
    b.ty = ty;
    return b;
}

fn ofl_mix(a: f32, b: f32, c: f32, d: f32, tx: f32, ty: f32) -> f32 {
    let top = a + (b - a) * tx;
    let bot = c + (d - c) * tx;
    return top + (bot - top) * ty;
}

// Channel `c` of the 3-channel pack in r1 / r2 / r3 at plane coordinates (fx, fy).
fn ofl_pack1(c: u32, k: Bil) -> f32 {
    return ofl_mix(r1[3u * k.i00 + c], r1[3u * k.i10 + c], r1[3u * k.i01 + c], r1[3u * k.i11 + c], k.tx, k.ty);
}
fn ofl_pack2(c: u32, k: Bil) -> f32 {
    return ofl_mix(r2[3u * k.i00 + c], r2[3u * k.i10 + c], r2[3u * k.i01 + c], r2[3u * k.i11 + c], k.tx, k.ty);
}
fn ofl_pack3(c: u32, k: Bil) -> f32 {
    return ofl_mix(r3[3u * k.i00 + c], r3[3u * k.i10 + c], r3[3u * k.i01 + c], r3[3u * k.i11 + c], k.tx, k.ty);
}

// multi-channel packs: the index of pixel `i`'s channel `c` (of `ch`), component `j`.
fn ofl_at(i: u32, ch: u32, c: u32, j: u32) -> u32 {
    return 3u * (i * ch + c) + j;
}
// Channel `c` (of `ch`), component `j` of the multi-channel pack in r1 / r2 / r3 at (fx, fy).
fn ofl_cpack1(ch: u32, c: u32, j: u32, k: Bil) -> f32 {
    return ofl_mix(r1[ofl_at(k.i00, ch, c, j)], r1[ofl_at(k.i10, ch, c, j)], r1[ofl_at(k.i01, ch, c, j)], r1[ofl_at(k.i11, ch, c, j)], k.tx, k.ty);
}
fn ofl_cpack2(ch: u32, c: u32, j: u32, k: Bil) -> f32 {
    return ofl_mix(r2[ofl_at(k.i00, ch, c, j)], r2[ofl_at(k.i10, ch, c, j)], r2[ofl_at(k.i01, ch, c, j)], r2[ofl_at(k.i11, ch, c, j)], k.tx, k.ty);
}
fn ofl_cpack3(ch: u32, c: u32, j: u32, k: Bil) -> f32 {
    return ofl_mix(r3[ofl_at(k.i00, ch, c, j)], r3[ofl_at(k.i10, ch, c, j)], r3[ofl_at(k.i01, ch, c, j)], r3[ofl_at(k.i11, ch, c, j)], k.tx, k.ty);
}
// Channel `c`'s weight (of the four in `v`), by selects: no dynamically indexed vector read (FXC).
fn ofl_wt(v: vec4<f32>, c: u32) -> f32 {
    return select(select(select(v.w, v.z, c == 2u), v.y, c == 1u), v.x, c == 0u);
}

// A vector field in r0 / r1 / r2 / r3 at plane coordinates.
fn ofl_vec0(k: Bil) -> vec2<f32> {
    let u = ofl_mix(r0[2u * k.i00], r0[2u * k.i10], r0[2u * k.i01], r0[2u * k.i11], k.tx, k.ty);
    let v = ofl_mix(r0[2u * k.i00 + 1u], r0[2u * k.i10 + 1u], r0[2u * k.i01 + 1u], r0[2u * k.i11 + 1u], k.tx, k.ty);
    return vec2<f32>(u, v);
}
fn ofl_vec1(k: Bil) -> vec2<f32> {
    let u = ofl_mix(r1[2u * k.i00], r1[2u * k.i10], r1[2u * k.i01], r1[2u * k.i11], k.tx, k.ty);
    let v = ofl_mix(r1[2u * k.i00 + 1u], r1[2u * k.i10 + 1u], r1[2u * k.i01 + 1u], r1[2u * k.i11 + 1u], k.tx, k.ty);
    return vec2<f32>(u, v);
}
fn ofl_vec2(k: Bil) -> vec2<f32> {
    let u = ofl_mix(r2[2u * k.i00], r2[2u * k.i10], r2[2u * k.i01], r2[2u * k.i11], k.tx, k.ty);
    let v = ofl_mix(r2[2u * k.i00 + 1u], r2[2u * k.i10 + 1u], r2[2u * k.i01 + 1u], r2[2u * k.i11 + 1u], k.tx, k.ty);
    return vec2<f32>(u, v);
}
fn ofl_vec3(k: Bil) -> vec2<f32> {
    let u = ofl_mix(r3[2u * k.i00], r3[2u * k.i10], r3[2u * k.i01], r3[2u * k.i11], k.tx, k.ty);
    let v = ofl_mix(r3[2u * k.i00 + 1u], r3[2u * k.i10 + 1u], r3[2u * k.i01 + 1u], r3[2u * k.i11 + 1u], k.tx, k.ty);
    return vec2<f32>(u, v);
}

fn ofl_clampi(v: i32, n: u32) -> u32 {
    return u32(clamp(v, 0, i32(n) - 1));
}

// ---------------------------------------------------------------- pyramid

// Horizontal pass of the σ 1 Gaussian (7 taps in f[0].xyzw, f[1].xyz): r0 plane → w0, w × h.
// Channel g.z of a channel-planar plane (the dispatch's z is the channel count).
@compute @workgroup_size(16, 16, 1)
fn ofl_blur_h(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = P.u[0].x;
    let h = P.u[0].y;
    if (g.x >= w || g.y >= h) {
        return;
    }
    let x = i32(g.x);
    let row = g.z * w * h + g.y * w;
    let k0 = P.f[0];
    let k1 = P.f[1];
    var acc = 0.0;
    acc = acc + k0.x * r0[row + ofl_clampi(x - 3, w)];
    acc = acc + k0.y * r0[row + ofl_clampi(x - 2, w)];
    acc = acc + k0.z * r0[row + ofl_clampi(x - 1, w)];
    acc = acc + k0.w * r0[row + ofl_clampi(x, w)];
    acc = acc + k1.x * r0[row + ofl_clampi(x + 1, w)];
    acc = acc + k1.y * r0[row + ofl_clampi(x + 2, w)];
    acc = acc + k1.z * r0[row + ofl_clampi(x + 3, w)];
    w0[row + g.x] = acc;
}

// The vertical pass of the Gaussian at (x, y) of the w × h plane at `base` in r0.
fn ofl_blur_v(base: u32, x: u32, y: i32, w: u32, h: u32) -> f32 {
    let k0 = P.f[0];
    let k1 = P.f[1];
    var acc = 0.0;
    acc = acc + k0.x * r0[base + ofl_clampi(y - 3, h) * w + x];
    acc = acc + k0.y * r0[base + ofl_clampi(y - 2, h) * w + x];
    acc = acc + k0.z * r0[base + ofl_clampi(y - 1, h) * w + x];
    acc = acc + k0.w * r0[base + ofl_clampi(y, h) * w + x];
    acc = acc + k1.x * r0[base + ofl_clampi(y + 1, h) * w + x];
    acc = acc + k1.y * r0[base + ofl_clampi(y + 2, h) * w + x];
    acc = acc + k1.z * r0[base + ofl_clampi(y + 3, h) * w + x];
    return acc;
}

// The vertical Gaussian pass and the 2 × 2 box reduction (`Plane::downsample`): r0 (the
// horizontal pass, w × h) → w0 (ow × oh).
@compute @workgroup_size(16, 16, 1)
fn ofl_down(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = P.u[0].x;
    let h = P.u[0].y;
    let ow = P.u[0].z;
    let oh = P.u[0].w;
    if (g.x >= ow || g.y >= oh) {
        return;
    }
    let sx = 2u * g.x;
    let sy = i32(2u * g.y);
    let xa = min(sx, w - 1u);
    let xb = min(sx + 1u, w - 1u);
    let ya = ofl_clampi(sy, h);
    let yb = ofl_clampi(sy + 1, h);
    // Channel g.z.
    let base = g.z * w * h;
    let a = ofl_blur_v(base, xa, i32(ya), w, h);
    let b = ofl_blur_v(base, xb, i32(ya), w, h);
    let c = ofl_blur_v(base, xa, i32(yb), w, h);
    let d = ofl_blur_v(base, xb, i32(yb), w, h);
    w0[g.z * ow * oh + g.y * ow + g.x] = (a + b + c + d) * 0.25;
}

// Central-difference gradients (`Plane::gradients`): r0 plane → w0 pack [img, gx, gy].
// u[0].z channels (0: one); channel g.z of the channel-planar plane.
@compute @workgroup_size(16, 16, 1)
fn ofl_grad(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = P.u[0].x;
    let h = P.u[0].y;
    let ch = max(P.u[0].z, 1u);
    if (g.x >= w || g.y >= h || g.z >= ch) {
        return;
    }
    let x = i32(g.x);
    let y = i32(g.y);
    let i = g.y * w + g.x;
    let base = g.z * w * h;
    let gx = 0.5 * (r0[base + g.y * w + ofl_clampi(x + 1, w)] - r0[base + g.y * w + ofl_clampi(x - 1, w)]);
    let gy = 0.5 * (r0[base + ofl_clampi(y + 1, h) * w + g.x] - r0[base + ofl_clampi(y - 1, h) * w + g.x]);
    let o = ofl_at(i, ch, g.z, 0u);
    w0[o] = r0[base + i];
    w0[o + 1u] = gx;
    w0[o + 2u] = gy;
}

// Second derivatives of a pack's gradients (`refine::second`): r0 pack → w0 pack2 [gxx, gxy, gyy].
// u[0].z channels (0: one); channel g.z.
@compute @workgroup_size(16, 16, 1)
fn ofl_grad2(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = P.u[0].x;
    let h = P.u[0].y;
    let ch = max(P.u[0].z, 1u);
    if (g.x >= w || g.y >= h || g.z >= ch) {
        return;
    }
    let x = i32(g.x);
    let y = i32(g.y);
    let c = g.z;
    let i = g.y * w + g.x;
    let l = ofl_at(g.y * w + ofl_clampi(x - 1, w), ch, c, 0u);
    let r = ofl_at(g.y * w + ofl_clampi(x + 1, w), ch, c, 0u);
    let u = ofl_at(ofl_clampi(y - 1, h) * w + g.x, ch, c, 0u);
    let d = ofl_at(ofl_clampi(y + 1, h) * w + g.x, ch, c, 0u);
    let o = ofl_at(i, ch, c, 0u);
    w0[o] = 0.5 * (r0[r + 1u] - r0[l + 1u]);
    w0[o + 1u] = 0.5 * (r0[d + 1u] - r0[u + 1u]);
    w0[o + 2u] = 0.5 * (r0[d + 2u] - r0[u + 2u]);
}

// ---------------------------------------------------------------- DIS

// The global motion's field at a level (`dis::seed_field`): u[0].z = 1 with a homography H in
// f[0..3] as the rows of H − I (so a near-identity motion keeps its precision in f32; f[0].w =
// 2^level), else zero. → w0 field.
@compute @workgroup_size(16, 16, 1)
fn ofl_seed(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = P.u[0].x;
    let h = P.u[0].y;
    if (g.x >= w || g.y >= h) {
        return;
    }
    let i = g.y * w + g.x;
    var v = vec2<f32>(0.0, 0.0);
    if (P.u[0].z == 1u) {
        let k = P.f[0].w;
        let px = (f32(g.x) + 0.5) * k;
        let py = (f32(g.y) + 0.5) * k;
        let a = P.f[0];
        let b = P.f[1];
        let c = P.f[2];
        // q − p = (H p) / z − p = ((H − I) p − (z − 1) p) / z.
        let zm1 = c.x * px + c.y * py + c.z;
        var z = 1.0 + zm1;
        if (abs(z) < 1e-12) {
            z = 1e-12;
        }
        let vx = ((a.x * px + a.y * py + a.z) - zm1 * px) / z / k;
        let vy = ((b.x * px + b.y * py + b.z) - zm1 * py) / z / k;
        if (ofl_finite(vx) && ofl_finite(vy)) {
            v = vec2<f32>(vx, vy);
        }
    }
    w0[2u * i] = v.x;
    w0[2u * i + 1u] = v.y;
}

// A coarse field (r0, cw × ch) on the next finer grid (fw × fh), vectors × 2 (`dis::upsample`).
@compute @workgroup_size(16, 16, 1)
fn ofl_upsample(@builtin(global_invocation_id) g: vec3<u32>) {
    let fw = P.u[0].x;
    let fh = P.u[0].y;
    let cw = P.u[0].z;
    let ch = P.u[0].w;
    if (g.x >= fw || g.y >= fh) {
        return;
    }
    let x = (f32(g.x) + 0.5) / 2.0;
    let y = (f32(g.y) + 0.5) / 2.0;
    let v = ofl_vec0(ofl_bil(x - 0.5, y - 0.5, cw, ch));
    let i = g.y * fw + g.x;
    w0[2u * i] = v.x * 2.0;
    w0[2u * i + 1u] = v.y * 2.0;
}

// The patch grid along a side of n (`dis::grid`): `nreg` origins every `s`, plus `n − 8` when
// that isn't one of them.
fn ofl_origin(k: u32, n: u32, s: u32, nreg: u32) -> u32 {
    return select(n - 8u, k * s, k < nreg);
}

// Origins ≤ v (v may be negative: none).
fn ofl_count_le(v: i32, n: u32, s: u32, nreg: u32) -> u32 {
    if (v < 0) {
        return 0u;
    }
    let c = min(u32(v) / s + 1u, nreg);
    let last = n - 8u;
    let extra = (nreg - 1u) * s != last && i32(last) <= v;
    return c + select(0u, 1u, extra);
}

var<workgroup> ofl_red: array<vec4<f32>, 64>;

// A segment anchors' hint (`flow::dis::Hint::at`): the full-resolution field in
// r4 ([u, v] per pixel, hw × hh) and its confidence in r5, read nearest at level point (x, y) of
// a level whose scale is `k` (the pyramid's power of two): (u / k, v / k, 1) where the confidence
// is at least `min_conf` and the vector finite, else (0, 0, 0).
fn ofl_hint(x: f32, y: f32, k: f32, hw: u32, hh: u32, min_conf: f32) -> vec3<f32> {
    let fx = floor(x * k);
    let fy = floor(y * k);
    if (!(fx >= 0.0 && fy >= 0.0) || hw == 0u || hh == 0u) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let ix = u32(min(fx, f32(hw - 1u)));
    let iy = u32(min(fy, f32(hh - 1u)));
    let i = iy * hw + ix;
    let u = r4[2u * i];
    let v = r4[2u * i + 1u];
    if (!(r5[i] >= min_conf) || !ofl_finite(u) || !ofl_finite(v)) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    return vec3<f32>(u / k, v / k, 1.0);
}

// The coarsest level's start from the hint (`dis::coarse_to_fine_hinted`): where
// it is confident at a pixel's centre, the field (w0, w × h) takes it. u[0] = (w, h, hint w,
// hint h), f[0] = (min_conf, k); r4 / r5 the hint (`ofl_hint`).
@compute @workgroup_size(16, 16, 1)
fn ofl_hint_start(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = P.u[0].x;
    let h = P.u[0].y;
    if (g.x >= w || g.y >= h) {
        return;
    }
    let t = ofl_hint(f32(g.x) + 0.5, f32(g.y) + 0.5, P.f[0].y, P.u[0].z, P.u[0].w, P.f[0].x);
    if (t.z > 0.5) {
        let i = g.y * w + g.x;
        w0[2u * i] = t.x;
        w0[2u * i + 1u] = t.y;
    }
}

// A workgroup sum of `v` in a fixed tree order (every invocation gets it).
fn ofl_reduce(li: u32, v: vec4<f32>) -> vec4<f32> {
    workgroupBarrier();
    ofl_red[li] = v;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s = s >> 1u) {
        if (li < s) {
            ofl_red[li] = ofl_red[li] + ofl_red[li + s];
        }
        workgroupBarrier();
    }
    return ofl_red[0];
}

// One invocation's terms of a patch's error at `u`: (r², gx·r, gy·r) with r = B(x + u) − T(x).
// Summed over the `ch` channels with their weights `wv` (the template, its
// gradients: pixel `i` of the A pack in r0).
fn ofl_terms(fx: f32, fy: f32, u: vec2<f32>, i: u32, ch: u32, wv: vec4<f32>, w: u32, h: u32) -> vec4<f32> {
    let k = ofl_bil(fx + u.x, fy + u.y, w, h);
    var acc = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    for (var c = 0u; c < ch; c = c + 1u) {
        let o = ofl_at(i, ch, c, 0u);
        let wt = ofl_wt(wv, c);
        let r = ofl_cpack1(ch, c, 0u, k) - r0[o];
        acc = acc + vec4<f32>(wt * r * r, wt * r0[o + 1u] * r, wt * r0[o + 2u] * r, 0.0);
    }
    return acc;
}

// DIS patch search (`dis::Patch::solve`): one 8 × 8 workgroup per patch of the stride grid
// (u[0] = (w, h, nx, ny), u[1] = (stride, iters, nreg x, nreg y)); r0 A pack, r1 B pack, r2 the
// propagated field, r3 the background field → w0 the patch vectors (nx × ny).
// u[2].y = 1: a segment anchors' hint in r4 / r5 (`ofl_hint`; u[2].zw its size, f[2] = (min_conf,
// k, HINT_LEAD)) is a third start and a textureless patch's answer (`dis::Patch::solve`).
// f[2].w: the background lead (`DisOpts::lead`, Motion Sensitivity; 0 reads 0.95). The template, its
// gradients and the Hessian stay in registers / workgroup memory; the Gauss–Newton loop runs a
// fixed `iters` times with the CPU's early stops as a mask, so every barrier is uniform.
@compute @workgroup_size(8, 8, 1)
fn ofl_dis_patch(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let w = P.u[0].x;
    let h = P.u[0].y;
    let nx = P.u[0].z;
    let stride = P.u[1].x;
    let iters = P.u[1].y;
    // u[2].x channels (0: one), f[1] their weights.
    let ch = max(P.u[2].x, 1u);
    let wv = P.f[1];
    let px = ofl_origin(wg.x, w, stride, P.u[1].z);
    let py = ofl_origin(wg.y, h, stride, P.u[1].w);
    let i = (py + l.y) * w + px + l.x;
    let fx = f32(px + l.x);
    let fy = f32(py + l.y);
    var hv = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    for (var c = 0u; c < ch; c = c + 1u) {
        let o = ofl_at(i, ch, c, 0u);
        let wt = ofl_wt(wv, c);
        let gx = r0[o + 1u];
        let gy = r0[o + 2u];
        hv = hv + vec4<f32>(wt * gx * gx, wt * gx * gy, wt * gy * gy, 0.0);
    }
    let hs = ofl_reduce(li, hv);
    let h00 = hs.x;
    let h01 = hs.y;
    let h11 = hs.z;
    let tr = h00 + h11;
    let lam = 1e-3 * tr;
    let a00 = h00 + lam;
    let a11 = h11 + lam;
    let det = a00 * a11 - h01 * h01;
    let degenerate = !(tr > 1e-12) || !ofl_finite(tr) || !(det > 1e-18) || !ofl_finite(det);
    let inv0 = a11 / det;
    let inv1 = -h01 / det;
    let inv2 = a00 / det;
    // The propagated vector and the background hypothesis at the patch centre.
    let cx = f32(px) + 4.0;
    let cy = f32(py) + 4.0;
    let prop = ofl_vec2(ofl_bil(cx - 0.5, cy - 0.5, w, h));
    let bgv = ofl_vec3(ofl_bil(cx - 0.5, cy - 0.5, w, h));
    let ep = ofl_reduce(li, ofl_terms(fx, fy, prop, i, ch, wv, w, h));
    let eb = ofl_reduce(li, ofl_terms(fx, fy, bgv, i, ch, wv, w, h));
    let same = prop.x == bgv.x && prop.y == bgv.y;
    let lead = select(0.95, P.f[2].w, P.f[2].w > 0.0);
    let keep_prop = same || ep.x < lead * eb.x;
    var start = select(bgv, prop, keep_prop);
    // The hint, taken when it matches clearly better than the start so far.
    var hint = vec3<f32>(0.0, 0.0, 0.0);
    if (P.u[2].y == 1u) {
        hint = ofl_hint(cx, cy, P.f[2].y, P.u[2].z, P.u[2].w, P.f[2].x);
        let hv = hint.xy;
        let eh = ofl_reduce(li, ofl_terms(fx, fy, hv, i, ch, wv, w, h));
        let es = select(eb.x, ep.x, keep_prop);
        if (hint.z > 0.5 && !(hv.x == start.x && hv.y == start.y) && eh.x < P.f[2].z * es) {
            start = hv;
        }
    }
    var u = start;
    // The CPU's best starts at +∞ (no error here comes near f32's largest value).
    var best_e = 3.0e38;
    var best_u = start;
    var done = false;
    for (var it = 0u; it < iters; it = it + 1u) {
        let s = ofl_reduce(li, ofl_terms(fx, fy, u, i, ch, wv, w, h));
        if (!done) {
            if (s.x < best_e) {
                best_e = s.x;
                best_u = u;
            }
            let du = vec2<f32>(inv0 * s.y + inv1 * s.z, inv1 * s.y + inv2 * s.z);
            if (!ofl_finite(du.x) || !ofl_finite(du.y)) {
                done = true;
            } else {
                u = u - du;
                if (du.x * du.x + du.y * du.y < 1e-6) {
                    done = true;
                }
            }
        }
    }
    let s = ofl_reduce(li, ofl_terms(fx, fy, u, i, ch, wv, w, h));
    if (s.x < best_e) {
        best_u = u;
    }
    var v = best_u;
    let dx = v.x - start.x;
    let dy = v.y - start.y;
    if (!(sqrt(dx * dx + dy * dy) <= 8.0) || !ofl_finite(v.x) || !ofl_finite(v.y)) {
        v = start;
    }
    if (degenerate) {
        // A textureless patch takes the hint where there is one.
        v = select(bgv, hint.xy, hint.z > 0.5);
    }
    if (li == 0u) {
        let k = wg.y * nx + wg.x;
        w0[2u * k] = v.x;
        w0[2u * k + 1u] = v.y;
    }
}

// DIS densification (`dis::dis_level`'s gather): each pixel averages the vectors of the patches
// covering it, weighted by 1 / max(1, |B(x + u) − A(x)|·255). u[0] = (w, h, nx, ny), u[1] =
// (stride, 0, nreg x, nreg y), f[0] = (luma weight, weight sum); r0 A pack, r1 B pack, r2 the
// patch vectors, r3 the field before (kept where no patch covers) → w0. u[2].x
// channels (0: one), f[1] their weights: the error is Σ w_c·|B_c − A_c|.
@compute @workgroup_size(16, 16, 1)
fn ofl_dis_dense(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = P.u[0].x;
    let h = P.u[0].y;
    if (g.x >= w || g.y >= h) {
        return;
    }
    let nx = P.u[0].z;
    let stride = P.u[1].x;
    let nrx = P.u[1].z;
    let nry = P.u[1].w;
    let wsum = P.f[0].y;
    let ch = max(P.u[2].x, 1u);
    let wv = P.f[1];
    let x = i32(g.x);
    let y = i32(g.y);
    let c0 = ofl_count_le(x - 8, w, stride, nrx);
    let c1 = ofl_count_le(x, w, stride, nrx);
    let q0 = ofl_count_le(y - 8, h, stride, nry);
    let q1 = ofl_count_le(y, h, stride, nry);
    let i = g.y * w + g.x;
    var ax = 0.0;
    var ay = 0.0;
    var ws = 0.0;
    for (var r = q0; r < q1; r = r + 1u) {
        for (var c = c0; c < c1; c = c + 1u) {
            let k = r * nx + c;
            let ux = r2[2u * k];
            let uy = r2[2u * k + 1u];
            let kb = ofl_bil(f32(g.x) + ux, f32(g.y) + uy, w, h);
            var d = 0.0;
            for (var cc = 0u; cc < ch; cc = cc + 1u) {
                d = d + ofl_wt(wv, cc) * abs(ofl_cpack1(ch, cc, 0u, kb) - r0[ofl_at(i, ch, cc, 0u)]);
            }
            let wt = 1.0 / max(d / wsum * 255.0, 1.0);
            ax = ax + wt * ux;
            ay = ay + wt * uy;
            ws = ws + wt;
        }
    }
    if (ws > 0.0) {
        w0[2u * i] = ax / ws;
        w0[2u * i + 1u] = ay / ws;
    } else {
        w0[2u * i] = r3[2u * i];
        w0[2u * i + 1u] = r3[2u * i + 1u];
    }
}

// ---------------------------------------------------------------- refinement

// The per-pixel linear system of one fixed-point iteration (`refine::refine`'s `sys`):
// u[0] = (w, h, weight plane present, 0), f[0] = (alpha, gamma, delta, luma weight); r0 A pack,
// r1 B pack, r2 B pack2, r3 the field, r4 the increment, r5 the smoothness weight plane → w0 sys.
@compute @workgroup_size(16, 16, 1)
fn ofl_refine_coef(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = P.u[0].x;
    let h = P.u[0].y;
    if (g.x >= w || g.y >= h) {
        return;
    }
    let alpha = P.f[0].x;
    let gamma = P.f[0].y;
    let delta = P.f[0].z;
    // u[0].w channels (0: one), f[1] their weights (f[0].w: channel 0's).
    let ch = max(P.u[0].w, 1u);
    let wv = P.f[1];
    let eps2 = 0.001;
    let zeta2 = 0.1;
    let sc = 255.0;
    let i = g.y * w + g.x;
    let fu = r3[2u * i];
    let fv = r3[2u * i + 1u];
    let du = r4[2u * i];
    let dv = r4[2u * i + 1u];
    let qx = f32(g.x) + 0.5 + fu;
    let qy = f32(g.y) + 0.5 + fv;
    var a11 = 0.0;
    var a12 = 0.0;
    var a22 = 0.0;
    var b1 = 0.0;
    var b2 = 0.0;
    let inside = qx >= 0.0 && qx < f32(w) && qy >= 0.0 && qy < f32(h);
    let k = ofl_bil(qx - 0.5, qy - 0.5, w, h);
    for (var c = 0u; c < ch; c = c + 1u) {
        let wc = ofl_wt(wv, c);
        if (!inside || !(wc > 0.0)) {
            continue;
        }
        let s0 = ofl_cpack1(ch, c, 0u, k);
        let s1 = ofl_cpack1(ch, c, 1u, k);
        let s2 = ofl_cpack1(ch, c, 2u, k);
        let s3 = ofl_cpack2(ch, c, 0u, k);
        let s4 = ofl_cpack2(ch, c, 1u, k);
        let s5 = ofl_cpack2(ch, c, 2u, k);
        let o = ofl_at(i, ch, c, 0u);
        let i0 = r0[o];
        let i0x = r0[o + 1u];
        let i0y = r0[o + 2u];
        let ix = 0.5 * (s1 + i0x) * sc;
        let iy = 0.5 * (s2 + i0y) * sc;
        let ixx = s3 * sc;
        let ixy = s4 * sc;
        let iyy = s5 * sc;
        let iz = (s0 - i0) * sc;
        let ixz = (s1 - i0x) * sc;
        let iyz = (s2 - i0y) * sc;
        let bb0 = 1.0 / (ix * ix + iy * iy + zeta2);
        let bx = 1.0 / (ixx * ixx + ixy * ixy + zeta2);
        let by = 1.0 / (ixy * ixy + iyy * iyy + zeta2);
        let r = iz + ix * du + iy * dv;
        let pd = wc * delta / (2.0 * sqrt(bb0 * r * r + eps2));
        let rx = ixz + ixx * du + ixy * dv;
        let ry = iyz + ixy * du + iyy * dv;
        let pg = wc * gamma / (2.0 * sqrt(bx * rx * rx + by * ry * ry + eps2));
        a11 = a11 + (pd * bb0 * ix * ix + pg * (bx * ixx * ixx + by * ixy * ixy));
        a12 = a12 + (pd * bb0 * ix * iy + pg * (bx * ixx * ixy + by * ixy * iyy));
        a22 = a22 + (pd * bb0 * iy * iy + pg * (bx * ixy * ixy + by * iyy * iyy));
        b1 = b1 - (pd * bb0 * ix * iz + pg * (bx * ixx * ixz + by * ixy * iyz));
        b2 = b2 - (pd * bb0 * iy * iz + pg * (bx * ixy * ixz + by * iyy * iyz));
    }
    // Smoothness on the full field u + du (forward differences, 0 at the far edges).
    let fx0 = fu + du;
    let fy0 = fv + dv;
    var gx2 = 0.0;
    var gy2 = 0.0;
    if (g.x + 1u < w) {
        let j = i + 1u;
        let ex = r3[2u * j] + r4[2u * j] - fx0;
        let ey = r3[2u * j + 1u] + r4[2u * j + 1u] - fy0;
        gx2 = ex * ex + ey * ey;
    }
    if (g.y + 1u < h) {
        let j = i + w;
        let ex = r3[2u * j] + r4[2u * j] - fx0;
        let ey = r3[2u * j + 1u] + r4[2u * j + 1u] - fy0;
        gy2 = ex * ex + ey * ey;
    }
    var om = 1.0;
    if (P.u[0].z == 1u) {
        om = max(r5[i], 0.0);
    }
    let ps = alpha / (2.0 * sqrt(gx2 + gy2 + eps2)) * om;
    w0[6u * i] = a11;
    w0[6u * i + 1u] = a12;
    w0[6u * i + 2u] = a22;
    w0[6u * i + 3u] = b1;
    w0[6u * i + 4u] = b2;
    w0[6u * i + 5u] = ps;
}

// One red or black SOR half-sweep: the pixels of `colour` ((x + y) % 2) update their increment
// from the other colour's. u[0] = (w, h), f[0].x = omega; r0 sys, r1 the field → w0 increment.
fn ofl_sor(g: vec3<u32>, colour: u32) {
    let w = P.u[0].x;
    let h = P.u[0].y;
    if (g.x >= w || g.y >= h || (g.x + g.y) % 2u != colour) {
        return;
    }
    let omega = P.f[0].x;
    let i = g.y * w + g.x;
    let a11 = r0[6u * i];
    let a12 = r0[6u * i + 1u];
    let a22 = r0[6u * i + 2u];
    let b1 = r0[6u * i + 3u];
    let b2 = r0[6u * i + 4u];
    let ps = r0[6u * i + 5u];
    let fu = r1[2u * i];
    let fv = r1[2u * i + 1u];
    var sw = 0.0;
    var nu = 0.0;
    var nv = 0.0;
    if (g.x > 0u) {
        let j = i - 1u;
        let wt = r0[6u * j + 5u];
        sw = sw + wt;
        nu = nu + wt * (r1[2u * j] + w0[2u * j] - fu);
        nv = nv + wt * (r1[2u * j + 1u] + w0[2u * j + 1u] - fv);
    }
    if (g.x + 1u < w) {
        let j = i + 1u;
        sw = sw + ps;
        nu = nu + ps * (r1[2u * j] + w0[2u * j] - fu);
        nv = nv + ps * (r1[2u * j + 1u] + w0[2u * j + 1u] - fv);
    }
    if (g.y > 0u) {
        let j = i - w;
        let wt = r0[6u * j + 5u];
        sw = sw + wt;
        nu = nu + wt * (r1[2u * j] + w0[2u * j] - fu);
        nv = nv + wt * (r1[2u * j + 1u] + w0[2u * j + 1u] - fv);
    }
    if (g.y + 1u < h) {
        let j = i + w;
        sw = sw + ps;
        nu = nu + ps * (r1[2u * j] + w0[2u * j] - fu);
        nv = nv + ps * (r1[2u * j + 1u] + w0[2u * j + 1u] - fv);
    }
    let old_u = w0[2u * i];
    let old_v = w0[2u * i + 1u];
    var du = old_u;
    var dv = old_v;
    let den_u = a11 + sw;
    if (den_u > 1e-12) {
        let target_u = (b1 - a12 * dv + nu) / den_u;
        du = (1.0 - omega) * du + omega * target_u;
    }
    let den_v = a22 + sw;
    if (den_v > 1e-12) {
        let target_v = (b2 - a12 * du + nv) / den_v;
        dv = (1.0 - omega) * dv + omega * target_v;
    }
    if (ofl_finite(du) && ofl_finite(dv)) {
        w0[2u * i] = du;
        w0[2u * i + 1u] = dv;
    }
}

@compute @workgroup_size(16, 16, 1)
fn ofl_sor_red(@builtin(global_invocation_id) g: vec3<u32>) {
    ofl_sor(g, 0u);
}

@compute @workgroup_size(16, 16, 1)
fn ofl_sor_black(@builtin(global_invocation_id) g: vec3<u32>) {
    ofl_sor(g, 1u);
}

// The field plus its increment: r0 increment → w0 field (in place).
@compute @workgroup_size(16, 16, 1)
fn ofl_refine_apply(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = P.u[0].x;
    let h = P.u[0].y;
    if (g.x >= w || g.y >= h) {
        return;
    }
    let i = g.y * w + g.x;
    w0[2u * i] = w0[2u * i] + r0[2u * i];
    w0[2u * i + 1u] = w0[2u * i + 1u] + r0[2u * i + 1u];
}

// ---------------------------------------------------------------- guides

// DIS starts from the guides (`flow::guides::LevelGuides::start`): where r0 (the level's
// [on, dx, dy] per pixel) is on, the field (w0) and the background hypothesis (w1) take its
// displacement. u[0] = (w, h).
@compute @workgroup_size(16, 16, 1)
fn ofl_guide_start(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = P.u[0].x;
    let h = P.u[0].y;
    if (g.x >= w || g.y >= h) {
        return;
    }
    let i = g.y * w + g.x;
    if (r0[3u * i] > 0.0) {
        let dx = r0[3u * i + 1u];
        let dy = r0[3u * i + 2u];
        w0[2u * i] = dx;
        w0[2u * i + 1u] = dy;
        w1[2u * i] = dx;
        w1[2u * i + 1u] = dy;
    }
}

// The guide term added to the refinement's per-pixel system after `ofl_refine_coef`
// (`flow::refine::refine_guided`): r0 the level's [Σ λw, Σ λw·dx, Σ λw·dy] per pixel, r1 the
// field → w0 sys (read and written in place). u[0] = (w, h).
@compute @workgroup_size(16, 16, 1)
fn ofl_guide_coef(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = P.u[0].x;
    let h = P.u[0].y;
    if (g.x >= w || g.y >= h) {
        return;
    }
    let i = g.y * w + g.x;
    let wg = r0[3u * i];
    if (wg > 0.0) {
        let fu = r1[2u * i];
        let fv = r1[2u * i + 1u];
        w0[6u * i] = w0[6u * i] + wg;
        w0[6u * i + 2u] = w0[6u * i + 2u] + wg;
        w0[6u * i + 3u] = w0[6u * i + 3u] + (r0[3u * i + 1u] - wg * fu);
        w0[6u * i + 4u] = w0[6u * i + 4u] + (r0[3u * i + 2u] - wg * fv);
    }
}

// ---------------------------------------------------------------- consistency

// Confidence and occlusion of one direction (`consistency::one_way`): u[0] = (w, h), f[0] =
// (luma weight, weight sum, σ, σ_p); r0 this direction's field, r1 the other direction's, r2 the
// pack it starts from, r3 the pack it points into → w0 confidence, w1 occlusion (0 / 1).
// The occlusion term (`consistency::OccOpts`): u[0].z flags (1 the motion-boundary
// rule, 2 the photometric gate), f[1] = (boundary scale, ρ threshold, GRAD_K, GRAD_C), f[2].x the
// round-trip scale (1: the plain rule). Scalar writes only (FXC).
@compute @workgroup_size(16, 16, 1)
fn ofl_consist(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = P.u[0].x;
    let h = P.u[0].y;
    if (g.x >= w || g.y >= h) {
        return;
    }
    let wsum = P.f[0].y;
    let sigma = P.f[0].z;
    let sigma_p = P.f[0].w;
    // u[0].w channels (0: one), f[3] their weights: ρ = Σ w_c·|to_c − from_c| / Σ w.
    let ch = max(P.u[0].w, 1u);
    let wv = P.f[3];
    let i = g.y * w + g.x;
    let vx = r0[2u * i];
    let vy = r0[2u * i + 1u];
    let qx = f32(g.x) + 0.5 + vx;
    let qy = f32(g.y) + 0.5 + vy;
    let k = ofl_bil(qx - 0.5, qy - 0.5, w, h);
    let bv = ofl_vec1(k);
    let ex = vx + bv.x;
    let ey = vy + bv.y;
    let e2 = ex * ex + ey * ey;
    var rho = 0.0;
    for (var c = 0u; c < ch; c = c + 1u) {
        rho = rho + max(ofl_wt(wv, c), 0.0) * abs(ofl_cpack3(ch, c, 0u, k) - r2[ofl_at(i, ch, c, 0u)]);
    }
    if (wsum > 0.0) {
        rho = rho / wsum;
    } else {
        rho = 0.0;
    }
    var conf = exp(-e2 / (sigma * sigma)) * exp(-rho / sigma_p);
    if (!ofl_finite(conf)) {
        conf = 0.0;
    }
    let outside = !(qx >= 0.0 && qx < f32(w)) || !(qy >= 0.0 && qy < f32(h));
    let limit = 0.01 * (vx * vx + vy * vy + bv.x * bv.x + bv.y * bv.y) + 0.5;
    var round_trip = e2 > P.f[2].x * limit;
    let flags = P.u[0].z;
    if ((flags & 1u) != 0u && !round_trip && e2 > P.f[1].x * limit) {
        // |∇u|² + |∇v|²: central differences of the 4-neighbours, edges clamped.
        let l = g.y * w + select(g.x - 1u, 0u, g.x == 0u);
        let r = g.y * w + min(g.x + 1u, w - 1u);
        let up = select(g.y - 1u, 0u, g.y == 0u) * w + g.x;
        let dn = min(g.y + 1u, h - 1u) * w + g.x;
        let ux = 0.5 * (r0[2u * r] - r0[2u * l]);
        let wx = 0.5 * (r0[2u * r + 1u] - r0[2u * l + 1u]);
        let uy = 0.5 * (r0[2u * dn] - r0[2u * up]);
        let wy = 0.5 * (r0[2u * dn + 1u] - r0[2u * up + 1u]);
        let grad2 = ux * ux + uy * uy + (wx * wx + wy * wy);
        round_trip = grad2 > P.f[1].z * (vx * vx + vy * vy) + P.f[1].w;
    }
    if ((flags & 2u) != 0u && round_trip) {
        round_trip = rho > P.f[1].y;
    }
    let occ = outside || round_trip;
    w0[i] = conf;
    w1[i] = select(0.0, 1.0, occ);
}

// ---------------------------------------------------------------- fusion

// One candidate's per-pixel cost in one direction (`flow::fuse`'s `costs`): u[0] = (w, h, the
// candidate's plane index k), f[0] = (luma weight, weight sum, λ_fb, fb_free), f[1] = (fb_cap,
// OUT_COST); r0 the candidate's field this way, r1 its other way, r2 the pack it starts from, r3
// the pack it points into → w0[k·n + i].
@compute @workgroup_size(16, 16, 1)
fn ofl_fuse_cost(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = P.u[0].x;
    let h = P.u[0].y;
    if (g.x >= w || g.y >= h) {
        return;
    }
    let wl = P.f[0].x;
    let wsum = P.f[0].y;
    let i = g.y * w + g.x;
    let vx = r0[2u * i];
    let vy = r0[2u * i + 1u];
    let qx = f32(g.x) + 0.5 + vx;
    let qy = f32(g.y) + 0.5 + vy;
    let k = ofl_bil(qx - 0.5, qy - 0.5, w, h);
    let outside = !(qx >= 0.0 && qx < f32(w)) || !(qy >= 0.0 && qy < f32(h));
    var rho = P.f[1].y;
    if (!outside && wsum > 0.0) {
        rho = max(wl, 0.0) * abs(ofl_pack3(0u, k) - r2[3u * i]) / wsum;
    }
    let bv = ofl_vec1(k);
    let ex = vx + bv.x;
    let ey = vy + bv.y;
    let e = sqrt(ex * ex + ey * ey);
    var c = rho + P.f[0].z * max(min(e, P.f[1].x) - P.f[0].w, 0.0);
    // u[0].w = 1: the line misalignment over the 3 × 3 window (`fuse::line_misalignment`):
    // r4 the from-frame's soft line map, r5 the to-frame's (bilinear), weight f[1].z.
    if (P.u[0].w == 1u && !outside) {
        var s = 0.0;
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            let yy = ofl_clampi(i32(g.y) + dy, h);
            for (var dx = -1; dx <= 1; dx = dx + 1) {
                let xx = ofl_clampi(i32(g.x) + dx, w);
                let here = r4[yy * w + xx];
                let kk = ofl_bil(f32(xx) + vx, f32(yy) + vy, w, h);
                let there = ofl_mix(r5[kk.i00], r5[kk.i10], r5[kk.i01], r5[kk.i11], kk.tx, kk.ty);
                s = s + abs(here - there);
            }
        }
        c = c + P.f[1].z * (s / 9.0);
    }
    if (!ofl_finite(c)) {
        c = 3.0e38;
    }
    w0[P.u[0].z * w * h + i] = c;
}

// The box mean of radius u[0].z along one axis (u[0].w = 1: horizontal, 0: vertical) of every
// plane (the dispatch's z) of r0 → w0, edges repeated, summed in the CPU's order (`box_mean`).
@compute @workgroup_size(16, 16, 1)
fn ofl_box(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = P.u[0].x;
    let h = P.u[0].y;
    if (g.x >= w || g.y >= h) {
        return;
    }
    let r = i32(P.u[0].z);
    let base = g.z * w * h;
    var s = 0.0;
    for (var d = -r; d <= r; d = d + 1) {
        var j = 0u;
        if (P.u[0].w == 1u) {
            j = g.y * w + ofl_clampi(i32(g.x) + d, w);
        } else {
            j = ofl_clampi(i32(g.y) + d, h) * w + g.x;
        }
        s = s + r0[base + j];
    }
    w0[base + g.y * w + g.x] = s / f32(2 * r + 1);
}

// The cheapest of `count` candidates in one box level: (best, its cost, the second cost).
fn ofl_fuse_best0(i: u32, n: u32, count: u32) -> vec3<f32> {
    var b = vec3<f32>(0.0, 3.4e38, 3.4e38);
    for (var k = 0u; k < count; k = k + 1u) {
        let c = r0[k * n + i];
        if (c < b.y) {
            b = vec3<f32>(f32(k), c, b.y);
        } else if (c < b.z) {
            b.z = c;
        }
    }
    return b;
}
fn ofl_fuse_best1(i: u32, n: u32, count: u32) -> vec3<f32> {
    var b = vec3<f32>(0.0, 3.4e38, 3.4e38);
    for (var k = 0u; k < count; k = k + 1u) {
        let c = r1[k * n + i];
        if (c < b.y) {
            b = vec3<f32>(f32(k), c, b.y);
        } else if (c < b.z) {
            b.z = c;
        }
    }
    return b;
}
fn ofl_fuse_best2(i: u32, n: u32, count: u32) -> vec3<f32> {
    var b = vec3<f32>(0.0, 3.4e38, 3.4e38);
    for (var k = 0u; k < count; k = k + 1u) {
        let c = r2[k * n + i];
        if (c < b.y) {
            b = vec3<f32>(f32(k), c, b.y);
        } else if (c < b.z) {
            b.z = c;
        }
    }
    return b;
}

// The label (`flow::fuse`'s `pick`): u[0] = (w, h, candidates), f[0].x = tie; r0, r1, r2 the
// box-mean costs at the three windows (k·n + i) → w0 the label.
@compute @workgroup_size(16, 16, 1)
fn ofl_fuse_label(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = P.u[0].x;
    let h = P.u[0].y;
    if (g.x >= w || g.y >= h) {
        return;
    }
    let n = w * h;
    let count = P.u[0].z;
    let tie = P.f[0].x;
    let i = g.y * w + g.x;
    var b = ofl_fuse_best0(i, n, count);
    if (!(b.z - b.y > tie)) {
        b = ofl_fuse_best1(i, n, count);
        if (!(b.z - b.y > tie)) {
            b = ofl_fuse_best2(i, n, count);
            if (!(b.z - b.y > tie)) {
                // Undecided everywhere: the first candidate within `tie` of the best.
                var first = b.x;
                for (var k = count; k > 0u; k = k - 1u) {
                    if (r2[(k - 1u) * n + i] <= b.y + tie) {
                        first = f32(k - 1u);
                    }
                }
                b.x = first;
            }
        }
    }
    w0[i] = b.x;
}

// The binomial tap [1 4 6 4 1] at offset d (−2…2).
fn ofl_tap(d: i32) -> f32 {
    let a = abs(d);
    return select(select(1.0, 4.0, a == 1), 6.0, a == 0);
}

// The 5 × 5 binomial mode of the labels in r0 (ties to the lower label) and the winner's vector:
// u[0] = (w, h); r1…r4 the candidates' fields this way (unused ones bound to any) → w0 the fused
// field, w1 the label.
@compute @workgroup_size(16, 16, 1)
fn ofl_fuse_mode(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = P.u[0].x;
    let h = P.u[0].y;
    if (g.x >= w || g.y >= h) {
        return;
    }
    var votes = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    for (var dy = -2; dy <= 2; dy = dy + 1) {
        let yy = ofl_clampi(i32(g.y) + dy, h);
        let ty = ofl_tap(dy);
        for (var dx = -2; dx <= 2; dx = dx + 1) {
            let xx = ofl_clampi(i32(g.x) + dx, w);
            let tx = ofl_tap(dx);
            let l = r0[yy * w + xx];
            let one = vec4<f32>(select(0.0, 1.0, l == 0.0), select(0.0, 1.0, l == 1.0), select(0.0, 1.0, l == 2.0), select(0.0, 1.0, l == 3.0));
            votes = votes + one * (tx * ty);
        }
    }
    var best = 0u;
    var bv = votes.x;
    if (votes.y > bv) {
        best = 1u;
        bv = votes.y;
    }
    if (votes.z > bv) {
        best = 2u;
        bv = votes.z;
    }
    if (votes.w > bv) {
        best = 3u;
    }
    let i = g.y * w + g.x;
    var v = vec2<f32>(r1[2u * i], r1[2u * i + 1u]);
    if (best == 1u) {
        v = vec2<f32>(r2[2u * i], r2[2u * i + 1u]);
    } else if (best == 2u) {
        v = vec2<f32>(r3[2u * i], r3[2u * i + 1u]);
    } else if (best == 3u) {
        v = vec2<f32>(r4[2u * i], r4[2u * i + 1u]);
    }
    w0[2u * i] = v.x;
    w0[2u * i + 1u] = v.y;
    w1[i] = f32(best);
}

// ---------------------------------------------------------------- warp detector and Auto Rigidity

// Fold-over and extreme shear (`flow::warp_detect::fold_shear` of the Jacobian of x ↦ x + v,
// central differences of the 4-neighbours, edges clamped): u[0] = (w, h); f[0].x = the shear
// ratio; r0 the field, r1 1 where the pixel is a segment's interior → w0 1 where it folds, w1 1
// where it shears.
@compute @workgroup_size(16, 16, 1)
fn ofl_jac(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = P.u[0].x;
    let h = P.u[0].y;
    if (g.x >= w || g.y >= h) {
        return;
    }
    let i = g.y * w + g.x;
    var fold = 0.0;
    var shear = 0.0;
    if (r1[i] > 0.5) {
        let l = g.y * w + select(g.x - 1u, 0u, g.x == 0u);
        let r = g.y * w + min(g.x + 1u, w - 1u);
        let up = select(g.y - 1u, 0u, g.y == 0u) * w + g.x;
        let dn = min(g.y + 1u, h - 1u) * w + g.x;
        let a = 1.0 + 0.5 * (r0[2u * r] - r0[2u * l]);
        let b = 0.5 * (r0[2u * dn] - r0[2u * up]);
        let c = 0.5 * (r0[2u * r + 1u] - r0[2u * l + 1u]);
        let d = 1.0 + 0.5 * (r0[2u * dn + 1u] - r0[2u * up + 1u]);
        let det = a * d - b * c;
        if (ofl_finite(det)) {
            if (det <= 0.0) {
                fold = 1.0;
            } else {
                let ratio = P.f[0].x;
                let f2 = a * a + b * b + c * c + d * d;
                if (f2 > det * (ratio + 1.0 / ratio)) {
                    shear = 1.0;
                }
            }
        }
    }
    w0[i] = fold;
    w1[i] = shear;
}

// Auto Rigidity's feathered replacement (`flow::rigidity::replace`): u[0] = (w, h, models); r0 the
// field, r1 the blend weights, r2 the model slots (−1: none), r3 the models (9 floats each,
// row-major homographies) → w0 the field, each pixel blended toward `M p − p` by its weight.
@compute @workgroup_size(16, 16, 1)
fn ofl_rigid(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = P.u[0].x;
    let h = P.u[0].y;
    if (g.x >= w || g.y >= h) {
        return;
    }
    let i = g.y * w + g.x;
    var vx = r0[2u * i];
    var vy = r0[2u * i + 1u];
    let a = r1[i];
    let s = r2[i];
    if (a > 0.0 && s >= 0.0 && s < f32(P.u[0].z)) {
        let o = 9u * u32(s);
        let px = f32(g.x) + 0.5;
        let py = f32(g.y) + 0.5;
        var dd = r3[o + 6u] * px + r3[o + 7u] * py + r3[o + 8u];
        if (abs(dd) < 1e-12) {
            dd = 1e-12;
        }
        let tx = (r3[o] * px + r3[o + 1u] * py + r3[o + 2u]) / dd - px;
        let ty = (r3[o + 3u] * px + r3[o + 4u] * py + r3[o + 5u]) / dd - py;
        if (ofl_finite(tx) && ofl_finite(ty)) {
            vx = vx + a * (tx - vx);
            vy = vy + a * (ty - vy);
        }
    }
    w0[2u * i] = vx;
    w0[2u * i + 1u] = vy;
}

// ---------------------------------------------------------------- vector motion blur

fn ofl_vb_len(x: f32, y: f32) -> f32 {
    return sqrt(x * x + y * y);
}

// `vblur::tile_max`: r1 the motion (u, v per pixel) → w0 each 16 × 16 tile's longest vector (the
// first of equals in row order). u[0] = (w, h, tiles across, tiles down).
@compute @workgroup_size(8, 8, 1)
fn ofl_vb_tile(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = P.u[0].x;
    let h = P.u[0].y;
    let tw = P.u[0].z;
    let th = P.u[0].w;
    if (g.x >= tw || g.y >= th) {
        return;
    }
    var bx = 0.0;
    var by = 0.0;
    var bl = 0.0;
    for (var yy = 0u; yy < 16u; yy = yy + 1u) {
        let y = g.y * 16u + yy;
        if (y >= h) {
            break;
        }
        for (var xx = 0u; xx < 16u; xx = xx + 1u) {
            let x = g.x * 16u + xx;
            if (x >= w) {
                break;
            }
            let i = y * w + x;
            let vx = r1[2u * i];
            let vy = r1[2u * i + 1u];
            let l = ofl_vb_len(vx, vy);
            if (ofl_finite(l) && l > bl) {
                bx = vx;
                by = vy;
                bl = l;
            }
        }
    }
    let t = g.y * tw + g.x;
    w0[2u * t] = bx;
    w0[2u * t + 1u] = by;
}

// `vblur::neighbour_max`: r0 the tiles' longest vectors → w0 the longest within u[0].z tiles
// (rows then columns, the first of equals; at most 4). u[0] = (tiles across, tiles down, r, 0).
@compute @workgroup_size(8, 8, 1)
fn ofl_vb_near(@builtin(global_invocation_id) g: vec3<u32>) {
    let tw = i32(P.u[0].x);
    let th = i32(P.u[0].y);
    let r = i32(P.u[0].z);
    let tx = i32(g.x);
    let ty = i32(g.y);
    if (tx >= tw || ty >= th) {
        return;
    }
    var bx = 0.0;
    var by = 0.0;
    var bl = 0.0;
    for (var dy = -4; dy <= 4; dy = dy + 1) {
        for (var dx = -4; dx <= 4; dx = dx + 1) {
            let x = tx + dx;
            let y = ty + dy;
            if (abs(dx) > r || abs(dy) > r || x < 0 || y < 0 || x >= tw || y >= th) {
                continue;
            }
            let j = u32(y * tw + x);
            let vx = r0[2u * j];
            let vy = r0[2u * j + 1u];
            let l = ofl_vb_len(vx, vy);
            if (l > bl) {
                bx = vx;
                by = vy;
                bl = l;
            }
        }
    }
    let t = u32(ty * tw + tx);
    w0[2u * t] = bx;
    w0[2u * t + 1u] = by;
}

fn ofl_vb_cone(d: f32, r: f32) -> f32 {
    if (r > 0.0) {
        return clamp(1.0 - d / r, 0.0, 1.0);
    }
    return 0.0;
}

fn ofl_vb_cyl(d: f32, r: f32) -> f32 {
    if (r <= 0.0) {
        if (d <= 0.0) {
            return 1.0;
        }
        return 0.0;
    }
    let t = clamp((d - 0.95 * r) / (0.1 * r), 0.0, 1.0);
    return 1.0 - t * t * (3.0 - 2.0 * t);
}

// `vblur::weight`: sample `y` seen from pixel `x`, speed as depth.
fn ofl_vb_weight(d: f32, lx: f32, rx: f32, ly: f32, ry: f32) -> f32 {
    let same = P.f[1].y * max(lx, ly) + 0.5;
    var front = 0.0;
    if (ly - lx > same) {
        front = 1.0;
    }
    var behind = 0.0;
    if (lx - ly > same) {
        behind = 1.0;
    }
    return front * ofl_vb_cone(d, ry) + behind * ofl_vb_cone(d, rx) + 2.0 * ofl_vb_cyl(d, ry) * ofl_vb_cyl(d, rx);
}

fn ofl_vb_px(j: u32) -> vec4<f32> {
    return vec4<f32>(r0[4u * j], r0[4u * j + 1u], r0[4u * j + 2u], r0[4u * j + 3u]);
}

// `flow::vblur` (the CPU reference, same f32 arithmetic in the same order): r0 the image (RGBA),
// r1 the motion (u, v per pixel), r2 occlusion (0 / 1), r3 the neighbourhoods' longest vectors
// (`ofl_vb_near`) → w0 the blurred image. u[0] = (w, h, sample cap, tiles across); f[0] = (shutter
// span, opening, occluded weight, spacing), f[1] = (reach, same-speed share, 0, 0). A fixed
// 64-iteration loop that stops at the pixel's sample count; no local arrays, no vector component
// written by index (FXC).
@compute @workgroup_size(16, 16, 1)
fn ofl_vblur(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = P.u[0].x;
    let h = P.u[0].y;
    if (g.x >= w || g.y >= h) {
        return;
    }
    let i = g.y * w + g.x;
    let own = ofl_vb_px(i);
    let tn = (g.y / 16u) * P.u[0].w + g.x / 16u;
    let nx = r3[2u * tn];
    let ny = r3[2u * tn + 1u];
    let ln = ofl_vb_len(nx, ny);
    let s = P.f[0].x;
    var out = own;
    if (ln * s > 0.5 && ofl_finite(ln)) {
        let ph = P.f[0].y;
        let reach = P.f[1].x;
        let lx = ofl_vb_len(r1[2u * i], r1[2u * i + 1u]);
        let rx = lx * reach;
        let nf = ceil(ln * s / P.f[0].w);
        var n = 1u;
        if (ofl_finite(nf) && nf >= 1.0) {
            n = min(u32(min(nf, 64.0)), P.u[0].z);
        }
        let cx = f32(g.x) + 0.5;
        let cy = f32(g.y) + 0.5;
        let wm = f32(w - 1u);
        let hm = f32(h - 1u);
        var total = 1.0 / max(rx, 0.5);
        var acc = own * total;
        for (var k = 0u; k < 64u; k = k + 1u) {
            if (k >= n) {
                break;
            }
            let t = ph + s * (f32(k) + 0.5) / f32(n);
            let sx = cx - nx * t;
            let sy = cy - ny * t;
            let j = u32(clamp(floor(sy), 0.0, hm)) * w + u32(clamp(floor(sx), 0.0, wm));
            let ly = ofl_vb_len(r1[2u * j], r1[2u * j + 1u]);
            var a = ofl_vb_weight(ln * abs(t), lx, rx, ly, ly * reach);
            if (r2[j] > 0.5) {
                a = a * P.f[0].z;
            }
            if (a > 0.0) {
                let fx = clamp(sx - 0.5, 0.0, wm);
                let fy = clamp(sy - 0.5, 0.0, hm);
                let x0f = floor(fx);
                let y0f = floor(fy);
                let tx = fx - x0f;
                let ty = fy - y0f;
                let x0 = u32(x0f);
                let y0 = u32(y0f);
                let x1 = min(x0 + 1u, w - 1u);
                let y1 = min(y0 + 1u, h - 1u);
                var c = vec4<f32>(0.0, 0.0, 0.0, 0.0);
                c = c + ofl_vb_px(y0 * w + x0) * ((1.0 - tx) * (1.0 - ty));
                c = c + ofl_vb_px(y0 * w + x1) * (tx * (1.0 - ty));
                c = c + ofl_vb_px(y1 * w + x0) * ((1.0 - tx) * ty);
                c = c + ofl_vb_px(y1 * w + x1) * (tx * ty);
                acc = acc + c * a;
                total = total + a;
            }
        }
        out = acc / total;
    }
    w0[4u * i] = out.x;
    w0[4u * i + 1u] = out.y;
    w0[4u * i + 2u] = out.z;
    w0[4u * i + 3u] = out.w;
}
