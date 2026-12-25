// The line map on the GPU (`fx_sig/flow/structure.rs`): `effectcraft_flow::lines`
// (black-hat at radius 1 and 2 gated by the XDoG's 3 × 3 maximum, then hysteresis) as a module
// of its own, so a kernel that fails here disables the GPU line map only, never the GPU flow.
//
// Planes are one f32 per pixel in storage buffers; the line state is 0 / 1 per pixel.
//
// Direct3D 12 / FXC rules: no write to a dynamically indexed vector component, no function-local
// arrays (the Gaussian taps come in the uniform block and are read as whole vec4s), loops bounded
// by constants. No atomics, no barriers: every kernel is a per-pixel gather.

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

fn oln_clampi(v: i32, n: u32) -> u32 {
    return u32(clamp(v, 0, i32(n) - 1));
}

// Square maxima of the luma plane r0 at radius 1 (→ w0) and 2 (→ w1): the dilations of the
// black-hat's closings (edges repeated). u[0] = (w, h).
@compute @workgroup_size(16, 16, 1)
fn ofl_lmax(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = P.u[0].x;
    let h = P.u[0].y;
    if (g.x >= w || g.y >= h) {
        return;
    }
    let x = i32(g.x);
    let y = i32(g.y);
    var m1 = r0[g.y * w + g.x];
    var m2 = m1;
    for (var dy = -2; dy <= 2; dy = dy + 1) {
        let row = oln_clampi(y + dy, h) * w;
        for (var dx = -2; dx <= 2; dx = dx + 1) {
            let v = r0[row + oln_clampi(x + dx, w)];
            m2 = max(m2, v);
            if (abs(dx) <= 1 && abs(dy) <= 1) {
                m1 = max(m1, v);
            }
        }
    }
    let i = g.y * w + g.x;
    w0[i] = m1;
    w1[i] = m2;
}

// The tap `j` (0..8) of a Gaussian whose taps are in f[base], f[base + 1], f[base + 2].
fn oln_tap(base: u32, j: u32) -> f32 {
    let v = P.f[base + j / 4u];
    let k = j % 4u;
    return select(select(select(v.w, v.z, k == 2u), v.y, k == 1u), v.x, k == 0u);
}

// One Gaussian at (x, y) of the w × h plane r0: taps 0..2r in f[base…], vertical sums first (the
// CPU's order: per column, then across columns).
fn oln_gauss(x: i32, y: i32, w: u32, h: u32, base: u32, r: i32) -> f32 {
    var acc = 0.0;
    for (var j = 0; j <= 8; j = j + 1) {
        if (j <= 2 * r) {
            let xx = oln_clampi(x + j - r, w);
            var col = 0.0;
            for (var i = 0; i <= 8; i = i + 1) {
                if (i <= 2 * r) {
                    col = col + oln_tap(base, u32(i)) * r0[oln_clampi(y + i - r, h) * w + xx];
                }
            }
            acc = acc + oln_tap(base, u32(j)) * col;
        }
    }
    return acc;
}

// XDoG's difference of Gaussians G(kσ) − G(σ) of the luma plane r0 → w0. u[0] = (w, h, r1, r2):
// the radii (≤ 4); f[0..2] the inner taps, f[3..5] the outer ones.
@compute @workgroup_size(16, 16, 1)
fn ofl_xdog(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = P.u[0].x;
    let h = P.u[0].y;
    if (g.x >= w || g.y >= h) {
        return;
    }
    let x = i32(g.x);
    let y = i32(g.y);
    let inner = oln_gauss(x, y, w, h, 0u, i32(P.u[0].z));
    let outer = oln_gauss(x, y, w, h, 3u, i32(P.u[0].w));
    w0[g.y * w + g.x] = outer - inner;
}

// The black-hat (the mean of the closings at radius 1 and 2 minus the image) gated by the XDoG's
// 3 × 3 maximum: the line response min(black-hat, gain · max₃ₓ₃ DoG), ≥ 0. r0 luma, r1 / r2 the
// dilations (`ofl_lmax`), r3 the DoG → w0. u[0] = (w, h), f[0].x = the XDoG gain.
@compute @workgroup_size(16, 16, 1)
fn ofl_blackhat(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = P.u[0].x;
    let h = P.u[0].y;
    if (g.x >= w || g.y >= h) {
        return;
    }
    let x = i32(g.x);
    let y = i32(g.y);
    let i = g.y * w + g.x;
    var c1 = r1[i];
    var c2 = r2[i];
    var d = r3[i];
    for (var dy = -2; dy <= 2; dy = dy + 1) {
        let row = oln_clampi(y + dy, h) * w;
        for (var dx = -2; dx <= 2; dx = dx + 1) {
            let j = row + oln_clampi(x + dx, w);
            c2 = min(c2, r2[j]);
            if (abs(dx) <= 1 && abs(dy) <= 1) {
                c1 = min(c1, r1[j]);
                d = max(d, r3[j]);
            }
        }
    }
    let v = r0[i];
    let bh = max(0.5 * ((c1 - v) + (c2 - v)), 0.0);
    w0[i] = max(min(bh, P.f[0].x * d), 0.0);
}

// Hysteresis, one propagation pass: a pixel is a line when it was one (r1), or when its response
// (r0) is at least `low` and an 8-neighbour was one. u[0] = (w, h, init): init 1 makes the
// seeds instead (response at least `high`). f[0] = (high, low) → w0.
@compute @workgroup_size(16, 16, 1)
fn ofl_hyst(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = P.u[0].x;
    let h = P.u[0].y;
    if (g.x >= w || g.y >= h) {
        return;
    }
    let i = g.y * w + g.x;
    let r = r0[i];
    if (P.u[0].z == 1u) {
        w0[i] = select(0.0, 1.0, r >= P.f[0].x);
        return;
    }
    var on = r1[i];
    if (on < 0.5 && r >= P.f[0].y) {
        let x = i32(g.x);
        let y = i32(g.y);
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            for (var dx = -1; dx <= 1; dx = dx + 1) {
                let nx = x + dx;
                let ny = y + dy;
                if (nx >= 0 && ny >= 0 && nx < i32(w) && ny < i32(h)) {
                    on = max(on, r1[u32(ny) * w + u32(nx)]);
                }
            }
        }
    }
    w0[i] = on;
}
