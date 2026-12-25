// ---------------------------------------------------------------- Pin Field 3D (fx_sig/pinfield.rs)
//
// The grid readback: one output pixel per cell, the **sum** of the source's pixels
// in that cell, row by row and left to right (`effectcraft_effects::pinfield::grid_sums`, the
// same order). The CPU divides after the readback, so no division runs here.
// Uniforms of pf_grid: u[0] = (source width, source height, columns, rows).
// Direct3D 12 / FXC: no dynamically indexed vector writes.

// pinfield::cell_bounds: the span [lo, hi) of cell `i` of `n` along a side of `len` (> 0) pixels.
fn pf_bounds(i: u32, n: u32, len: u32) -> vec2<u32> {
    let lo = min((i * len) / n, len - 1u);
    let hi = min(max(((i + 1u) * len) / n, lo + 1u), len);
    return vec2<u32>(lo, hi);
}

@compute @workgroup_size(16, 16)
fn pf_grid(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = sig_pixel(gid);
    if (p.x < 0) {
        return;
    }
    let w = P.u[0].x;
    let h = P.u[0].y;
    if (w == 0u || h == 0u) {
        textureStore(out, p, vec4<f32>(0.0));
        return;
    }
    let bx = pf_bounds(u32(p.x), max(P.u[0].z, 1u), w);
    let by = pf_bounds(u32(p.y), max(P.u[0].w, 1u), h);
    var s = vec4<f32>(0.0);
    for (var y = by.x; y < by.y; y = y + 1u) {
        for (var x = bx.x; x < bx.y; x = x + 1u) {
            s = s + textureLoad(src, vec2<i32>(i32(x), i32(y)), 0);
        }
    }
    textureStore(out, p, s);
}

// ---------------------------------------------------------------- solid items (fx_sig/pinfield.rs)
//
// `effectcraft_effects::pinfield::{solid_shade, draw_solids}` step for step: the items of each
// 16 × 16 tile (fx_sim's item tables in `data`: tile offsets, item indices, records) composited
// over `aux` (the previous pass, or zeros) in the CPU's order. A record: kind (0 polygon, 1
// sphere), vertex count, colour (4), sphere radius, sphere light (3), Light, 1 / flat Lambert,
// Specular, Shininess, then the vertices (x, y) and the four integer bounds.
// Uniforms of pf_raster: u[0] = (items offset, stride, tiles across, 0).
// Direct3D 12 / FXC: no dynamically indexed vector writes (the vertices are read from `data`).

fn pf_solid(at: u32, x: f32, y: f32) -> vec4<f32> {
    let kind = u32(data[at]);
    let n = u32(data[at + 1u]);
    let c = vec4<f32>(data[at + 2u], data[at + 3u], data[at + 4u], data[at + 5u]);
    let v0 = at + 14u;
    if (kind == 1u) {
        let r = max(data[at + 6u], 0.5);
        let dx = x - data[v0];
        let dy = y - data[v0 + 1u];
        let cov = clamp(r - sqrt(dx * dx + dy * dy) + 0.5, 0.0, 1.0);
        if (cov <= 0.0) {
            return vec4<f32>(0.0);
        }
        let lx = data[at + 7u];
        let ly = data[at + 8u];
        let lz = data[at + 9u];
        let k0 = data[at + 10u];
        let k1 = data[at + 11u];
        let k2 = data[at + 12u];
        let k3 = data[at + 13u];
        let nx = dx / r;
        let ny = dy / r;
        let nz = -sqrt(max(1.0 - nx * nx - ny * ny, 0.0));
        let ndl = max(nx * lx + ny * ly + nz * lz, 0.0);
        let shade = 1.0 - k0 + k0 * ndl * k1;
        let hx = lx;
        let hy = ly;
        let hz = lz - 1.0;
        let hl = max(sqrt(hx * hx + hy * hy + hz * hz), 1e-6);
        let ndh = max((nx * hx + ny * hy + nz * hz) / hl, 0.0);
        var sp = 0.0;
        if (k2 > 0.0 && ndh > 0.0) {
            sp = k2 * pow(ndh, k3);
        }
        let a = cov * c.w;
        if (a <= 1e-6) {
            return vec4<f32>(0.0);
        }
        return vec4<f32>((c.x * shade + sp) * a, (c.y * shade + sp) * a, (c.z * shade + sp) * a, a);
    }
    var md = 3.0e38;
    for (var i = 0u; i < n; i = i + 1u) {
        var j = i + 1u;
        if (j == n) {
            j = 0u;
        }
        let ax = data[v0 + 2u * i];
        let ay = data[v0 + 2u * i + 1u];
        let ex = data[v0 + 2u * j] - ax;
        let ey = data[v0 + 2u * j + 1u] - ay;
        let l = max(sqrt(ex * ex + ey * ey), 1e-6);
        md = min(md, (ex * (y - ay) - ey * (x - ax)) / l);
    }
    let cov = clamp(md + 1.0, 0.0, 1.0);
    if (cov <= 0.0) {
        return vec4<f32>(0.0);
    }
    return c * cov;
}

@compute @workgroup_size(16, 16)
fn pf_raster(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = sig_pixel(gid);
    if (p.x < 0) {
        return;
    }
    let tile = u32(p.y / 16) * P.u[0].z + u32(p.x / 16);
    let start = u32(data[tile]);
    let end = u32(data[tile + 1u]);
    let stride = P.u[0].y;
    let x = f32(p.x) + 0.5;
    let y = f32(p.y) + 0.5;
    var d = textureLoad(aux, p, 0);
    for (var k = start; k < end; k = k + 1u) {
        let at = P.u[0].x + u32(data[k]) * stride;
        let bb = at + stride - 4u;
        if (f32(p.x) < data[bb] || f32(p.y) < data[bb + 1u] || f32(p.x) > data[bb + 2u] || f32(p.y) > data[bb + 3u]) {
            continue;
        }
        let s = pf_solid(at, x, y);
        d = s + d * (1.0 - s.w);
    }
    textureStore(out, p, d);
}
