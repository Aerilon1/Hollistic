// Packed RGBA8 upload → RGBA f32 working texture (`upload8.rs`). Each channel's byte indexes
// `lut`, the CPU's own `expand_u8` values, so the texture holds the uploaded image's floats bit
// for bit (no division in the shader, whose rounding WGSL doesn't pin down).

struct Dims {
    w: u32,
    h: u32,
    _a: u32,
    _b: u32,
}

@group(0) @binding(0) var<uniform> dims: Dims;
@group(0) @binding(1) var<storage, read> px: array<u32>;
@group(0) @binding(2) var<storage, read> lut: array<f32, 256>;
@group(0) @binding(3) var out: texture_storage_2d<rgba32float, write>;

@compute @workgroup_size(16, 16)
fn upload8(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= dims.w || id.y >= dims.h) {
        return;
    }
    let p = px[id.y * dims.w + id.x];
    let v = vec4<f32>(lut[p & 255u], lut[(p >> 8u) & 255u], lut[(p >> 16u) & 255u], lut[p >> 24u]);
    textureStore(out, vec2<i32>(i32(id.x), i32(id.y)), v);
}
