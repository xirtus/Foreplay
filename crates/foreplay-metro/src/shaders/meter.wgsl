// Exposure like a camera's: the middle brightness grey, the bright part not burnt out.
struct Pace { much: f32, a: f32, b: f32, c: f32 }
@group(0) @binding(0) var pic: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> bins: array<atomic<u32>, 128>;
@group(0) @binding(2) var<storage, read_write> gain: array<f32>;
@group(0) @binding(3) var<uniform> pace: Pace;
@compute @workgroup_size(8, 8)
fn count(@builtin(global_invocation_id) g: vec3u) {
    let size = textureDimensions(pic);
    let p = vec2u((vec2f(g.xy) + 0.5) / vec2f(256.0, 144.0) * vec2f(size));
    let l = dot(textureLoad(pic, vec2i(p), 0).xyz, vec3f(0.2126, 0.7152, 0.0722));
    atomicAdd(&bins[u32(clamp((log2(max(l, 1e-6)) + 14.0) * 5.33, 0.0, 127.0))], 1u);
}
fn at(t: f32) -> f32 {
    var left = i32(t * 256.0 * 144.0);
    for (var i = 0u; i < 128u; i++) {
        left -= i32(atomicLoad(&bins[i]));
        if left <= 0 { return exp2((f32(i) + 0.5) / 5.33 - 14.0); }
    }
    return 1.0;
}
@compute @workgroup_size(1)
fn settle() {
    let want = clamp(min(0.17 / at(0.5), 0.95 / at(0.86)), 0.05, 12.0);
    gain[0] = select(gain[0] * pow(want / gain[0], pace.much), want, gain[0] <= 0.0);
    for (var i = 0u; i < 128u; i++) { atomicStore(&bins[i], 0u); }
}
