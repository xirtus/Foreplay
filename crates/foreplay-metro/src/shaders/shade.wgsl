// How shut in each point is by what stands close to it, from the depth picture.
struct Sheet { @builtin(position) clip: vec4f }
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var depth: texture_depth_multisampled_2d;
@group(0) @binding(2) var rough_: texture_2d<f32>;
@vertex
fn sheet(@builtin(vertex_index) i: u32) -> Sheet {
    return Sheet(vec4f(vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0, 0.0, 1.0));
}
const NEAR_ = 0.04;
fn away(p: vec2i) -> f32 {
    let q = clamp(p, vec2i(0), vec2i(view.size.xy) - 1);
    return NEAR_ / max(textureLoad(depth, q, 0), 1e-7);
}
fn place(p: vec2i, z: f32) -> vec3f {
    let c = (vec2f(p) + 0.5) / view.size.xy * 2.0 - 1.0;
    return vec3f(c.x * view.right.w * z, -c.y * view.up.w * z, z);
}
@fragment
fn close(s: Sheet) -> @location(0) vec4f {
    let p = vec2i(s.clip.xy);
    let z = away(p);
    if z > 300.0 { return vec4f(1.0, z, 0.0, 0.0); }
    let c = place(p, z);
    let l = place(p - vec2i(1, 0), away(p - vec2i(1, 0)));
    let r = place(p + vec2i(1, 0), away(p + vec2i(1, 0)));
    let u = place(p - vec2i(0, 1), away(p - vec2i(0, 1)));
    let d = place(p + vec2i(0, 1), away(p + vec2i(0, 1)));
    let dx = select(r - c, c - l, abs(l.z - c.z) < abs(r.z - c.z));
    let dy = select(d - c, c - u, abs(u.z - c.z) < abs(d.z - c.z));
    let n0 = cross(dy, dx);
    let n = n0 / max(length(n0), 1e-9) * select(-1.0, 1.0, dot(n0, c) < 0.0);
    let reach = 0.75;
    let wide = min(reach / (z * view.eye.w), view.size.y * 0.25);
    if wide < 1.5 { return vec4f(1.0, z, 0.0, 0.0); }
    let turn = f32((p.x & 3) * 4 + (p.y & 3)) / 16.0;
    var shut = 0.0;
    const N = 14;
    for (var i = 0; i < N; i++) {
        let t = (f32(i) + fract(turn * 7.0 + 0.5)) / f32(N);
        let a = f32(i) * 2.39996 + turn * 6.28318;
        let q = p + vec2i(vec2f(cos(a), sin(a)) * wide * t * t + 0.5);
        let e = place(q, away(q)) - c;
        let ee = dot(e, e);
        let up = dot(e, n) - 0.006 - 0.0012 * z;
        // weight evens out that points crowd in the middle
        shut += max(up, 0.0) / (ee + 0.02) * pow(max(1.0 - ee / (reach * reach), 0.0), 2.0) * 0.36;
    }
    return vec4f(clamp(1.0 - shut * 2.0 / f32(N) * 1.6, 0.06, 1.0), z, 0.0, 0.0);
}
@fragment
fn even(s: Sheet) -> @location(0) vec4f {
    let p = vec2i(s.clip.xy);
    let c = textureLoad(rough_, p, 0).xy;
    var sum = vec2f(0.0);
    for (var y = -2; y < 2; y++) {
        for (var x = -2; x < 2; x++) {
            let q = textureLoad(rough_, clamp(p + vec2i(x, y), vec2i(0), vec2i(view.size.xy) - 1), 0).xy;
            sum += vec2f(q.x, 1.0) * max(1.0 - abs(q.y - c.y) / (0.03 * c.y + 0.02), 0.001);
        }
    }
    return vec4f(sum.x / sum.y, 0.0, 0.0, 1.0);
}
