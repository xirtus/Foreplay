// SPDX-License-Identifier: MPL-2.0
// A creature made of round cones that melt into each other, found by walking along each ray.
// Writes the same surface targets as Tessera, and the sun's depth map.

struct Body {
    inv_view_proj: mat4x4f,
    view_proj: mat4x4f,
    ball: vec4f,                // all of it, w radius
    count: vec4f,               // bones, target width and height
};
struct Bone { a: vec4f, b: vec4f };     // w radius; b.w + 10 * hide
@group(0) @binding(0) var<uniform> u: Body;
@group(0) @binding(1) var<storage, read> bones: array<Bone>;

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

var<private> near_: array<u32, 64>;
var<private> n_near: u32;

fn radius_b(b: Bone) -> f32 { return b.b.w - 10.0 * floor(b.b.w * 0.1); }

fn cone(p: vec3f, b: Bone) -> f32 {
    let ba = b.b.xyz - b.a.xyz;
    let h = clamp(dot(p - b.a.xyz, ba) / max(dot(ba, ba), 1e-5), 0.0, 1.0);
    return length(p - b.a.xyz - ba * h) - mix(b.a.w, radius_b(b), h);
}

fn field(p: vec3f) -> f32 {
    var hide = 1e3;
    var hard = 1e3;
    for (var i = 0u; i < n_near; i++) {
        let b = bones[near_[i]];
        let d = cone(p, b);
        if (b.b.w >= 10.0) { hard = min(hard, d); }
        else {
            // muscles run into each other, thin ones with a sharper crease
            let soft = clamp(0.42 * max(b.a.w, radius_b(b)), 0.13, 0.5);
            let h = max(soft - abs(hide - d), 0.0) / soft;
            hide = min(hide, d) - h * h * soft * 0.25;
        }
    }
    return min(hide, hard);
}

fn rnd(p: vec2f) -> vec2f {
    let q = vec2f(dot(p, vec2f(127.1, 311.7)), dot(p, vec2f(269.5, 183.3)));
    return fract(sin(q) * 43758.547);
}

/// Plates on hide, rings on horn, in the axes of the nearest bone. x height, y crack 0 to 1.
fn plates(p: vec3f) -> vec2f {
    var best = 1e3; var k = 0u;
    for (var i = 0u; i < n_near; i++) {
        let d = cone(p, bones[near_[i]]);
        if (d < best) { best = d; k = near_[i]; }
    }
    let b = bones[k];
    let ax = normalize(b.b.xyz - b.a.xyz);
    let side = normalize(cross(ax, select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(ax.y) > 0.8)));
    let q = p - b.a.xyz;
    let along = dot(q, ax);
    let r = max(b.a.w, 0.2);
    let turn = atan2(dot(q, cross(ax, side)), dot(q, side));
    if (b.b.w >= 20.0) { return vec2f(0.0, 0.0); }
    if (b.b.w >= 10.0) { return vec2f(0.02 * sin(along * 26.0 + sin(turn) * 0.8), 0.5 - 0.5 * sin(along * 26.0)); }
    let around = max(round(r * 15.0), 5.0);
    let g = vec2f(turn / 6.28318 * around, along * 2.3 + 0.35 * sin(turn * 2.0));
    var f1 = 9.0; var f2 = 9.0;
    for (var j = -1; j <= 1; j++) { for (var i = -1; i <= 1; i++) {
        let c = floor(g) + vec2f(f32(i), f32(j));
        let w = vec2f(c.x - around * floor(c.x / around), c.y);
        let d = length(c + 0.2 + 0.6 * rnd(w + f32(k)) - g);
        if (d < f1) { f2 = f1; f1 = d; } else if (d < f2) { f2 = d; }
    } }
    let edge = smoothstep(0.01, 0.13, f2 - f1);
    let grain = 0.5 + 0.5 * sin(g.x * 31.0 + 3.0 * sin(g.y * 9.0)) * sin(g.y * 37.0);
    return vec2f(0.034 * edge * (1.0 - 0.5 * f1) + 0.004 * grain, 1.0 - edge);
}

struct Hit { t: f32, p: vec3f };

fn walk(frag: vec2f) -> Hit {
    let ndc = frag / u.count.yz * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0);
    let h0 = u.inv_view_proj * vec4f(ndc, 0.0, 1.0);
    let h1 = u.inv_view_proj * vec4f(ndc, 1.0, 1.0);
    let from_ = h0.xyz / h0.w;
    let ray = normalize(h1.xyz / h1.w - from_);
    let m = from_ - u.ball.xyz;
    let b = dot(m, ray);
    let q = b * b - dot(m, m) + u.ball.w * u.ball.w;
    var o: Hit;
    o.t = -1.0;
    if (q < 0.0 || -b + sqrt(q) < 0.0) { return o; }
    let end = -b + sqrt(q);
    // only bones this ray comes near
    n_near = 0u;
    for (var i = 0u; i < u32(u.count.x) && n_near < 64u; i++) {
        let c = bones[i];
        let mid = (c.a.xyz + c.b.xyz) * 0.5;
        let r = length(c.b.xyz - c.a.xyz) * 0.5 + max(c.a.w, radius_b(c)) + 0.3;
        let v = mid - from_;
        if (dot(v, v) - dot(v, ray) * dot(v, ray) < r * r) { near_[n_near] = i; n_near++; }
    }
    if (n_near == 0u) { return o; }
    var t = max(-b - sqrt(q), 0.0);
    for (var i = 0; i < 90; i++) {
        let p = from_ + ray * t;
        let d = field(p);
        if (d < 0.004) { o.t = t; o.p = p; return o; }
        t += d * 0.92;
        if (t > end) { return o; }
    }
    return o;
}

struct Out { @location(0) id: vec2u, @location(1) normal: vec4f, @builtin(frag_depth) depth: f32 };

@fragment fn fs(@builtin(position) pos: vec4f) -> Out {
    var o: Out;
    let h = walk(pos.xy);
    if (h.t < 0.0) { discard; }
    var best = 1e3; var hide = 0.0;
    for (var i = 0u; i < n_near; i++) {
        let d = cone(h.p, bones[near_[i]]);
        if (d < best) { best = d; hide = floor(bones[near_[i]].b.w * 0.1); }
    }
    let e = vec2f(1.0, -1.0) * 0.012;
    let f = vec4f(
        field(h.p + e.xyy) - plates(h.p + e.xyy).x, field(h.p + e.yyx) - plates(h.p + e.yyx).x,
        field(h.p + e.yxy) - plates(h.p + e.yxy).x, field(h.p + e.xxx) - plates(h.p + e.xxx).x);
    let n = normalize(e.xyy * f.x + e.yyx * f.y + e.yxy * f.z + e.xxx * f.w);
    let c = u.view_proj * vec4f(h.p, 1.0);
    o.id = vec2u(1u, 103u + u32(hide));
    o.normal = vec4f(n, plates(h.p).y);
    o.depth = c.z / c.w;
    return o;
}

@fragment fn fs_depth(@builtin(position) pos: vec4f) -> @builtin(frag_depth) f32 {
    let h = walk(pos.xy);
    if (h.t < 0.0) { discard; }
    let c = u.view_proj * vec4f(h.p, 1.0);
    return c.z / c.w;
}
