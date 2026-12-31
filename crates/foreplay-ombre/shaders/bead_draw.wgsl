// SPDX-License-Identifier: MPL-2.0
// Drops of oil as the clear, faintly golden lenses they are. Comes after colour.wgsl and the kinds
// of draw.wgsl.
struct Bead { at: vec3f, size: f32, vel: vec3f, goal: u32, axis: vec3f, long: f32, swing: f32, luck: f32, rest: f32, age: f32 }
struct Look { tint: vec4f, more: vec4f } // swallowed 1/m, index against water; how far behind the scene is, 1 = `behind` holds it; how far they have faded
@group(0) @binding(0) var<uniform> s: Shot;
@group(0) @binding(1) var<storage, read> beads: array<Bead>;
@group(0) @binding(2) var<uniform> look: Look;
@group(0) @binding(3) var<uniform> which: vec4u;
@group(0) @binding(4) var before_t: texture_2d<f32>;
@group(0) @binding(5) var behind_t: texture_2d<f32>;
@group(0) @binding(6) var depth_t: texture_depth_2d;
@group(0) @binding(7) var lin: sampler;
@group(0) @binding(8) var<uniform> bands: Bands;
struct Ball { @builtin(position) clip: vec4f, @location(0) at: vec3f, @location(1) @interpolate(flat) i: u32 }
@vertex fn bead_vs(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> Ball {
    var o: Ball; o.clip = vec4f(2.0, 2.0, 2.0, 1.0); o.i = i;
    let b = beads[i]; let d = dot(s.deep, vec4f(b.at, 1.0));
    if (b.size <= 0.0 || u32(clamp((d - s.size.z) * s.size.w, 0.0, 0.99999) * f32(s.many.x)) != which.x || d < 2.0 * b.size) { return o; }
    let c = array<vec2f, 6>(vec2f(-1., -1.), vec2f(1., -1.), vec2f(-1., 1.), vec2f(-1., 1.), vec2f(1., -1.), vec2f(1., 1.))[v];
    let way = normalize(b.at - s.eye.xyz); let x = normalize(cross(way, vec3f(0.0, 1.0, 0.0013))); let y = cross(x, way);
    let r = b.size * max(1.0 + b.long, 1.0 / sqrt(1.0 + b.long)) * 1.04;
    o.at = b.at - way * r + (x * c.x + y * c.y) * r * 1.03; let p = s.clip * vec4f(o.at, 1.0);
    o.clip = vec4f(p.xy, 0.5 * p.w, p.w); return o;
}
fn round_(v: vec3f, b: Bead, along: f32, across: f32) -> vec3f { let a = dot(v, b.axis) * b.axis; return a / along + (v - a) / across; }
fn seen(from_: vec3f, way: vec3f) -> vec3f {
    let up = smoothstep(-0.7, 0.9, way.y); var c = s.sky.rgb * mix(0.25, 1.5, up) + s.sun_colour.rgb * 1.2 * pow(max(dot(way, s.sun.xyz), 0.0), 24.0);
    if (look.more.y > 0.5) {
        let p = s.clip * vec4f(from_ + way * look.more.x, 1.0);
        let uv = vec2f(0.5 + 0.5 * p.x / p.w, 0.5 - 0.5 * p.y / p.w); let e = min(uv, 1.0 - uv);
        let inside = select(0.0, smoothstep(-0.02, 0.05, min(e.x, e.y)), p.w > 0.0);
        c = mix(c, textureSampleLevel(behind_t, lin, uv, 0.0).rgb, inside);
    }
    return c;
}
@fragment fn bead_fs(i: Ball) -> @location(0) vec4f {
    let b = beads[i.i]; let stretch = max(1.0 + b.long, 0.2); let along = b.size * stretch; let across = b.size / sqrt(stretch);
    let way = normalize(i.at - s.eye.xyz);
    let o = round_(s.eye.xyz - b.at, b, along, across); let d = round_(way, b, along, across);
    let k = dot(o, d) / dot(d, d); let near = o - d * k; let q = 1.0 - dot(near, near);
    let px = 2.0 * length(vec2f(fwidth(dot(near, near)), 0.0)) + 1e-5; let cover = clamp(q / px + 0.5, 0.0, 1.0);
    if (cover <= 0.0) { discard; }
    let half_ = sqrt(max(q, 1e-4) / dot(d, d));
    let n0 = o + d * (-k - half_); let n = normalize(round_(n0, b, along, across));
    let at = s.eye.xyz + way * (-k - half_);
    // in, through and out again
    let inner = refract(way, n, 1.0 / look.tint.w);
    let o1 = round_(at - b.at, b, along, across); let d1 = round_(inner, b, along, across);
    let chord = -2.0 * dot(o1, d1) / dot(d1, d1); let n1 = normalize(round_(o1 + d1 * chord, b, along, across));
    var out = refract(inner, -n1, look.tint.w); if (dot(out, out) < 0.5) { out = reflect(inner, -n1); }
    let c0 = max(dot(-way, n), 0.0); let r0 = pow((look.tint.w - 1.0) / (look.tint.w + 1.0), 2.0); let shine = r0 + (1.0 - r0) * pow(1.0 - c0, 5.0);
    let back = reflect(way, n);
    var c = seen(b.at, out) * exp(-look.tint.rgb * chord) * (1.0 - shine) + seen(b.at, back) * shine;
    c += s.sun_colour.rgb * (pow(max(dot(back, s.sun.xyz), 0.0), 900.0) * 6.0 * (0.05 + shine));
    var hidden = 1.0;
    if ((s.many.y & 2u) != 0u) {
        let uv = i.clip.xy / s.size.xy; let dim_u = textureDimensions(depth_t);
        let px = clamp(vec2i(uv * vec2f(dim_u)), vec2i(0), max(vec2i(dim_u) - vec2i(1), vec2i(0)));
        let z = textureLoad(depth_t, px, 0);
        let w = s.back * vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, z, 1.0);
        let inv_w = select(1.0 / w.w, 1.0, abs(w.w) < 1e-9);
        if (z != select(1.0, 0.0, (s.many.y & 1u) != 0u) && dot(s.deep, vec4f(w.xyz * inv_w - at, 0.0)) < 0.0) { hidden = 0.0; }
    }
    let col = textureLoad(before_t, vec2i(i.clip.xy), 0); var veil = vec3f(0.0);
    for (var j = 0; j < 8; j++) { veil += bands.to_rgb[j].rgb * exp(-dot(bands.swallow[j] + bands.scatter[j], col)); }
    // what it bends towards the eye is the scene without the cloud; so the middle, which bends least,
    // also lets through what is behind it
    let a = cover * hidden * (1.0 - look.more.z) * mix(0.68, 0.95, 1.0 - c0);
    return vec4f(c * max(veil, vec3f(0.0)) * a, a);
}
