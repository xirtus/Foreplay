// One light rig and one snow model for everything on screen, so ground, lumps, balls, walls and the
// snow stuck on the gloves all read as the same material.
struct Globals {
    view: mat4x4f, proj: mat4x4f, vp: mat4x4f, sh_n: mat4x4f, sh_f: mat4x4f,
    cam: vec4f,      // eye, time
    sun: vec4f,      // direction, wetness
    sun_c: vec4f,    // colour, fog density
    sky_c: vec4f, hor_c: vec4f, bounce_c: vec4f, fog_c: vec4f,
    lamp: array<vec4f, 3>, lamp_c: array<vec4f, 3>,
    res: vec4f,      // width, height, near, far
    ground: vec4f,   // cells a side, cell size, half width of the square, grains drawn for one
    tex: vec4f,      // 0, 0, pixels per unit at one metre, shadow lookups
    flake: vec4f, flake_wind: vec4f, wake: vec4f,
    mark: vec4f,     // aim ring: x, z, strength, radius
    cab: vec4f,      // a machine's cab: x, z, heading, height of its floor (0: none)
}
struct Mat {
    model: mat4x4f,
    col: vec4f,      // colour, kind (-1: from the mesh, -2: the figure)
    col2: vec4f,     // second colour, 1 = hide what the arms replace
    snow: vec4f,     // density, thinness, relief scale, blend into the ground
    cake: vec4f,     // snow stuck on: amount, palm bias, seed, frost
    tint: vec4f,     // aux.y, tone, first bone, sway
    grid: vec4f,     // terrain ring: centre, spacing, half width in cells
    hit: array<vec4f, 8>, // splats in rest space
}
@group(0) @binding(0) var<uniform> g: Globals;
@group(0) @binding(1) var height_t: texture_2d<f32>;
@group(0) @binding(2) var snow_t: texture_2d<f32>; // depth, density, looseness
@group(0) @binding(3) var lin_s: sampler;
@group(0) @binding(4) var<storage, read> bones: array<mat4x4f>;
@group(2) @binding(0) var<uniform> m: Mat;

const PI = 3.14159265;

// in the cab of the snowcat, whose floor the snow it pushes along can stand higher than
fn in_cab(p: vec3f) -> bool {
    let d = p.xz - g.cab.xy; let s = sin(g.cab.z); let c = cos(g.cab.z);
    return g.cab.w != 0. && p.y > g.cab.w && abs(d.x * c - d.y * s) < .56 && abs(d.x * s + d.y * c - .29) < .63;
}
// smoothstep that may also fall from a to b
fn ss(a: f32, b: f32, x: f32) -> f32 { let t = clamp((x - a) / (b - a), 0., 1.); return t * t * (3. - 2. * t); }
fn h11(q: f32) -> f32 { var p = fract(q * .1031); p *= p + 33.33; p *= p + p; return fract(p); }
fn h21(p: vec2f) -> f32 { var q = fract(p.xyx * .1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
fn h31(q: vec3f) -> f32 { var p = fract(q * .1031); p += dot(p, p.zyx + 31.32); return fract((p.x + p.y) * p.z); }
fn h33(q: vec3f) -> vec3f { var p = fract(q * vec3f(.1031, .1030, .0973)); p += dot(p, p.yxz + 33.33); return fract((p.xxy + p.yxx) * p.zyx); }
fn modf2(a: vec2f, b: f32) -> vec2f { return a - b * floor(a / b); }
fn mod3(a: vec3f, b: vec3f) -> vec3f { return a - b * floor(a / b); }
fn vn(p: vec2f) -> f32 {
    let i = floor(p); var f = fract(p); f = f * f * (3. - 2. * f);
    return mix(mix(h21(i), h21(i + vec2f(1., 0.)), f.x), mix(h21(i + vec2f(0., 1.)), h21(i + vec2f(1., 1.)), f.x), f.y) * 2. - 1.;
}
fn vn3(p: vec3f) -> f32 {
    let i = floor(p); var f = fract(p); f = f * f * (3. - 2. * f);
    return mix(mix(mix(h31(i), h31(i + vec3f(1., 0., 0.)), f.x), mix(h31(i + vec3f(0., 1., 0.)), h31(i + vec3f(1., 1., 0.)), f.x), f.y),
        mix(mix(h31(i + vec3f(0., 0., 1.)), h31(i + vec3f(1., 0., 1.)), f.x), mix(h31(i + vec3f(0., 1., 1.)), h31(i + vec3f(1., 1., 1.)), f.x), f.y), f.z) * 2. - 1.;
}
// value noise with its gradient (yzw)
fn vnd(p: vec3f) -> vec4f {
    let i = floor(p); let f = fract(p); let u = f * f * (3. - 2. * f); let du = 6. * f * (1. - f);
    let a = h31(i); let b = h31(i + vec3f(1., 0., 0.)); let c = h31(i + vec3f(0., 1., 0.)); let d = h31(i + vec3f(1., 1., 0.));
    let e = h31(i + vec3f(0., 0., 1.)); let g1 = h31(i + vec3f(1., 0., 1.)); let h = h31(i + vec3f(0., 1., 1.)); let k = h31(i + vec3f(1., 1., 1.));
    let k1 = b - a; let k2 = c - a; let k3 = e - a; let k4 = a - b - c + d; let k5 = a - c - e + h; let k6 = a - b - e + g1; let k7 = -a + b + c - d + e - g1 - h + k;
    return vec4f(-1. + 2. * (a + k1 * u.x + k2 * u.y + k3 * u.z + k4 * u.x * u.y + k5 * u.y * u.z + k6 * u.z * u.x + k7 * u.x * u.y * u.z),
        2. * du * vec3f(k1 + k4 * u.y + k6 * u.z + k7 * u.y * u.z, k2 + k5 * u.z + k4 * u.x + k7 * u.z * u.x, k3 + k6 * u.x + k5 * u.y + k7 * u.x * u.y));
}
fn qrot(q: vec4f, v: vec3f) -> vec3f { let t = 2. * cross(q.xyz, v); return v + q.w * t + cross(q.xyz, t); }
fn sky_color(d: vec3f) -> vec3f {
    let c = mix(g.hor_c.rgb, g.sky_c.rgb, 1. - exp(-max(d.y, 0.) * 3.2)); let s = max(dot(d, g.sun.xyz), 0.);
    return c + g.sun_c.rgb * (.012 * pow(s, 6.) + .05 * pow(s, 60.));
}
// depth runs from 1 at the near plane to 0 at the far one
fn lin(z: f32) -> f32 { return g.res.z * g.res.w / (g.res.z + z * (g.res.w - g.res.z)); }

// ---- the ground ----
fn huv(x: vec2f) -> vec2f { return (x + g.ground.z) / (g.ground.x * g.ground.y) + .5 / g.ground.x; }
//HEIGHT
fn hs(x: vec2f) -> vec4f { return vec4f(height(x), textureSampleLevel(snow_t, lin_s, huv(x), 0.).xyz); }
fn on_square(p: vec3f, m: f32) -> bool { return max(abs(p.x), abs(p.z)) < g.ground.z - m; }
// cubic B-spline height and slope from sixteen cells
fn hcubic(x: vec2f) -> vec3f {
    let q = (x + g.ground.z) / g.ground.y; let b = floor(q); let f = q - b; let i = vec2i(b); let e = 1. - f;
    let wx = vec4f(e.x * e.x * e.x, 3. * f.x * f.x * f.x - 6. * f.x * f.x + 4., -3. * f.x * f.x * f.x + 3. * f.x * f.x + 3. * f.x + 1., f.x * f.x * f.x) / 6.;
    let wy = vec4f(e.y * e.y * e.y, 3. * f.y * f.y * f.y - 6. * f.y * f.y + 4., -3. * f.y * f.y * f.y + 3. * f.y * f.y + 3. * f.y + 1., f.y * f.y * f.y) / 6.;
    let dx = vec4f(-e.x * e.x, 3. * f.x * f.x - 4. * f.x, -3. * f.x * f.x + 2. * f.x + 1., f.x * f.x) * .5;
    let dy = vec4f(-e.y * e.y, 3. * f.y * f.y - 4. * f.y, -3. * f.y * f.y + 2. * f.y + 1., f.y * f.y) * .5;
    var r = vec3f(0.); let l = vec2i(i32(g.ground.x) - 1);
    for (var j = 0; j < 4; j++) {
        var t: vec4f; for (var k = 0; k < 4; k++) { t[k] = textureLoad(height_t, clamp(i + vec2i(k - 1, j - 1), vec2i(0), l), 0).r; }
        let a = dot(wx, t); r += vec3f(a * wy[j], dot(dx, t) * wy[j], a * dy[j]);
    }
    return vec3f(r.x, r.yz / g.ground.y);
}
// land beyond the simulated square
fn far_land(x: vec2f) -> f32 {
    let r = length(x); var h = vn(x * .021 + 3.) * 3.2 + vn(x * .055) * 1.1 + vn(x * .16) * .3; let s = ss(110., 300., r);
    if (s > 0.) { var a = 0.; var k = .5; var q = x * .0075 + vec2f(7., 3.); for (var i = 0; i < 5; i++) { a += k * (1. - abs(vn(q))); q = q * 2.07 + vec2f(3., 9.); k *= .5; } h += s * (max(a - .42, 0.) * 88. - 4.); }
    return h * ss(18., 60., r) + .35 * vn(x * .09);
}
fn land_height(x: vec2f) -> f32 {
    let e = g.ground.z - .06; let c = clamp(x, vec2f(-e), vec2f(e)); let d = length(x - c);
    if (d <= 0.) { return height(x); }
    return mix(height(c), far_land(x) + .4, ss(0., 16., d));
}
// march the height field towards the sun: footprints cast crisp shadows without a shadow map
fn ground_shadow(p: vec3f, jit: f32, reach: f32) -> f32 {
    var s = 1.; var t = .013 + .005 * jit; let d = g.sun.xz; let k = g.sun.y;
    for (var i = 0; i < 16; i++) {
        let x = p.xz + d * t; if (max(abs(x.x), abs(x.y)) > g.ground.z - .05) { break; }
        s = min(s, 1. - ss(-.13 * t - .004, .07 * t + .006, height(x) - (p.y + k * t)));
        t = t * 1.36 + .004; if (t > reach || s <= .01) { break; }
    }
    return s;
}
fn ground_ao(p: vec3f, jit: f32) -> f32 {
    var o = 0.; var a = jit * 6.2831;
    for (var i = 0; i < 10; i++) {
        let r = select(.19, .055, i < 5); if (i == 5) { a += .6; } a += 1.2566;
        let q = vec2f(cos(a), sin(a)) * r * (.7 + .6 * fract(f32(i) * .618));
        let e = clamp((height(p.xz + q) - p.y) / length(q), 0., 3.); o += e / (1. + e);
    }
    return pow(clamp(1. - o / 10. * 1.45, 0., 1.), 1.15);
}

struct V {
    @builtin(position) pos: vec4f,
    @location(0) p: vec3f, @location(1) n: vec3f, @location(2) l: vec3f, @location(3) ln: vec3f,
    @location(4) t: vec4f, @location(5) @interpolate(flat) id: f32,
}
struct Vert { @location(0) p: vec3f, @location(1) n: vec3f, @location(2) aux: vec2f }
struct Inst { @location(3) pr: vec4f, @location(4) q: vec4f, @location(5) s: vec4f }

@vertex fn vs_static(v: Vert) -> V {
    let w = m.model * vec4f(v.p, 1.); let k = mat3x3f(m.model[0].xyz, m.model[1].xyz, m.model[2].xyz);
    let n = normalize(k * (v.n / vec3f(dot(k[0], k[0]), dot(k[1], k[1]), dot(k[2], k[2]))));
    return V(g.vp * w, w.xyz, n, v.p, v.n, vec4f(v.aux, m.tint.xy), v.aux.x);
}
// people: places come anew each picture, and every point has its own colour
@vertex fn vs_folk(v: Vert, @location(6) bi: vec4u, @location(7) colour: vec4f) -> V {
    return V(g.vp * vec4f(v.p, 1.), v.p, v.n, v.p, colour.rgb, vec4f(v.aux, 0., 0.), v.aux.x);
}
@vertex fn vs_inst(v: Vert, i: Inst) -> V {
    let w = i.pr.xyz + qrot(i.q, v.p * i.s.xyz) * i.pr.w;
    return V(g.vp * vec4f(w, 1.), w, qrot(i.q, normalize(v.n / i.s.xyz)), v.p * i.pr.w + i.s.w * 31., v.n, vec4f(v.aux.x, i.s.w, i.pr.w, 0.), v.aux.x);
}
@vertex fn vs_bones(v: Vert, @location(6) bi: vec4u, @location(7) bw: vec4f) -> V {
    let o = u32(m.tint.z); let b = bones[o + bi.x] * bw.x + bones[o + bi.y] * bw.y + bones[o + bi.z] * bw.z + bones[o + bi.w] * bw.w;
    let w = b * vec4f(v.p, 1.);
    return V(g.vp * w, w.xyz, normalize((b * vec4f(v.n, 0.)).xyz), v.p, v.n, vec4f(v.aux, 0., 0.), v.aux.x);
}
// trees and what grows on them; those beyond the square are lifted onto the land here
@vertex fn vs_land(v: Vert, i: Inst, @location(6) base: vec2f) -> V {
    var w = i.pr.xyz + qrot(i.q, v.p * i.s.xyz) * i.pr.w; if (base.x < 900.) { w.y += land_height(base); }
    let k = max(w.y - 1., 0.) * .004 * m.tint.w; let t = g.cam.w;
    w += vec3f(sin(t * 1.1 + i.pr.x * .7 + i.pr.z), 0., cos(t * .9 + i.pr.z)) * k;
    return V(g.vp * vec4f(w, 1.), w, qrot(i.q, normalize(v.n / i.s.xyz)), v.p, v.n, vec4f(v.aux.x, i.s.w, i.pr.w, 0.), v.aux.x);
}
@vertex fn vs_terrain(@location(0) c: vec2f) -> V {
    var x = m.grid.xy + c * m.grid.z;
    // slide the outer rows onto the next, coarser grid so the rings meet without cracks
    let e = max(abs(c.x), abs(c.y)) / m.grid.w; x -= modf2(c, 2.) * m.grid.z * ss(.80, .96, e);
    let p = vec3f(x.x, land_height(x), x.y); let up = vec3f(0., 1., 0.);
    return V(g.vp * vec4f(p, 1.), p, up, p, up, vec4f(0.), 0.);
}
