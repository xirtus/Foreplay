// One light rig, one sand model and one water model, so the beach, a clod, a castle wall and the sand
// stuck on a hand all read as the same material at their own moisture.
struct Globals {
    view: mat4x4f, proj: mat4x4f, vp: mat4x4f, sh_n: mat4x4f, sh_f: mat4x4f,
    cam: vec4f,      // eye, time
    sun: vec4f,      // direction, what to show: 0 the beach, 1 moisture, 2 flow
    sun_c: vec4f,    // colour, fog density
    sky_c: vec4f,    // colour, cloud cover
    mid_c: vec4f, hor_c: vec4f, bounce_c: vec4f, fog_c: vec4f,
    res: vec4f,      // width, height, near, far
    sea: vec4f,      // tide, wave height, shadow map texel near and far
    dial: vec4f,     // pixels per metre at one metre, shadow lookups, steps of the mirror march, grain mode
    swell: array<vec4f, 5>,
    mark: array<vec4f, 2>, // aim rings: x, z, brightness, radius
}
struct Mat {
    model: mat4x4f,
    col: vec4f,      // colour, kind (below 0: from the mesh)
    col2: vec4f,     // second colour, 1 = only what hangs below your own eyes
    sand: vec4f,     // moisture (-1 instance, -2 built), relief scale, blend into the ground, smoothness
    cake: vec4f,     // sand stuck on: amount, palm bias, seed, wet skin
    tint: vec4f,     // aux.y, tone, first bone, 0
    grid: vec4f,     // terrain ring: centre, spacing, half width in cells
}
@group(0) @binding(0) var<uniform> g: Globals;
@group(0) @binding(1) var height_t: texture_2d<f32>;
@group(0) @binding(2) var cover_t: texture_2d<f32>; // packing, moisture offset, looseness
@group(0) @binding(3) var sea_a_t: texture_2d<f32>; // surface, u, w, foam
@group(0) @binding(4) var sea_b_t: texture_2d<f32>; // depth, table, skin wetness, stranded foam
@group(0) @binding(5) var noise_t: texture_2d<f32>;
@group(0) @binding(6) var lace_t: texture_2d<f32>;
@group(0) @binding(7) var vol_t: texture_3d<f32>;   // slope x y z, height
@group(0) @binding(8) var lin_s: sampler;
@group(0) @binding(9) var rep_s: sampler;
@group(0) @binding(10) var<storage, read> bones: array<mat4x4f>;
@group(0) @binding(11) var vol_s: sampler;
@group(2) @binding(0) var<uniform> m: Mat;

const PI = 3.14159265;

// smoothstep that may also fall from a to b
fn ss(a: f32, b: f32, x: f32) -> f32 { let t = clamp((x - a) / (b - a), 0., 1.); return t * t * (3. - 2. * t); }
fn ss2(a: vec2f, b: vec2f, x: vec2f) -> vec2f { let t = clamp((x - a) / (b - a), vec2f(0.), vec2f(1.)); return t * t * (3. - 2. * t); }
fn h11(q: f32) -> f32 { var p = fract(q * .1031); p *= p + 33.33; p *= p + p; return fract(p); }
fn h21(p: vec2f) -> f32 { var q = fract(p.xyx * .1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
fn h31(q: vec3f) -> f32 { var p = fract(q * .1031); p += dot(p, p.zyx + 31.32); return fract((p.x + p.y) * p.z); }
fn h33(q: vec3f) -> vec3f { var p = fract(q * vec3f(.1031, .1030, .0973)); p += dot(p, p.yxz + 33.33); return fract((p.xxy + p.yxx) * p.zyx); }
fn fmod(a: f32, b: f32) -> f32 { return a - b * floor(a / b); }
fn fmod2(a: vec2f, b: f32) -> vec2f { return a - b * floor(a / b); }
fn vn(p: vec2f) -> f32 {
    let i = floor(p); var f = fract(p); f = f * f * (3. - 2. * f);
    return mix(mix(h21(i), h21(i + vec2f(1., 0.)), f.x), mix(h21(i + vec2f(0., 1.)), h21(i + vec2f(1., 1.)), f.x), f.y) * 2. - 1.;
}
fn vn3(p: vec3f) -> f32 {
    let i = floor(p); var f = fract(p); f = f * f * (3. - 2. * f);
    return mix(mix(mix(h31(i), h31(i + vec3f(1., 0., 0.)), f.x), mix(h31(i + vec3f(0., 1., 0.)), h31(i + vec3f(1., 1., 0.)), f.x), f.y),
        mix(mix(h31(i + vec3f(0., 0., 1.)), h31(i + vec3f(1., 0., 1.)), f.x), mix(h31(i + vec3f(0., 1., 1.)), h31(i + vec3f(1., 1., 1.)), f.x), f.y), f.z) * 2. - 1.;
}
fn qrot(q: vec4f, v: vec3f) -> vec3f { let t = 2. * cross(q.xyz, v); return v + q.w * t + cross(q.xyz, t); }
fn lacel(x: vec2f, l: f32) -> f32 { return textureSampleLevel(lace_t, rep_s, x, l).b; }

fn sky_color(d: vec3f) -> vec3f {
    let y = max(d.y, 0.); let s = max(dot(d, g.sun.xyz), 0.); let low = exp(-y * 9.);
    // the warm band gathers under the sun and fades round to the far side
    let az = dot(normalize(d.xz + 1e-4), normalize(g.sun.xz + 1e-4)) * .5 + .5;
    let c = mix(mix(g.mid_c.rgb, g.sky_c.rgb, 1. - exp(-y * 3.2)), g.hor_c.rgb * mix(.62, 1.12, az * az), low * mix(.72, 1., az));
    return c + g.sun_c.rgb * (.030 * pow(s, 5.) * (.4 + .6 * low) + .07 * pow(s, 40.) + .20 * pow(s, 400.));
}
// the same sky with its clouds, for the dome and for everything that mirrors it
fn sky_full(d: vec3f, lod: f32) -> vec3f {
    var c = sky_color(d); if (d.y < .012) { return c; }
    let sun_c = g.sun_c.rgb; let sky_c = g.sky_c.rgb; let hor_c = g.hor_c.rgb; let mid_c = g.mid_c.rgb;
    let q = d.xz / (d.y + .10); let s = max(dot(d, g.sun.xyz), 0.); let t = g.cam.w * .0005; let up = ss(.012, .09, d.y);
    // high thin streaks
    let h = vec2f(q.x * .030 + q.y * .012, q.y * .115 - q.x * .02) + t * .6;
    var ci = lacel(h + .13, lod) * .62 + lacel(h * 3.1 + .4, lod) * .38; ci = ss(.50, .86, ci) * ss(.35, .62, lacel(q * .017 + .2, lod));
    c = mix(c, hor_c * .55 + mid_c * .30 + sun_c * (.06 + .30 * pow(s, 6.)), ci * .62 * up);
    // broken low cloud, lit from the sun's side
    let p = q * .062 + vec2f(t, .31); let so = normalize(g.sun.xz + 1e-4) * .020;
    let a = lacel(p, lod) * .62 + lacel(p * 3.3 + .3, lod) * .26 + lacel(p * 9.1 + .1, lod) * .12;
    let b = lacel(p + so, lod) * .62 + lacel(p * 3.3 + .3 + so * 1.5, lod) * .26 + .06;
    let th = .735 - g.sky_c.w * .22; let k0 = ss(th, th + .075, a); let core = ss(th + .03, th + .20, a);
    let lit = sun_c * (.105 + .34 * pow(s, 5.)) + hor_c * .22 + sky_c * .25; let dark = mix(mid_c, sky_c, .35) * .62 + hor_c * .14;
    var k = mix(dark, lit, clamp(.62 + (a - b) * 7. - core * .42, 0., 1.)); k += sun_c * .55 * pow(s, 14.) * (1. - core);
    return mix(c, k, k0 * .93 * ss(.012, .10, d.y));
}
// depth runs from 1 at the near plane to 0 at the far one
fn lin(z: f32) -> f32 { return g.res.z * g.res.w / (g.res.z + z * (g.res.w - g.res.z)); }

// ---- the two fields. The sand square is 2048 x 12.5 mm; the sea grid 256 x 280 at 10 cm ----
const HN = 2048.; const HC = .0125; const HHALF = 12.8; const WNX = 256.; const WNZ = 280.; const WDX = .1; const WZ0 = -20.4; const WZ1 = 7.6;
fn huv(x: vec2f) -> vec2f { return (x + HHALF) / (HN * HC) + .5 / HN; }
fn mx(x: f32) -> f32 { let t = fmod(x + HHALF, 4. * HHALF); return select(t, 4. * HHALF - t, t > 2. * HHALF) - HHALF; } // the shore repeats as mirrors
fn suv(x: vec2f) -> vec2f { return (vec2f(mx(x.x) + HHALF, x.y - WZ0) - .04375) / WDX; }
//FIELDS
fn hs(x: vec2f) -> vec4f { return vec4f(height(x), textureSampleLevel(cover_t, lin_s, huv(x), 0.).xyz); }
fn on_square(p: vec3f) -> bool { return max(abs(p.x), abs(p.z)) < HHALF - .1; }
struct Spline { wx: vec4f, wy: vec4f, dx: vec4f, dy: vec4f }
fn bspl(f: vec2f) -> Spline {
    let e = 1. - f; let f2 = f * f; let f3 = f2 * f;
    return Spline(vec4f(e.x * e.x * e.x, 3. * f3.x - 6. * f2.x + 4., -3. * f3.x + 3. * f2.x + 3. * f.x + 1., f3.x) / 6.,
        vec4f(e.y * e.y * e.y, 3. * f3.y - 6. * f2.y + 4., -3. * f3.y + 3. * f2.y + 3. * f.y + 1., f3.y) / 6.,
        vec4f(-e.x * e.x, 3. * f2.x - 4. * f.x, -3. * f2.x + 2. * f.x + 1., f2.x) * .5,
        vec4f(-e.y * e.y, 3. * f2.y - 4. * f.y, -3. * f2.y + 2. * f.y + 1., f2.y) * .5);
}
// cubic B-spline value and slope from sixteen cells
fn hcubic(x: vec2f) -> vec3f {
    let q = (x + HHALF) / HC; let b = floor(q); let i = vec2i(b); let s = bspl(q - b); var r = vec3f(0.); let l = vec2i(i32(HN) - 1);
    for (var j = 0; j < 4; j++) {
        var t: vec4f; for (var k = 0; k < 4; k++) { t[k] = textureLoad(height_t, clamp(i + vec2i(k - 1, j - 1), vec2i(0), l), 0).r; }
        let a = dot(s.wx, t); r += vec3f(a * s.wy[j], dot(s.dx, t) * s.wy[j], a * s.dy[j]);
    }
    return vec3f(r.x, r.yz / HC);
}
fn scubic(x: vec2f) -> vec3f {
    let q = suv(x); let b = floor(q); let i = vec2i(b); let s = bspl(q - b); var r = vec3f(0.); let l = vec2i(i32(WNX) - 1, i32(WNZ) - 1);
    for (var j = 0; j < 4; j++) {
        var t: vec4f; for (var k = 0; k < 4; k++) { t[k] = textureLoad(sea_a_t, clamp(i + vec2i(k - 1, j - 1), vec2i(0), l), 0).r; }
        let a = dot(s.wx, t); r += vec3f(a * s.wy[j], dot(s.dx, t) * s.wy[j], a * s.dy[j]);
    }
    r = vec3f(r.x, r.yz / WDX); if (fmod(x.x + HHALF, 4. * HHALF) > 2. * HHALF) { r.y = -r.y; } return r;
}
fn smin_(a: f32, b: f32, k: f32) -> f32 { let h = max(k - abs(a - b), 0.); return min(a, b) - h * h / (4. * k); }
fn profile(z: f32) -> f32 {
    let s = z + 4.;
    if (s < 0.) { let d = -s; let e = min(d, 40.); let a = -min(.075 * e - .0009 * e * e, 1.62) + .10 * exp(-(d - 11.) * (d - 11.) / 9.); return a - ss(38., 120., d) * 2.5; }
    return smin_(.092 * s, .90 + .012 * min(s, 40.), .35);
}
fn far_land(x: vec2f) -> f32 {
    var y = profile(x.y) + .035 * cos(mx(x.x) * .62 + .8) * ss(-8., 0., x.y) * ss(8., 2., x.y);
    // dunes behind, a headland far along the shore
    let b = x.y - 12.5; if (b > 0.) { let r = 1. - abs(vn(vec2f(x.x * .045 + 3., x.y * .09))); y += ss(0., 14., b) * (1.0 + 2.6 * r * r + .35 * vn(x * .35)) + .05 * vn(x * 1.1) * ss(0., 2., b); }
    else { y += ss(4.5, 7.5, x.y) * .03 * vn(x * .9 + 3.); }
    let h = ss(170., 330., -x.x - .25 * x.y) * ss(-330., -150., x.y); if (h > 0.) { y += h * (34. + 16. * vn(x * .012) + 7. * vn(x * .04) + 2. * vn(x * .15)); }
    return y;
}
fn land_height(x: vec2f) -> f32 {
    let c = clamp(x, vec2f(-HHALF + .06), vec2f(HHALF - .06)); let d = length(x - c);
    if (d <= 0.) { return height(x); }
    return mix(far_land(x) + height(c) - far_land(c), far_land(x), ss(0., 1.6, d));
}
// pore saturation against height over the water table (van Genuchten, Noordwijk beach)
fn retention(z: f32) -> f32 { if (z <= 0.) { return 1.; } let a = pow(3.5 * z, 4.5); return .03 + .97 / pow(1. + a, .7778); }
fn moist(p: vec3f, b: vec4f, d: f32) -> f32 {
    var z = p.y - b.g; z += (vn(p.xz * 1.3) * .030 + vn(p.xz * 4.7 + 3.) * .018 + vn(p.xz * 13.) * .008) * ss(.02, .14, z);
    return clamp(max(retention(z) * (1. - .92 * ss(.25, .46, z)), b.b * step(p.y, 2.)) + d, 0., 1.);
}
// open water seaward of the grid: the same swell, taller out where it has not yet broken. x: height, y: distance out, z: crest
fn open_sea(x: vec2f) -> vec3f {
    let s = max(WZ0 - x.y, 0.); var a0 = 0.; let d = 1. + .045 * s; let q = 2. / .045 * (sqrt(d) - 1.) / 3.132;
    let wob = vn(vec2f(x.x * .02, s * .012 + 4.)) * 3. * ss(0., 30., s);
    for (var i = 0; i < 5; i++) { let w = g.swell[i]; let c = cos(PI * w.w * (x.x + HHALF) / (2. * HHALF)); a0 += w.x * select(1., c, w.w > 0.) * cos(w.z + w.y * (q + wob * .3)); }
    let grow = 1. + 4.4 * ss(5., 40., s) * (1. - .45 * ss(80., 260., s)); var a = a0 * g.sea.y * grow; a += .55 * a * abs(a) / grow; let far = exp(-s * .004);
    let chop = (vn(x * vec2f(.35, .55) + g.cam.w * vec2f(.2, .7)) + .5 * vn(x * vec2f(.9, 1.3) - g.cam.w * vec2f(.5, -.9))) * .05 * ss(3., 30., s);
    return vec3f(g.sea.x + a * mix(.35, 1., far) + chop, s, a0 / .42);
}
// height and crest
fn sea_height(x: vec2f) -> vec2f {
    if (x.y > WZ1 - .1) { return vec2f(-9., 0.); } let o = ss(WZ0 + 1.6, WZ0 + .1, x.y); var a = vec3f(0.); if (o > 0.) { a = open_sea(x); } if (o >= 1.) { return a.xz; }
    return vec2f(mix(sea_a(x).r, a.x, o), a.z);
}
// march the height field towards the sun: footprints cast crisp shadows without a shadow map
fn ground_shadow(p: vec3f, jit: f32, reach: f32) -> f32 {
    var s = 1.; var t = .013 + .005 * jit; let d = g.sun.xz; let k = g.sun.y;
    for (var i = 0; i < 14; i++) {
        let x = p.xz + d * t; if (max(abs(x.x), abs(x.y)) > HHALF - .05) { break; }
        s = min(s, 1. - ss(-.10 * t - .003, .06 * t + .005, height(x) - (p.y + k * t)));
        t = t * 1.36 + .004; if (t > reach || s <= .01) { break; }
    }
    return s;
}
fn ground_ao(p: vec3f, jit: f32) -> f32 {
    var o = 0.; var a = jit * 6.2831;
    for (var i = 0; i < 8; i++) {
        let r = select(.16, .045, i < 4); if (i == 4) { a += .6; } a += 1.5708;
        let q = vec2f(cos(a), sin(a)) * r * (.7 + .6 * fract(f32(i) * .618));
        let e = clamp((height(p.xz + q) - p.y) / length(q), 0., 3.); o += e / (1. + e);
    }
    return pow(clamp(1. - o / 8. * 1.45, 0., 1.), 1.15);
}
// what the last wash wrote on the sand: branching runnels, low uneven swells and the ridge at each reach of the water
fn reach_(x: vec2f, k: f32) -> f32 { let a = .5 + .5 * sin(x.x * (1.05 + .23 * k) + k * 2.1 + .9 * vn(x.xx * vec2f(.31, .17) + k * 5.)); return g.sea.x + .150 + .105 * k + .060 * sqrt(a) + .012 * vn(x * vec2f(2.1, 1.) + k * 9.); }
fn warp_(x: vec2f) -> vec2f { return x + vec2f(.16 * vn(x * 1.9) + .05 * vn(x * 6.1), .20 * vn(x * 1.3 + 7.)); }
// Wind ripples on dry sand: crests about 9 cm apart across the wind, a long gentle upwind slope and
// a short steep lee, sinuous and forking. Height in metres per unit amplitude; .y is how near a crest.
const WIND_RIP = vec2f(.876, .482);
fn ripple_(x: vec2f) -> vec2f {
    let a = dot(x, WIND_RIP) / .09 + 1.7 * vn(x * .85 + 3.) + .45 * vn(x * 3.7 + 11.) + .12 * vn(x * 11.);
    let f = fract(a); let e = .72;
    let h = select(ss(1., e, f), ss(0., e, f), f < e);
    return vec2f(h - .5, ss(.16, .0, abs(f - e)));
}
fn lines_(x: vec2f, y: f32) -> f32 {
    var l = 0.; for (var i = 0; i < 3; i++) { let k = f32(i); let d = (y - reach_(x, k)) / .092; if (abs(d) < .09) { l = max(l, exp(-d * d * select(2600., 9000., d > 0.)) * (.45 + .55 * vn(x * vec2f(3.1, .7) + k * 7.))); } }
    return max(l, 0.);
}
// height in metres, runnel
fn swell_(w: vec2f, m0: f32, fine: f32) -> vec2f {
    var r = 0.; var a = 0.;
    if (m0 > .01) { a = vn(w * vec2f(10.5, 2.1) + 3.) + .62 * vn(w * vec2f(26., 5.7) + 1.); let b = vn(w * vec2f(5.2, .95) + 21.) + .5 * vn(w * vec2f(13., 2.6) + 4.); r = max(exp(-a * a * 7.), exp(-b * b * 9.) * .8) * m0; }
    var h = -.0012 * r + .0009 * a * m0 + .0034 * vn(w * vec2f(2.7, 6.3) + 5.) + .0015 * vn(w * vec2f(7.7, 15.) + 9.); if (fine > 0.) { h += .0004 * fine * vn(w * vec2f(31., 44.)); } return vec2f(h, r);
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
    return V(g.vp * w, w.xyz, normalize(k * v.n), v.p, v.n, vec4f(v.aux, m.tint.xy), v.aux.x);
}
@vertex fn vs_inst(v: Vert, i: Inst) -> V {
    let w = i.pr.xyz + qrot(i.q, v.p * i.s.xyz) * i.pr.w;
    return V(g.vp * vec4f(w, 1.), w, qrot(i.q, normalize(v.n / i.s.xyz)), v.p * i.pr.w + i.s.w * 31., v.n, vec4f(v.aux.x, fract(i.s.w) / .98, i.pr.w, floor(i.s.w)), v.aux.x);
}
@vertex fn vs_bones(v: Vert, @location(6) bi: vec4u, @location(7) bw: vec4f) -> V {
    let o = u32(m.tint.z); let b = bones[o + bi.x] * bw.x + bones[o + bi.y] * bw.y + bones[o + bi.z] * bw.z + bones[o + bi.w] * bw.w;
    let w = b * vec4f(v.p, 1.);
    return V(g.vp * w, w.xyz, normalize((b * vec4f(v.n, 0.)).xyz), v.p, v.n, vec4f(v.aux, 0., 0.), v.aux.x);
}
fn grid_at(c: vec2f) -> vec2f { // slide the outer rows onto the next, coarser ring so they meet without cracks
    var x = m.grid.xy + c * m.grid.z - fmod2(c, 2.) * m.grid.z * ss(.80, .96, max(abs(c.x), abs(c.y)) / m.grid.w);
    // and draw its own inner rows back to the edge of the finer ring inside it, so that neither lies over the other
    let d = x - m.col.xy; let a = abs(d); if (max(a.x, a.y) < m.col.z * .9999) { if (a.x > a.y) { x.x = m.col.x + select(-1., 1., d.x > 0.) * m.col.z; } else { x.y = m.col.y + select(-1., 1., d.y > 0.) * m.col.z; } }
    return x;
}
@vertex fn vs_terrain(@location(0) c: vec2f) -> V {
    let x = grid_at(c); let p = vec3f(x.x, land_height(x), x.y); let up = vec3f(0., 1., 0.);
    return V(g.vp * vec4f(p, 1.), p, up, p, up, vec4f(0.), 0.);
}
struct SeaV { @builtin(position) pos: vec4f, @location(0) p: vec3f, @location(1) c: vec2f }
@vertex fn vs_sea(@location(0) c: vec2f) -> SeaV {
    let x = grid_at(c); let z = sea_height(x); let b = land_height(x); var p = vec3f(x.x, max(z.x, b + .0004), x.y);
    // open-sea crests lean towards the beach
    if (x.y < WZ0) { p.z += ss(2., 20., WZ0 - x.y) * max(z.y, 0.) * z.y * g.sea.y * 1.1; }
    return SeaV(g.vp * vec4f(p, 1.), p, vec2f(z.y, z.x - b));
}
struct SkyV { @builtin(position) pos: vec4f, @location(0) d: vec3f }
@vertex fn vs_sky(@builtin(vertex_index) i: u32) -> SkyV {
    let q = vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2. - 1.; let v = vec3f(q.x / g.proj[0][0], q.y / g.proj[1][1], -1.);
    return SkyV(vec4f(q, 0., 1.), v * mat3x3f(g.view[0].xyz, g.view[1].xyz, g.view[2].xyz));
}
struct GrassV { @builtin(position) pos: vec4f, @location(0) p: vec3f, @location(1) u: vec2f, @location(2) k: f32 }
@vertex fn vs_grass(v: Vert, @location(3) a: vec4f, @location(4) b: vec4f) -> GrassV {
    let t = v.p.y; let d = vec2f(cos(a.w), sin(a.w)); let h = b.x; let tm = g.cam.w; let w = sin(tm * 1.7 + a.x * .8 + a.z * .5) * .5 + sin(tm * 3.1 + a.x * 2. + a.w) * .2; let l = b.y + (.18 + .12 * w) * h;
    var p = vec3f(a.x, land_height(a.xz) - .02, a.z) + vec3f(d.x * l * t * t, h * t * (1. - .25 * l * t), d.y * l * t * t) + vec3f(.12 * w * t * t, 0., .05 * w * t * t) * h; let e = g.cam.xyz - p;
    p += normalize(cross(vec3f(d.x * .5, 1., d.y * .5), normalize(e))) * v.p.x * (.0045 + .0016 * length(e) * .25) * (1. - t * .85);
    return GrassV(g.vp * vec4f(p, 1.), p, vec2f(v.p.x, t), b.z);
}
// gulls riding the wind
@vertex fn vs_gull(v: Vert, @location(3) a: vec4f, @location(4) b: vec4f) -> V {
    let t = g.cam.w * b.x + b.y; let c = vec3f(sin(t) * a.w + a.x, a.y + sin(t * 1.7) * .8, cos(t) * a.w * .6 + a.z); let f = normalize(vec3f(cos(t), 0., -sin(t) * .6) * sign(b.x)); let r = normalize(cross(vec3f(0., 1., 0.), f));
    let beat = sin(g.cam.w * 8. + b.y * 7.) * ss(-.2, .6, sin(g.cam.w * .6 + b.y * 3.)); let up = vec3f(0., 1., 0.); let u = normalize(up + r * .35);
    let p = c + (r * v.p.x + u * (v.p.y + v.aux.x * (.10 + .30 * beat)) + f * v.p.z) * b.z;
    return V(g.vp * vec4f(p, 1.), p, u, v.p, up, vec4f(0.), 0.);
}
