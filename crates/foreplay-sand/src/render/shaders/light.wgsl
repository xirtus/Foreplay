@group(1) @binding(0) var sh_near: texture_depth_2d;
@group(1) @binding(1) var sh_far: texture_depth_2d;
@group(1) @binding(2) var cmp_s: sampler_comparison;
@group(1) @binding(3) var scene_t: texture_2d<f32>;
@group(1) @binding(4) var dist_t: texture_2d<f32>; // distance along the view axis, metres

// x: light, y: how far inside this map the point lies
fn shadow_map(t: texture_depth_2d, mt: mat4x4f, p: vec3f, texel: f32, rad: f32, rot: f32, bias: f32) -> vec2f {
    let q = mt * vec4f(p, 1.); let c = vec2f(q.x * .5 + .5, .5 - q.y * .5); let e = min(c, 1. - c);
    let inside = ss(0., .05, min(e.x, e.y)) * step(q.z, 1.); if (inside <= 0.) { return vec2f(1., 0.); }
    var s = 0.; var a = rot * 6.2831; let n = i32(g.dial.y);
    for (var i = 0; i < n; i++) { let r = sqrt((f32(i) + .5) / f32(n)) * rad; a += 2.39996; s += textureSampleCompareLevel(t, cmp_s, c + vec2f(cos(a), sin(a)) * r * texel, q.z - bias); }
    return vec2f(s / f32(n), inside);
}
fn sun_shadow(p: vec3f, n: vec3f, frag: vec2f) -> f32 {
    let rot = h21(frag); let off = .6 + 1.8 * (1. - max(dot(n, g.sun.xyz), 0.));
    let a = shadow_map(sh_near, g.sh_n, p + n * .0035 * off, g.sea.z, 2.4, rot, .0004); if (a.y >= 1.) { return a.x; }
    return mix(shadow_map(sh_far, g.sh_f, p + n * .02 * off, g.sea.w, 2.2, rot, .0006).x, a.x, a.y);
}
fn ggx(nh: f32, r: f32) -> f32 { let a = r * r * r * r; let d = nh * nh * (a - 1.) + 1.; return a / (PI * d * d + 1e-6); }
fn fogged(c: vec3f, p: vec3f) -> vec3f {
    let d = p - g.cam.xyz; let l = length(d); let f = 1. - exp(-l * g.sun_c.w * (1. + .5 * exp(-max(p.y, 0.) * .3)));
    return mix(c, mix(g.fog_c.rgb, sky_color(vec3f(d.x, max(d.y, .02 * l), d.z) / l), .6), clamp(f, 0., 1.));
}
fn ambient(n: vec3f, ao: f32) -> vec3f { return mix(g.bounce_c.rgb, mix(g.hor_c.rgb, g.sky_c.rgb, .55), n.y * .5 + .5) * pow(vec3f(clamp(ao, .02, 1.)), vec3f(1.0, 1.08, 1.2)); }

// One wet sand for everything. Relief comes from a volume of noise that has no direction, so nothing can
// read as wood or weave. Grains are cells hashed in space, always about as big as a pixel or a real
// grain, whichever is larger: each has its own tilt, its own mineral and a facet that can catch the sun.
fn pcg(q: vec3u) -> vec3u { var v = q * 1664525u + 1013904223u; v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y; v ^= v >> vec3u(16u); v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y; return v; }
const R1 = mat3x3f(.36, .48, -.8, -.8, .6, 0., .48, .64, .6); const R2 = mat3x3f(.7071, -.5, .5, .5, .8536, .1464, -.5, .1464, .8536);
const SDRY = vec3f(.500, .418, .318); const SWET = vec3f(.126, .100, .077);
struct Grain { n: vec3f, tone: f32, kind: f32, lump: f32, facet: vec3f, glint: f32 } // facet: where the grain's brightest face points; glint: how much of the pixel it is
struct Foot { dx: vec3f, dy: vec3f } // how the grain space runs across one pixel
fn grain_space(q: vec3f) -> vec3f { return R1 * (R2 * q); }
fn vol(q: vec3f, f: Foot, r: mat3x3f, k: f32) -> vec4f { return textureSampleGrad(vol_t, vol_s, q, r * f.dx * k, r * f.dy * k) * 2. - 1.; }
// q in metres, f its change over a pixel. k: strength of the relief from 25 mm down to 2 mm
fn grain_normal(q: vec3f, f: Foot, n: vec3f, dist: f32, k: f32) -> Grain {
    var s = vec3f(0.); var o = Grain(n, .5, .5, 0., n, 0.);
    var a = ss(22., 5., dist); if (a > 0.) { let t = vol(R1 * q * 5.3, f, R1, 5.3); s += (t.xyz * R1) * .30 * a; o.lump = t.w; }
    a = ss(7., 1.8, dist); if (a > 0.) { let t = vol(R2 * q * 14.7 + .31, f, R2, 14.7); s += (t.xyz * R2) * .36 * a; o.lump += t.w * .6 * a; }
    a = ss(2.4, .6, dist); if (a > 0.) { let t = vol(R1 * (R2 * q) * 47. + .77, f, R1 * R2, 47.); s += ((t.xyz * R1) * R2) * .34 * a; }
    a = ss(1.1, .35, dist); if (a > 0.) { let t = vol(R2 * (R1 * q) * 139. + .13, f, R2 * R1, 139.); s += ((t.xyz * R2) * R1) * .36 * a; o.tone += t.w * .16 * a; }
    s *= k;
    let u = grain_space(q); let pa = length(f.dx); let pb = length(f.dy); let px = max(pa, pb); let pm = min(px, min(pa, pb) * 1.6);
    let lv = max(log2(px * 1.15 / .00042), 0.); let l0 = floor(lv); let fr = lv - l0; var tone = 0.; var best = 0.;
    for (var i = 0; i < 2; i++) {
        let l = l0 + f32(i); let w = select(fr, 1. - fr, i == 0); if (l > 9. || w < .02) { continue; } let c = .00042 * exp2(l);
        let h = pcg(vec3u(vec3i(floor(u / c)) + (1 << 20u)) + u32(l) * 7919u); let r = vec3f(h & vec3u(0xffffu)) / 65535.; let e = vec3f(h >> vec3u(16u)) / 65535.; let am = exp2(-.42 * l);
        s += (r - .5) * 1.05 * am * w * (.45 + .55 * k); tone += (e.x - .5) * 2. * am * w; if (w > best) { best = w; o.kind = mix(.5, e.y, am); }
        if (w >= .5) { o.facet = normalize(n + (e - .5) * 1.5); let d = (fract(u / c) - .5 - (r.yzx - .5) * .5) * c / max(pm, .00016); o.glint = (.07 + 1.75 * pow(r.x, 6.)) * exp2(-.40 * l) * ss(1.05, .45, length(d)); }
    }
    o.tone = clamp(o.tone + .5 * tone, 0., 1.); o.n = normalize(n - (s - n * dot(s, n))); return o;
}
// Colour against pore saturation: four fifths of the darkening comes with the first few percent
// of water, then nothing much changes until the pores fill and the surface turns to a mirror.
fn sand_albedo(s: f32, tone: f32, kind: f32) -> vec3f {
    let w = 1. - exp(-max(s - .05, 0.) * 26.); var c = mix(SDRY, SWET, w) * mix(1.36, .68, ss(.45, 1., s));
    c *= 1. + tone * mix(.20, .34, w); c *= mix(vec3f(1.), vec3f(1.10, .99, .86), (kind - .5) * 1.4); // amber and grey quartz
    c = mix(c, vec3f(.68, .62, .54) * mix(1., .55, w), ss(.955, .985, kind) * .75);                   // shell crumbs
    return mix(c, vec3f(.050, .042, .040), ss(.085, .055, kind) * .70);                               // heavy dark grains
}
// s0: saturation. film: 0..1 how much of a mirror the surface already is (drawn for built sand here)
fn shade_sand(p: vec3f, gn: vec3f, s0: f32, ao: f32, sh: f32, film: f32, z: Grain) -> vec3f {
    let n = z.n; let v = normalize(g.cam.xyz - p); let s = clamp(s0 + z.lump * .05 * ss(.02, .2, s0) * (1. - film), 0., 1.); let sun = g.sun.xyz; let sc = g.sun_c.rgb;
    let alb = sand_albedo(s, (z.tone - .5) * 2., z.kind);
    let nl = dot(n, sun); let dry = exp(-max(s - .05, 0.) * 26.); let damp = 1. - dry; let w = .10 + .10 * dry; let dif = max((nl + w) / (1. + w), 0.);
    // dry grains scatter back towards the light and soften the terminator
    let retro = 1. + .18 * dry * pow(max(dot(v, sun), 0.), 3.);
    var c = alb * (sc * sh * dif * retro / PI + ambient(n, ao));
    let h = normalize(v + sun); let nv = max(dot(n, v), 0.); let fr = pow(1. - nv, 5.);
    // every damp grain wears a skin of water: a broad, dark, graphite sheen made of tiny separate lights
    let sheen = damp * (1. - .5 * film); let mid = normalize(mix(gn, n, .55)); let nh = max(dot(mid, h), 0.); let lit = ss(-.05, .25, dot(gn, sun)) * sh;
    c += sc * lit * ggx(nh, .50) * (.0042 + .16 * fr) * sheen;
    let r = reflect(-v, z.facet); c += mix(g.hor_c.rgb, g.sky_c.rgb, clamp(r.y * 1.3, 0., 1.)) * step(0., r.y) * (.020 + .22 * pow(1. - max(dot(z.facet, v), 0.), 4.)) * sheen * ao * (.35 + z.glint * 2.6 * (1. - film));
    let k = max(dot(z.facet, h), 0.); c += sc * lit * z.glint * (1. - .75 * film) * (ss(.9925, .9990, k) * mix(.30, 1.15, damp) + ss(.955, .995, k) * .10 * damp);
    if (film > 0.) { let fnn = normalize(mix(gn, n, .30)); let f = (.025 + .975 * pow(1. - max(dot(fnn, v), 0.), 5.)) * film; c = c * (1. - f) + sky_full(reflect(-v, fnn), 1.5) * f * ao + sc * sh * ggx(max(dot(fnn, h), 0.), .15) * .05 * film; }
    return c;
}
fn shade_mat(p: vec3f, n: vec3f, alb: vec3f, ao: f32, sh: f32, rough0: f32, sheen: f32, wet: f32) -> vec3f {
    let v = normalize(g.cam.xyz - p); let sc = g.sun_c.rgb; let nl = max(dot(n, g.sun.xyz), 0.); var c = alb * (sc * sh * nl / PI + ambient(n, ao));
    let fr = pow(1. - max(dot(n, v), 0.), 4.); let rough = mix(rough0, .16, wet);
    c += sc * sh * nl * ggx(max(dot(n, normalize(v + g.sun.xyz)), 0.), rough) * (.035 + .5 * fr * (1. - rough));
    c += (g.sky_c.rgb * .5 + sc * sh * .12) * alb * fr * sheen * ao;
    return c + sky_color(reflect(-v, n)) * (.03 + fr) * (1. - rough) * ao * .55;
}
fn moisture_view(s: f32, n: vec3f, sh: f32, ao: f32) -> vec3f {
    let k = select(mix(vec3f(.25, .65, .55), vec3f(.05, .15, .65), s * 2. - 1.), mix(vec3f(.95, .75, .35), vec3f(.25, .65, .55), s * 2.), s < .5);
    return k * (.35 + .65 * max(dot(n, g.sun.xyz), 0.) * sh + .25 * ao) * 1.5;
}
