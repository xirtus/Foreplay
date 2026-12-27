struct Pt { @location(0) a: vec4f, @location(1) b: vec4f }
fn corner(i: u32) -> vec2f { let q = i % 6u; return vec2f(select(-1., 1., q == 1u || q == 2u || q == 4u), select(-1., 1., q == 2u || q == 4u || q == 5u)); }

// opaque grains: little lit spheres
struct GrainV { @builtin(position) pos: vec4f, @location(0) u: vec2f, @location(1) c: vec3f, @location(2) w: vec3f, @location(3) r: f32 }
fn grain(q: vec3f, r0: f32, id: f32, vel0: vec3f, u: vec2f, streak: f32) -> GrainV {
    var r = r0; var v = g.view * vec4f(q, 1.); let px = g.tex.z * r / max(-v.z, .05); r *= max(1., .55 / max(px, 1e-3)); // never thinner than half a pixel
    let s = (g.view * vec4f(vel0, 0.)).xy; let l = length(s); var d = vec2f(1., 0.); if (l > 1e-3) { d = s / l; }
    let st = 1. + clamp(l * .0075 / max(r, .002), 0., 2.4 / sqrt(g.ground.w)) * streak; let o = (d * u.x * st + vec2f(-d.y, d.x) * u.y) * r; v = vec4f(v.xy + o, v.zw);
    var sh = sun_shadow(q, g.sun.xyz, vec2f(3., 7.)); if (on_square(q, .08)) { sh *= ss(-.02, .03, q.y + g.sun.y * .10 - height(q.xz + g.sun.xz * .10)); }
    let amb = mix(g.hor_c.rgb, g.sky_c.rgb, .5); let c = vec3f(.93, .95, .97) * (g.sun_c.rgb * sh * .27 + amb * .75 + lamps(q, vec3f(0., 1., 0.), 1.) / PI) * (.88 + .2 * h11(id));
    return GrainV(g.proj * v, u, c, q, r);
}
@vertex fn vs_grain(p: Pt, @builtin(vertex_index) i: u32, @builtin(instance_index) id: u32) -> GrainV {
    // where finer grains are drawn no smaller than half a pixel, only as many as cover the same share of the picture
    let d = max(-(g.view * vec4f(p.a.xyz, 1.)).z, .05); let px = g.tex.z * p.a.w / d / .55; var r = p.a.w;
    if (px < 1. && h11(f32(id) + .5) > max(px * px, 1. / g.ground.w)) { r = 0.; }
    var o = grain(p.a.xyz, max(r, 1e-6), f32(id), p.b.xyz, corner(i), 1.); if (r == 0.) { o.pos = vec4f(0., 0., 2., 1.); } return o;
}
// flowing snow: each material point draws a small cluster of unequal grains around itself
@vertex fn vs_flow(p: Pt, @builtin(vertex_index) i: u32, @builtin(instance_index) id: u32) -> GrainV {
    let h = h33(vec3f(f32(id), f32(i / 6u), 3.)); let r = p.a.w;
    return grain(p.a.xyz + (h - .5) * 2.1 * r, r * mix(.16, .62, h.z * h.z) * mix(.75, 1.15, clamp(p.b.w, 0., 1.2)), f32(id), p.b.xyz, corner(i), 0.);
}
@fragment fn fs_grain(v: GrainV) -> @location(0) vec4f {
    let r = dot(v.u, v.u); let e = 1. + .30 * vn3(vec3f(v.u * 2.2, v.r * 9000.)); if (r > e * e * .92) { discard; }
    let l = dot(vec3f(v.u, sqrt(max(1. - min(r, 1.), 0.))), (g.view * vec4f(g.sun.xyz, 0.)).xyz) * .5 + .5; let d = v.w - g.cam.xyz; let dd = length(d);
    return vec4f(mix(v.c * mix(vec3f(.62, .72, .88), vec3f(1.16, 1.14, 1.1), l), mix(g.fog_c.rgb, sky_color(d / dd), .55), 1. - exp(-dd * g.sun_c.w)), 1.);
}

// powder in the air: soft Gaussians, stretched along their motion
struct MistV { @builtin(position) pos: vec4f, @location(0) u: vec2f, @location(1) c: vec4f, @location(2) z: f32 }
@vertex fn vs_mist(p: Pt, @builtin(vertex_index) i: u32) -> MistV {
    let u = corner(i); var v = g.view * vec4f(p.a.xyz, 1.); let s = (g.view * vec4f(p.b.xyz, 0.)).xy; let l = length(s); var d = vec2f(1., 0.); if (l > 1e-3) { d = s / l; }
    let st = 1. + min(l * .16, 1.6); v = vec4f(v.xy + (d * u.x * st + vec2f(-d.y, d.x) * u.y) * p.a.w * 1.5, v.zw);
    let sh = sun_shadow(p.a.xyz, g.sun.xyz, vec2f(3., 7.)); let gl = max(dot(-normalize(g.cam.xyz - p.a.xyz), g.sun.xyz), 0.); let ph = .30 + 1.5 * pow(gl, 5.);
    let out = select(1., 0., in_cab(p.a.xyz));
    return MistV(g.proj * v, u, vec4f(g.sun_c.rgb * sh * ph * .27 + mix(g.hor_c.rgb, g.sky_c.rgb, .55) * 1.35, out * p.b.w * .17 * ss(.15, .9, -v.z)), -v.z);
}
@fragment fn fs_mist(v: MistV) -> @location(0) vec4f {
    let r = dot(v.u, v.u); if (r > 1.) { discard; } let d = textureLoad(depth_t, vec2i(v.pos.xy) * 2, 0).r;
    let a = v.c.a * (exp(-3.2 * r) - .041) * 1.04 * clamp((d - v.z) * 5., 0., 1.) * (.72 + .45 * vn3(vec3f(v.u * 2.3, v.c.a * 40.))); return vec4f(v.c.rgb * a, a);
}

// falling crystals, six habits cut from distance functions
struct FlakeV { @builtin(position) pos: vec4f, @location(0) u: vec2f, @location(1) @interpolate(flat) k: f32, @location(2) f: f32, @location(3) l: f32 }
@vertex fn vs_flake(p: Pt, @builtin(vertex_index) i: u32) -> FlakeV {
    let s = p.a.w; let t = g.cam.w; let bx = vec3f(18., 11., 18.); let c = corner(i); var q = p.a.xyz * bx + g.flake_wind.xyz * vec3f(1., 0., 1.); q.y -= t * (.55 + .75 * fract(s * 13.)) * g.flake_wind.w;
    q.x += .22 * sin(t * (1.1 + fract(s * 7.)) + s * 40.); q.z += .22 * sin(t * (1.7 + fract(s * 5.)) + s * 70.) * cos(t * .8 + s * 9.); q = mod3(q - g.cam.xyz + bx * .5, bx) - bx * .5 + g.cam.xyz;
    let w = q - g.wake.xyz; q += normalize(w + 1e-3) * g.wake.w * exp(-dot(w, w) * 1.6); let d = length(q - g.cam.xyz); let r = (.0035 + .0045 * fract(s * 31.)) * (1. + ss(2., 12., d) * 1.6);
    let a = normalize(vec3f(sin(t * 1.3 + s * 50.), cos(t * .9 + s * 20.), sin(t * 1.1 + s * 90.))); let x = normalize(cross(a, vec3f(.3, 1., .2))); let b = cross(a, x);
    return FlakeV(g.vp * vec4f(q + (x * c.x + b * c.y) * r, 1.), c, floor(fract(s * 97.) * 6.), ss(.25, .7, d) * ss(9., 6., d), .6 + 2.4 * pow(abs(dot(a, normalize(normalize(g.cam.xyz - q) + g.sun.xyz))), 24.));
}
fn seg(p: vec2f, a: vec2f, b: vec2f, w: f32) -> f32 { let q = p - a; let e = b - a; return length(q - e * clamp(dot(q, e) / dot(e, e), 0., 1.)) - w; }
fn fold(p: vec2f, n: f32) -> vec2f { let s = 6.2831853 / n; let t = atan2(p.y, p.x) + s * .5; let a = abs(t - s * floor(t / s) - s * .5); return length(p) * vec2f(cos(a), sin(a)); }
fn hexd(q: vec2f, r: f32) -> f32 { let p = abs(q); return max(p.x * .866 + p.y * .5, p.y) - r; }
fn crystal(p: vec2f, k: f32) -> f32 {
    var d: f32;
    if (k < .5) { let q = fold(p, 6.); d = seg(q, vec2f(0.), vec2f(.95, 0.), .035); for (var i = 1; i < 5; i++) { let x = .2 * f32(i) - .02; d = min(d, seg(q, vec2f(x, 0.), vec2f(x + .24 * (1.1 - x), .36 * (1.1 - x)), .028)); } d = min(d, abs(hexd(p, .17)) - .025); }
    else if (k < 1.5) { let q = fold(p, 6.); d = max(seg(q, vec2f(.1, 0.), vec2f(.72, 0.), .24), q.x - .86); d = max(d, -(abs(q.y) - .018) * step(q.x, .7)); }
    else if (k < 2.5) { d = hexd(p, .72); d = max(d, -(abs(hexd(p, .5)) - .02)); d = max(d, -(abs(hexd(p, .25)) - .018)); }
    else if (k < 3.5) { let q = abs(p); d = max(q.x - .26, q.y - .85); d = max(d, -max(q.x - .12 * ss(.05, .85, q.y), .18 - q.y)); }
    else if (k < 4.5) { let q = abs(p); d = max(q.x - .16, q.y - .6); d = min(d, max(q.x - .62, abs(q.y - .62) - .075)); }
    else { let q = fold(p, 12.); d = seg(q, vec2f(0.), vec2f(.93, 0.), .026); for (var i = 2; i < 5; i++) { let x = .2 * f32(i); d = min(d, seg(q, vec2f(x, 0.), vec2f(x + .13, .15), .02)); } }
    return d;
}
@fragment fn fs_flake(v: FlakeV) -> @location(0) vec4f {
    let d = crystal(v.u, v.k); let w = fwidth(d); let blur = ss(.35, .9, w * 2.);
    let a = mix(ss(w, -w, d), exp(-dot(v.u, v.u) * 3.), blur) * v.f * mix(.9, .55, blur); if (a < .01) { discard; }
    return vec4f((g.sun_c.rgb * .16 + mix(g.hor_c.rgb, g.sky_c.rgb, .4)) * v.l * a, a);
}
