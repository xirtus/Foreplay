struct Pt { @location(0) a: vec4f, @location(1) b: vec4f }
fn corner(i: u32) -> vec2f { let q = i % 6u; return vec2f(select(-1., 1., q == 1u || q == 2u || q == 4u), select(-1., 1., q == 2u || q == 4u || q == 5u)); }
const FRAG = vec2f(3., 7.);

// loose grains and drops: little lit spheres. mode: 0 sand, 1 clusters of flowing sand, 2 water
struct GrainV { @builtin(position) pos: vec4f, @location(0) u: vec2f, @location(1) c: vec3f, @location(2) a: vec3f, @location(3) w: vec3f, @location(4) r: f32 }
fn grain(q: Pt, i: u32, id0: u32, mode: i32) -> GrainV {
    var p = q.a.xyz; var r = q.a.w; var id = f32(id0); let u = corner(i);
    if (mode == 1) { let h = h33(vec3f(id, f32(i / 6u), 3.)); p += (h - .5) * 2.3 * r; r *= mix(.13, .42, h.x * h.x); id += h.y * 77.; }
    var v = g.view * vec4f(p, 1.); let px = g.dial.x * r / max(-v.z, .05); r *= max(1., .55 / max(px, 1e-3));
    let s = (g.view * vec4f(q.b.xyz, 0.)).xy; let l = length(s); var d = vec2f(1., 0.); if (l > 1e-3) { d = s / l; }
    var st = 1.; if (mode == 0) { st += clamp(l * .0032 / max(r, .002), 0., 1.4); } else if (mode == 2) { st += clamp(l * .0075 / max(r, .002), 0., 2.8); }
    let o = (d * u.x * st + vec2f(-d.y, d.x) * u.y) * r; v = vec4f(v.xy + o, v.zw);
    var sh = sun_shadow(p, g.sun.xyz, FRAG); let amb = mix(g.hor_c.rgb, g.sky_c.rgb, .5);
    if (max(abs(p.x), abs(p.z)) < 12.7) { sh *= ss(-.02, .03, p.y + g.sun.y * .08 - textureLoad(height_t, vec2i((p.xz + g.sun.xz * .08 + 12.8) * 80.), 0).r); }
    var a = vec3f(.55, .62, .64); if (mode != 2) { a = mix(SDRY, SWET, 1. - exp(-max(clamp(q.b.w, 0., 1.) - .05, 0.) * 26.)) * (.8 + .4 * h11(id)); }
    var c = mix(g.bounce_c.rgb, amb, .42) * 1.35 + g.sun_c.rgb * .035; if (mode == 2) { c = mix(g.bounce_c.rgb, amb, .6) * .85; }
    return GrainV(g.proj * v, u, a * g.sun_c.rgb * sh / PI, a * c, p, r);
}
@vertex fn vs_grain(p: Pt, @builtin(vertex_index) i: u32, @builtin(instance_index) id: u32) -> GrainV { return grain(p, i, id, 0); }
@vertex fn vs_flow(p: Pt, @builtin(vertex_index) i: u32, @builtin(instance_index) id: u32) -> GrainV { return grain(p, i, id, 1); }
@vertex fn vs_drop(p: Pt, @builtin(vertex_index) i: u32, @builtin(instance_index) id: u32) -> GrainV { return grain(p, i, id, 2); }
fn ball(v: GrainV, water: bool) -> vec4f {
    let r = dot(v.u, v.u); var e = 1.05; if (!water) { e = 1. + .30 * vn3(vec3f(v.u * 2.2, v.r * 9000.)); } if (r > e * e * .92) { discard; }
    let n = vec3f(v.u, sqrt(max(1. - min(r, 1.), 0.))); let sv = (g.view * vec4f(g.sun.xyz, 0.)).xyz; let l = max((dot(n, sv) + .3) / 1.3, 0.); let up = (g.view * vec4f(0., 1., 0., 0.)).xyz;
    var c = v.c * l + v.a * (.62 + .5 * dot(n, up));
    if (water) { c = mix(g.hor_c.rgb * .55, v.c * .7 + v.a * 1.2, .5) + g.sun_c.rgb * pow(max(reflect(-sv, n).z, 0.), 24.) * .5 + g.hor_c.rgb * .35 * pow(1. - n.z, 2.); }
    let d = v.w - g.cam.xyz; let dd = length(d); return vec4f(mix(c, mix(g.fog_c.rgb, sky_color(d / dd), .55), 1. - exp(-dd * g.sun_c.w)), 1.);
}
@fragment fn fs_grain(v: GrainV) -> @location(0) vec4f { return ball(v, false); }
@fragment fn fs_drop(v: GrainV) -> @location(0) vec4f { return ball(v, true); }

// spray: soft Gaussians, stretched along their motion
struct MistV { @builtin(position) pos: vec4f, @location(0) u: vec2f, @location(1) c: vec4f, @location(2) z: f32 }
@vertex fn vs_mist(p: Pt, @builtin(vertex_index) i: u32) -> MistV {
    let u = corner(i); var v = g.view * vec4f(p.a.xyz, 1.); let s = (g.view * vec4f(p.b.xyz, 0.)).xy; let l = length(s); var d = vec2f(1., 0.); if (l > 1e-3) { d = s / l; }
    let st = 1. + min(l * .16, 1.6); v = vec4f(v.xy + (d * u.x * st + vec2f(-d.y, d.x) * u.y) * p.a.w * 1.5, v.zw); let z = -v.z;
    let sh = sun_shadow(p.a.xyz, g.sun.xyz, FRAG); let k = max(dot(-normalize(g.cam.xyz - p.a.xyz), g.sun.xyz), 0.);
    return MistV(g.proj * v, u, vec4f(g.sun_c.rgb * sh * (.30 + 1.5 * pow(k, 5.)) * .27 + mix(g.hor_c.rgb, g.sky_c.rgb, .55) * 1.1, p.b.w * .15 * ss(.15, .9, z)), z);
}
@fragment fn fs_mist(v: MistV) -> @location(0) vec4f {
    let r = dot(v.u, v.u); if (r > 1.) { discard; } let d = textureLoad(dist_t, vec2i(v.pos.xy) * 2, 0).r;
    let a = v.c.a * (exp(-3.2 * r) - .041) * 1.04 * clamp((d - v.z) * 5., 0., 1.) * (.72 + .45 * vn3(vec3f(v.u * 2.3, v.c.a * 40.))); return vec4f(v.c.rgb * a, a);
}
