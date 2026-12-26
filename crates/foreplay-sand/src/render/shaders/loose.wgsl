struct Pt { @location(0) a: vec4f, @location(1) b: vec4f }
fn corner(i: u32) -> vec2f { let q = i % 6u; return vec2f(select(-1., 1., q == 1u || q == 2u || q == 4u), select(-1., 1., q == 2u || q == 4u || q == 5u)); }
const FRAG = vec2f(3., 7.);

// Loose and flowing sand: every simulated piece comes as many small grains (iguazu's Grist). Each is a
// little ball, lit as the same sand the ground is made of, leaning the way the heap faces.
struct GrainV { @builtin(position) pos: vec4f, @location(0) u: vec2f, @location(1) p: vec3f, @location(2) n: vec3f, @location(3) k: vec4f, @location(4) @interpolate(flat) t: vec2f }
@vertex fn vs_grain(q: GristIn, @builtin(vertex_index) i: u32) -> GrainV {
    let a = grist_read(q); let u = corner(i); let r = a.radius; var v = g.view * vec4f(a.at, 1.);
    // a shutter open for a three hundredth of a second draws what flies alone out along its way
    let s = (g.view * vec4f(a.velocity, 0.)).xy; let l = length(s); var d = vec2f(1., 0.); if (l > 1e-3) { d = s / l; }
    let st = 1. + clamp(l * .0032 / max(r, 1e-4), 0., 3.) * (1. - a.heaped); v = vec4f(v.xy + (d * u.x * st + vec2f(-d.y, d.x) * u.y) * r, v.zw);
    var sh = sun_shadow(a.at, mix(g.sun.xyz, a.normal, a.heaped), a.tone * vec2f(61., 17.));
    var n = a.normal * a.heaped; var open = a.open;
    if (max(abs(a.at.x), abs(a.at.z)) < 12.7) {
        sh *= ss(-.02, .03, a.at.y + g.sun.y * .08 - textureLoad(height_t, vec2i((a.at.xz + g.sun.xz * .08 + 12.8) * 80.), 0).r);
        // what lies on the ground faces the way the ground does and is one with it
        let c = vec2i((a.at.xz + 12.8) * 80.); let h = textureLoad(height_t, c, 0).r; let on = ss(.035, .008, a.at.y - h);
        if (on > 0.) {
            let e = vec2f(textureLoad(height_t, c + vec2i(2, 0), 0).r - textureLoad(height_t, c - vec2i(2, 0), 0).r, textureLoad(height_t, c + vec2i(0, 2), 0).r - textureLoad(height_t, c - vec2i(0, 2), 0).r) * 20.;
            n = mix(n, normalize(vec3f(-e.x, 1., -e.y)), on); open = mix(open, 1., on * .8);
        }
    }
    return GrainV(g.proj * v, u, a.at, n, vec4f(a.wet, sh, open, 0.), vec2f(a.tone, r));
}
@fragment fn fs_grain(v: GrainV) -> @location(0) vec4f {
    let h = pcg(vec3u(bitcast<u32>(v.t.x), 5u, 9u)); let e = vec3f(h >> vec3u(12u)) / 1048576.;
    // no two have the same outline
    let a = atan2(v.u.y, v.u.x); let rim = .90 + .07 * sin(a * 2. + e.x * 6.28) + .05 * sin(a * 3. + e.y * 6.28); let r = length(v.u) / rim; if (r > 1.) { discard; }
    // drawn larger than real sand, a grain stands for several and differs less from the next
    let one = pow(clamp(.00042 / v.t.y, 0., 1.), .55) * mix(.55, 1., ss(.6, 2.5, g.dial.x * v.t.y / distance(v.p, g.cam.xyz)));
    let to = mat3x3f(g.view[0].xyz, g.view[1].xyz, g.view[2].xyz); let b = vec3f(v.u, sqrt(1. - r * r) + .15) * to; let n = normalize(normalize(b) * mix(.25, 1., one) + v.n * 1.6);
    let z = Grain(n, mix(.5, e.x, one), mix(.5, e.y, one), 0., normalize(n + (e - .5) * 1.5), .07 + 1.2 * pow(e.z, 6.) * one);
    return vec4f(fogged(shade_sand(v.p, n, v.k.x, v.k.z, v.k.y, 0., z), v.p), 1.);
}
// the shadow of a piece as a disc, half its width behind it, so that it does not shade its own grains.
// One that comes apart in the air lets more and more light through
@vertex fn vs_clump(@location(0) a: vec4f, @location(1) spread: f32, @builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    let k = array<u32, 12>(0u, 1u, 2u, 0u, 2u, 3u, 0u, 3u, 4u, 0u, 4u, 5u)[i]; let t = f32(k) * PI / 3.;
    let x = normalize(cross(g.sun.xyz, vec3f(.31, .2, .93))); let y = cross(g.sun.xyz, x);
    return g.vp * vec4f(a.xyz + ((x * cos(t) + y * sin(t)) * .60 / spread - g.sun.xyz * .5) * a.w, 1.);
}

// drops: little balls of water
struct DropV { @builtin(position) pos: vec4f, @location(0) u: vec2f, @location(1) c: vec3f, @location(2) a: vec3f, @location(3) w: vec3f }
@vertex fn vs_drop(q: Pt, @builtin(vertex_index) i: u32) -> DropV {
    let p = q.a.xyz; var r = q.a.w; let u = corner(i);
    var v = g.view * vec4f(p, 1.); let px = g.dial.x * r / max(-v.z, .05); r *= max(1., .55 / max(px, 1e-3));
    let s = (g.view * vec4f(q.b.xyz, 0.)).xy; let l = length(s); var d = vec2f(1., 0.); if (l > 1e-3) { d = s / l; }
    let st = 1. + clamp(l * .0075 / max(r, .002), 0., 2.8); v = vec4f(v.xy + (d * u.x * st + vec2f(-d.y, d.x) * u.y) * r, v.zw);
    var sh = sun_shadow(p, g.sun.xyz, FRAG); let amb = mix(g.hor_c.rgb, g.sky_c.rgb, .5);
    if (max(abs(p.x), abs(p.z)) < 12.7) { sh *= ss(-.02, .03, p.y + g.sun.y * .08 - textureLoad(height_t, vec2i((p.xz + g.sun.xz * .08 + 12.8) * 80.), 0).r); }
    let a = vec3f(.55, .62, .64); return DropV(g.proj * v, u, a * g.sun_c.rgb * sh / PI, a * mix(g.bounce_c.rgb, amb, .6) * .85, p);
}
@fragment fn fs_drop(v: DropV) -> @location(0) vec4f {
    let r = dot(v.u, v.u); if (r > 1.05 * 1.05 * .92) { discard; }
    let n = vec3f(v.u, sqrt(max(1. - min(r, 1.), 0.))); let sv = (g.view * vec4f(g.sun.xyz, 0.)).xyz;
    let c = mix(g.hor_c.rgb * .55, v.c * .7 + v.a * 1.2, .5) + g.sun_c.rgb * pow(max(reflect(-sv, n).z, 0.), 24.) * .5 + g.hor_c.rgb * .35 * pow(1. - n.z, 2.);
    let d = v.w - g.cam.xyz; let dd = length(d); return vec4f(mix(c, mix(g.fog_c.rgb, sky_color(d / dd), .55), 1. - exp(-dd * g.sun_c.w)), 1.);
}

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
