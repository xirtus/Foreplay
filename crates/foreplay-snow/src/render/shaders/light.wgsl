@group(1) @binding(0) var sh_near: texture_depth_2d;
@group(1) @binding(1) var sh_far: texture_depth_2d;
@group(1) @binding(2) var cmp_s: sampler_comparison;
@group(1) @binding(3) var scene_t: texture_2d<f32>;
@group(1) @binding(4) var depth_t: texture_2d<f32>; // distance along the view axis, metres

// x: light, y: how far inside this map the point lies. rad: softness as a share of the map
fn shadow_map(t: texture_depth_2d, mt: mat4x4f, p: vec3f, rad: f32, rot: f32, bias: f32) -> vec2f {
    let q = mt * vec4f(p, 1.); let c = vec2f(q.x * .5 + .5, .5 - q.y * .5); let e = min(c, 1. - c);
    let inside = ss(0., .05, min(e.x, e.y)) * step(q.z, 1.); if (inside <= 0.) { return vec2f(1., 0.); }
    var s = 0.; var a = rot * 6.2831; let n = i32(g.tex.w);
    for (var i = 0; i < n; i++) { let r = sqrt((f32(i) + .5) / f32(n)) * rad; a += 2.39996; s += textureSampleCompareLevel(t, cmp_s, c + vec2f(cos(a), sin(a)) * r, q.z - bias); }
    return vec2f(s / f32(n), inside);
}
fn sun_shadow(p: vec3f, n: vec3f, frag: vec2f) -> f32 {
    let rot = h21(frag); let off = .6 + 1.8 * (1. - max(dot(n, g.sun.xyz), 0.));
    let a = shadow_map(sh_near, g.sh_n, p + n * .0035 * off, 2.4 / 2048., rot, .0009); if (a.y >= 1.) { return a.x; }
    return mix(shadow_map(sh_far, g.sh_f, p + n * .02 * off, 2.2 / 3072., rot, .0006).x, a.x, a.y);
}
fn ggx(nh: f32, r: f32) -> f32 { let a = r * r * r * r; let d = nh * nh * (a - 1.) + 1.; return a / (PI * d * d + 1e-6); }

// Sparse mirror-like facets on a world grid. Two scales; each fades before it turns to noise.
fn glints(p: vec3f, n: vec3f, v: vec3f, dist: f32, amt: f32) -> f32 {
    let h = normalize(v + g.sun.xyz); var s = 0.;
    for (var k = 0; k < 2; k++) {
        let near = k == 0; let cell = select(.017, .0042, near); let far = select(11., 2.2, near);
        let w = ss(far, far * .35, dist) * ss(select(.9, .05, near), select(2.4, .35, near), dist); if (w <= 0.) { continue; }
        let c = floor(p / cell); let q = normalize(n * .75 + (h33(c + f32(k) * 17.) - .5) * 1.9);
        let f = fract(p / cell) - .5; let disc = ss(.5, .1, length(f - (h33(c + 3.) - .5) * .5));
        s += w * disc * pow(max(dot(q, h), 0.), select(260., 320., near)) * step(.62, h31(c + 7.));
    }
    return s * amt;
}
fn lamps(p: vec3f, n: vec3f, wrap: f32) -> vec3f {
    var c = vec3f(0.);
    for (var i = 0; i < 3; i++) {
        let l = g.lamp[i]; if (l.w <= 0.) { continue; } let d = l.xyz - p; let l2 = dot(d, d);
        c += g.lamp_c[i].rgb * l.w / (l2 + .12) * ss(12., 6., sqrt(l2)) * max((dot(n, d / sqrt(l2)) + wrap) / (1. + wrap), 0.);
    }
    return c;
}
fn fogged(c: vec3f, p: vec3f) -> vec3f {
    let d = p - g.cam.xyz; let l = length(d); let f = 1. - exp(-l * g.sun_c.w * (1. + .6 * exp(-max(p.y, 0.) * .3)));
    var lit = c;
    // Attenuate only the submerged segment of the ray. Surface normals use
    // world-space flow so the crests agree on terrain, clothes and skin.
    if (g.tex.y > .5 && p.y < g.tex.x && g.cam.y > g.tex.x) {
        let eye = -d / l;
        let depth = (g.tex.x - p.y) / max(.001, eye.y);
        let xz = p.xz + eye.xz * depth;
        let t = g.cam.w;
        let flow = vnd(vec3f(xz * vec2f(2.1, 4.6), t * .42));
        let fine = vnd(vec3f(xz * vec2f(7.1, 12.8) + flow.yz * .3, t));
        let slope = flow.yz * .052 + fine.yz * .028;
        let n = normalize(vec3f(slope.x, 1., slope.y));
        let reflected = reflect(-eye,n);
        let fresnel = .02 + .98 * pow(1. - clamp(dot(n,eye),0.,1.),5.);
        let scatter = g.sky_c.rgb * vec3f(.13,.47,.43) + g.sun_c.rgb * .009;
        let through = mix(scatter, c, exp(-depth * vec3f(2.3,1.17,.84)));
        let glint = pow(max(dot(reflected,g.sun.xyz),0.),240.);
        lit = mix(through, sky_color(reflected), fresnel) + g.sun_c.rgb * glint * .26;
    }
    return mix(lit, mix(g.fog_c.rgb, sky_color(d / l), .55), clamp(f, 0., 1.));
}
// dens: 0 fresh powder .. 1 ice. thin: 0 solid .. 1 translucent crumb. ao: how much sky it sees.
var<private> soak: f32 = 0.; // water in the snow being shaded, 0..1; set before shade_snow
fn shade_snow(p: vec3f, n: vec3f, gn: vec3f, ao: f32, sh: f32, dens: f32, thin: f32, glint: f32) -> vec3f {
    let e = g.cam.xyz - p; let dist = length(e); let v = e / dist; let sun = g.sun.xyz; let wet = max(g.sun.w, soak); let nl = dot(n, sun);
    // light that enters the pack leaves again a few millimetres away, a little bluer
    let w = .22 + .35 * thin; let dif = max((nl + w) / (1. + w), 0.); let term = mix(vec3f(1.), vec3f(.80, .92, 1.12), ss(.45, -.1, nl));
    let back = pow(max(dot(-v, sun), 0.), 3.) * (.10 + .55 * thin) * max(1. - abs(nl), 0.);
    var alb = mix(vec3f(.93, .945, .965), vec3f(.70, .80, .90), ss(.32, .85, dens) * .75); alb = mix(alb, alb * vec3f(.80, .86, .93), wet * .8);
    // slush: the pores are full, light goes in and comes back grey and blue
    alb = mix(alb, vec3f(.21, .29, .35), ss(.36, .72, soak) * .85);
    // sky light in a hollow bounces off snow many times: red dies first
    let aoc = pow(vec3f(clamp(ao, .02, 1.)), vec3f(1.35, 1.02, .70));
    let amb = mix(g.bounce_c.rgb, mix(g.hor_c.rgb, g.sky_c.rgb, .62), n.y * .5 + .5) * aoc; let sc = g.sun_c.rgb;
    var c = alb * (sc * sh * (dif * term / PI + back * vec3f(.7, .9, 1.1) * .3) + amb + lamps(p, n, .4) / PI);
    let nh = max(dot(n, normalize(v + sun)), 0.); let fr = pow(1. - max(dot(n, v), 0.), 5.); let r = mix(mix(.62, .30, ss(.4, .9, dens)), .16, wet);
    c += sc * sh * max(nl, 0.) * ggx(nh, r) * (.02 + .4 * fr) * .6;
    c += sky_color(reflect(-v, n)) * fr * ao * mix(.05, .35, max(wet, ss(.5, .9, dens)));
    return c + sc * sh * glints(p, gn, v, dist, glint * (1. - wet * .6)) * 2.6;
}
// crumbs at centimetres, grains at millimetres. Returns a bent normal.
fn snow_relief(q: vec3f, n: vec3f, dist: f32, crumb: f32, grain: f32) -> vec3f {
    var s = vec3f(0.);
    let a = ss(9., 2., dist) * crumb; if (a > 0.) { s += vnd(q * 85.).yzw * .17 * a + vnd(q * 190. + 3.).yzw * .13 * a; }
    let b = ss(2.6, .5, dist) * grain; if (b > 0.) { s += vnd(q * 620.).yzw * .17 * b; }
    let c = ss(.75, .2, dist) * grain; if (c > 0.) { s += vnd(q * 1500. + 9.).yzw * .15 * c; }
    return normalize(n - (s - n * dot(s, n)));
}
fn shade_cloth(p: vec3f, n: vec3f, alb: vec3f, ao: f32, sh: f32, rough: f32, sheen: f32) -> vec3f {
    let v = normalize(g.cam.xyz - p); let nl = max(dot(n, g.sun.xyz), 0.); let sc = g.sun_c.rgb;
    let amb = mix(g.bounce_c.rgb * .9, mix(g.hor_c.rgb, g.sky_c.rgb, .6), n.y * .5 + .5) * ao;
    var c = alb * (sc * sh * nl / PI + amb + lamps(p, n, .1) / PI); let fr = pow(1. - max(dot(n, v), 0.), 4.);
    c += sc * sh * nl * ggx(max(dot(n, normalize(v + g.sun.xyz)), 0.), rough) * (.035 + .5 * fr * (1. - rough));
    c += (g.sky_c.rgb * .5 + sc * sh * .12) * alb * fr * sheen * ao;
    return c + sky_color(reflect(-v, n)) * fr * (1. - rough) * ao * .5;
}
