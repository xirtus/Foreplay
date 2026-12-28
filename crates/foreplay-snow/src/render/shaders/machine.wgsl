// A machine out in the snow: lacquer, metal, rubber and glass that mirror sky and snow, with snow
// lying and spattered on them. Finishes are numbered as in `foreplay_crumple::kit::Finish::ALL`.
struct Finish { alb: vec3f, ro: f32, metal: f32, coat: f32, glow: vec3f }
fn finish(k: i32) -> Finish {
    var f = Finish(vec3f(.03), .6, 0., 0., vec3f(0.));
    switch k {
        case 0 { f.alb = m.col.rgb; f.ro = .5; f.coat = 1.; }
        case 1 { f.alb = m.col2.rgb; f.ro = .5; f.coat = 1.; }
        case 2 { f.alb = m.snow.rgb; f.ro = .5; f.coat = .7; }
        case 3, 4 { f.alb = vec3f(.045, .047, .052); f.ro = .55; }
        case 5 { f.alb = vec3f(.022); f.ro = .7; }
        case 6, 19 { f.alb = vec3f(.80, .81, .82); f.ro = .10; f.metal = 1.; }
        case 7 { f.alb = vec3f(.52, .53, .54); f.ro = .36; f.metal = 1.; }
        case 8 { f.alb = vec3f(.035, .036, .04); f.ro = .5; f.metal = .3; }
        case 9 { f.alb = vec3f(.66, .67, .69); f.ro = .38; f.metal = 1.; }
        case 10 { f.alb = vec3f(.58, .60, .62); f.ro = .42; f.metal = .6; f.coat = .6; }
        case 11, 38 { f.alb = vec3f(.62, .61, .59); f.ro = .30; f.metal = 1.; }
        case 12, 13 { f.alb = vec3f(.70, .40, .26); f.ro = .32; f.metal = 1.; }
        case 20 { f.alb = vec3f(.48, .012, .01); f.ro = .4; f.coat = .6; }
        case 21 { f.alb = vec3f(.75, .24, .01); f.ro = .4; }
        case 26, 28 { f.alb = vec3f(.018, .018, .02); f.ro = .72; }
        case 27 { f.alb = vec3f(.78); f.ro = .5; }
        case 29 { f.alb = vec3f(.022, .022, .024); f.ro = .46; }
        case 34 { f.alb = vec3f(.34, .34, .35); f.ro = .95; }
        case 35 { f.alb = vec3f(.045, .047, .052); f.ro = .5; }
        case 36 { f.alb = vec3f(.01); f.ro = .3; }
        case 39 { f.alb = vec3f(.42, .34, .27); f.ro = .34; f.metal = 1.; }
        case 40 { f.alb = vec3f(.012, .155, .19); f.ro = .95; }
        case 41 { f.alb = vec3f(.016, .085, .105); f.ro = .62; }
        case 42 { f.alb = vec3f(.085, .09, .10); f.ro = .6; }
        case 43 { f.glow = vec3f(.25, .9, 2.2); }
        case 44 { f.alb = vec3f(.8, .3, .01); f.glow = vec3f(1.5, .55, .04); }
        case 45 { f.glow = vec3f(2., .08, .05); }
        case 46 { f.glow = vec3f(.2, 1.8, .45); }
        case 47 { f.alb = vec3f(.7); f.ro = .2; f.glow = vec3f(7.5, 7.2, 6.6) * m.snow.w; }
        default {}
    }
    return f;
}
// light on level snow in the open
fn snow_light() -> vec3f { return .86 * (g.sun_c.rgb * max(g.sun.y, 0.) / PI + mix(g.hor_c.rgb, g.sky_c.rgb, .62)); }
// what stands around, as a mirror of this roughness has it: sky, the dark wood, snow
fn around(d: vec3f, ro: f32) -> vec3f {
    let s = .03 + ro * .7; let up = ss(-s, s, d.y);
    let wood = ss(-.02 - s, .03, d.y) * ss(.30 + s, .10, d.y) * (1. - ro * .7) * (.45 + .25 * vn(vec2f(atan2(d.x, d.z) * 9., 1.)));
    return mix(snow_light(), sky_color(d), up) * (1. - wood);
}
fn gleam(n: vec3f, v: vec3f, ro: f32, f0: vec3f) -> vec3f {
    let h = normalize(v + g.sun.xyz); let vh = max(dot(v, h), 0.); let f = f0 + (1. - f0) * pow(1. - vh, 5.);
    return f * min(ggx(max(dot(n, h), 0.), max(ro, .16)) * .25 / max(vh * vh, .12), 40.) * max(dot(n, g.sun.xyz), 0.);
}
@fragment fn fs_machine(v: V, @builtin(front_facing) front: bool) -> @location(0) vec4f {
    let p = v.p; let q = v.l; let e = normalize(g.cam.xyz - p); let dist = length(g.cam.xyz - p); let gn = normalize(v.n) * select(-1., 1., front); var n = gn;
    let k = i32(floor(v.id + .5)); var f = finish(k); let ao = clamp(v.t.y, 0., 1.); let near = ss(6., 1.5, dist);
    // cloth, moulded skins and cast rubber are not smooth; lacquer lies in very slow waves
    if (k == 40) { let w = sin(q * 1400.); n = normalize(n + w * .22 * near); f.alb *= 1. + .25 * w.x * w.y * near; }
    else if (f.coat == 0. && f.metal == 0.) { n = normalize(n + vnd(q * 420.).yzw * .05 * near); }
    else if (f.metal > .5) { n = normalize(n + vnd(q * vec3f(60., 300., 300.)).yzw * .02 * near * f.ro); f.ro = clamp(f.ro + .10 * vn3(q * 22.), .08, 1.); }
    else { n = normalize(n + vnd(q * 5.).yzw * .004); }
    var sh = sun_shadow(p, gn, v.pos.xy);
    if (on_square(p, .1) && dist < 14. && sh > .004) { let u = p.y - height(p.xz); if (u < .35) { sh = min(sh, mix(light_glow(p.xz).r, 1., ss(.05, .35, u))); } }
    let nv = max(dot(n, e), 0.); let sc = g.sun_c.rgb * sh;
    let amb = mix(snow_light() * 1.05, mix(g.hor_c.rgb, g.sky_c.rgb, .6), n.y * .5 + .5) * ao;
    let f0 = mix(vec3f(.04), f.alb, f.metal); let fr = f0 + (max(vec3f(1. - f.ro), f0) - f0) * pow(1. - nv, 5.); let r = reflect(-e, n);
    // a hollow mirrors itself, not the sky
    let sees = clamp(ao * 1.25 + .5 * (ao * ao - .25) * (1. - f.ro), .03, 1.);
    var c = f.alb * (1. - f.metal) * (sc * max(dot(n, g.sun.xyz), 0.) / PI + amb + lamps(p, n, .1) / PI) + around(r, f.ro) * fr * sees * (1. - .35 * f.ro) + sc * gleam(n, e, f.ro, f0);
    if (f.coat > 0.) { let top = (.04 + .96 * pow(1. - nv, 5.)) * f.coat; c = c * (1. - top) + around(r, .05) * top * sees + sc * gleam(n, e, .2, vec3f(.04)) * f.coat; }
    c += f.glow;
    // snow: a thin cover on what faces up in the open, and what tracks and blade threw against it
    if (k < 43 && k != 19) {
        let t = vn3(q * 17.) * .5 + vn3(q * 61.) * .3 + vn3(q * 190.) * .2;
        // none of it in the cab
        let out = 1. - m.cake.z * step(abs(q.x), .53) * step(abs(q.z - .30), .62) * step(.93, q.y) * step(q.y, 1.86);
        let lies = ss(.62, .86, gn.y + .10 * t) * ss(.30, .62, ao + .25 * t) * ss(-.42, -.12, t + (m.cake.x - 1.)) * step(.01, m.cake.x) * out;
        let low = clamp((m.cake.y - q.y) / .5, 0., 1.) * m.cake.w; let thrown = ss(.02, .22, t * .9 + low - .40) * step(.01, low) * ss(.06, .3, ao) * out;
        let s = max(lies, thrown * .92); if (s > .003) { c = mix(c, shade_snow(p, snow_relief(q, gn, dist, 1.3, 1.2), gn, max(ao, .25), sh, .25, .3, .8), s); }
    }
    return vec4f(fogged(c, p), 1.);
}
// panes and lamp covers, laid over what is behind them
@fragment fn fs_glass(v: V, @builtin(front_facing) front: bool) -> @location(0) vec4f {
    let p = v.p; let q = v.l; let e = normalize(g.cam.xyz - p); let dist = length(g.cam.xyz - p); var n = normalize(v.n); if (dot(n, e) < 0.) { n = -n; }
    let k = i32(floor(v.id + .5)); let sh = sun_shadow(p, n, v.pos.xy); let sc = g.sun_c.rgb * sh;
    var tint = vec3f(.004, .008, .008); var a = .07; var frost = 0.; var glow = vec3f(0.);
    let amb = mix(snow_light(), mix(g.hor_c.rgb, g.sky_c.rgb, .6), n.y * .5 + .5); let lit = sc * max(dot(n, g.sun.xyz), 0.) / PI + amb;
    if (k == 15) { a = .16; }
    if (k == 14 || k == 15) {
        // ice creeps in from the rim, further where no wiper goes
        let t = vn3(q * 26.) * .5 + vn3(q * 90.) * .3 + vn3(q * 260.) * .2; var clean = .35;
        if (k == 14 && q.z > .4) { let d = q - m.hit[0].xyz; let l = length(d); clean = ss(m.hit[0].w + .02, m.hit[0].w - .01, l) * step(-.5, dot(d / max(l, .01), m.hit[1].xyz)); }
        frost = ss(.35, 1.05, (1. - v.t.y) * 1.05 + .45 * t - .35 * clean) * .8 + .05 * (1. - clean) * ss(-.2, .8, t);
    }
    else if (k == 22) { tint = vec3f(.42, .008, .006) * lit; a = .86; glow = vec3f(1.1, .02, .01) * m.snow.w; }
    else if (k == 23) {
        tint = vec3f(.80, .24, .008) * lit; a = .72;
        // the mirror inside sweeps its beam round
        let d = q - m.hit[2].xyz; if (length(d) < .15) { let b = transpose(mat3x3f(m.model[0].xyz, m.model[1].xyz, m.model[2].xyz)) * e; let at = max(dot(normalize(b.xz), m.hit[3].xz), 0.); glow = vec3f(3.2, 1.1, .06) * m.hit[2].w * (.18 + 5. * pow(at, 24.)); }
    }
    let nv = max(dot(n, e), 0.); let fr = min((.04 + .96 * pow(1. - nv, 5.)) * 1.7, 1.); let white = vec3f(.80, .85, .90) * (lit + sc * .12);
    let through = (1. - a) * (1. - fr) * (1. - frost); let own = select(tint * a, tint, a < .5);
    let c = (own + glow) * (1. - fr) * (1. - frost) + white * frost + around(reflect(-e, n), .02) * fr * (1. - frost) + sc * gleam(n, e, .16, vec3f(.04)) * (1. - frost);
    let o = max(1. - through, .01); return vec4f(fogged(c / o, p) * o, o);
}
