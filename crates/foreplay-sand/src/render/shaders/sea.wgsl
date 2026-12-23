// Everything wet: standing water, the running sheet, and the film on full sand that turns the
// beach into a mirror. Drawn after the solid scene, which it refracts and reflects.
var<private> gx: vec2f; // how the ground runs across one pixel
var<private> gy: vec2f;
fn noise(x: vec2f, k: f32) -> vec4f { return textureSampleGrad(noise_t, rep_s, x, gx * k, gy * k); }
fn lace(x: vec2f, k: f32) -> vec4f { return textureSampleGrad(lace_t, rep_s, x, gx * k, gy * k); }
fn uv_of(c: vec4f) -> vec2f { return c.xy / c.w * vec2f(.5, -.5) + .5; }
fn solid_at(u: vec2f) -> f32 { return textureLoad(dist_t, vec2i(clamp(u * g.res.xy, vec2f(0.), g.res.xy - 1.)), 0).r; }
fn seen(u: vec2f) -> vec3f { return textureSampleLevel(scene_t, lin_s, u, 0.).rgb; }
// march the depth buffer: people, castles and boards stand upside down in the wet sand
fn ssr(p: vec3f, r: vec3f, jit: f32) -> vec4f {
    var t = .03 + .05 * jit; var dt = .05; let n = i32(g.dial.z);
    for (var i = 0; i < n; i++) {
        let c = g.vp * vec4f(p + r * t, 1.); if (c.w <= 0.) { break; } let u = uv_of(c); if (any(u < vec2f(0.)) || any(u > vec2f(1.))) { break; }
        let d = solid_at(u); let z = c.w; let th = dt * 1.3 + .03;
        if (z > d && z < d + th + .12) { // a few halvings to settle on the edge
            var a = t - dt; var b = t; for (var k = 0; k < 3; k++) { let h = .5 * (a + b); let e = g.vp * vec4f(p + r * h, 1.); if (e.w > solid_at(uv_of(e))) { b = h; } else { a = h; } }
            let v = uv_of(g.vp * vec4f(p + r * b, 1.)); let k = ss2(vec2f(0.), vec2f(.06), v) * ss2(vec2f(1.), vec2f(.94), v); return vec4f(seen(v), k.x * k.y);
        }
        dt *= 1.17; t += dt;
    }
    return vec4f(0.);
}
fn flat_(l: f32, r: f32, e: f32, b: f32, t: f32) -> vec3f { return normalize(vec3f(l - r, 2. * e, b - t)); }
@fragment fn fs_sea(v: SeaV) -> @location(0) vec4f {
    gx = dpdx(v.p.xz); gy = dpdy(v.p.xz);
    let frag = v.pos.xy; let px = frag / g.res.xy; var p = v.p; let eye = g.cam.xyz; var e = eye - p; var dist = length(e); e /= dist; let time = g.cam.w; let sun = g.sun.xyz; let sc = g.sun_c.rgb;
    let zs = solid_at(px); var zc = -(g.view * vec4f(p, 1.)).z;
    if (zc > zs + .002) { // something solid is nearer. If it is only the sand itself, work with its exact point
        let q = eye - e * dist * (zs / zc); if (q.y > land_height(q.xz) + .012 + dist * .0012) { discard; } p = q; dist *= zs / zc; zc = zs;
    }
    let xz = p.xz; let grid = p.z > WZ0 + 1.6 && p.z < WZ1 - .1; let inside = on_square(p); let up = vec3f(0., 1., 0.);
    var a = vec4f(p.y, 0., .6, 0.); var b = vec4f(1., 0., 1., 0.); if (grid) { a = sea_a(xz); b = sea_b(xz); } var s = vec4f(land_height(xz), .5, 0., 0.); if (inside) { s = hs(xz); }
    let bed = s.r; if (bed > 2.) { discard; } var top = p.y; var wn = up;
    if (grid && dist < 26.) { let c = scubic(xz); top = c.x; wn = normalize(vec3f(-c.y, 1., -c.z)); }
    else if (!grid || p.z < WZ0 + 4.) { let k = max(.12, dist * .004); wn = flat_(sea_height(xz - vec2f(k, 0.)).x, sea_height(xz + vec2f(k, 0.)).x, k, sea_height(xz - vec2f(0., k)).x, sea_height(xz + vec2f(0., k)).x); top = sea_height(xz).x; }
    else { let k = max(.08, dist * .003); top = a.r; wn = flat_(sea_a(xz - vec2f(k, 0.)).r, sea_a(xz + vec2f(k, 0.)).r, k, sea_a(xz - vec2f(0., k)).r, sea_a(xz + vec2f(0., k)).r); }
    var d = top - bed; d += (noise(xz * .9, .9).b - .5) * .004 * ss(.03, .0, d);
    let wet = moist(vec3f(p.x, bed, p.z), b, s.b); var cover = ss(.0002, .0035, d); if (grid) { cover *= ss(.0002, .0012, b.r); }
    var film = ss(.90, .985, wet) * (1. - .75 * s.a); if (p.z > WZ1 - .2 || (!grid && d < 0.)) { film = 0.; }
    { let k = 1. - ss(WZ1 - 1.1, WZ1 - .3, p.z + (noise(xz * .31, .31).r - .5) * .7); cover *= k; film *= k; }
    if (cover <= 0. && film <= .01 && b.a < .02) { discard; }
    let jit = h21(frag);
    // ripples carried by the flow: two copies that take turns, so they never smear out
    let fl = a.gb * vec2f(select(1., -1., fmod(p.x + HHALF, 4. * HHALF) > 2. * HHALF), 1.); let sp = length(fl); let a0 = fract(time / .9); let a1 = fract(time / .9 + .5); let w1 = abs(a0 * 2. - 1.);
    let q0 = xz - fl * (a0 - .5) * .9; let q1 = xz - fl * (a1 - .5) * .9 + .37;
    let rp = mix(noise(q0 * .55, .55).xy, noise(q1 * .55, .55).xy, w1) - .5; let fp = mix(noise(q0 * 2.1 + time * .03, 2.1).xy, noise(q1 * 2.1 - time * .03, 2.1).xy, w1) - .5;
    let rough = clamp(.10 + .35 * sp, 0., .7) * ss(.002, .05, d); let fade = ss(60., 5., dist);
    var n = normalize(wn - vec3f(rp.x, 0., rp.y) * rough * (.35 + .65 * fade) - vec3f(fp.x, 0., fp.y) * rough * .6 * fade);
    var bn = wn;
    if (cover < 1.) {
        if (inside && dist < 10.) { let c = hcubic(xz); bn = normalize(vec3f(-c.y, 1., -c.z)); } else if (inside) { let k = .04; bn = flat_(height(xz - vec2f(k, 0.)), height(xz + vec2f(k, 0.)), k, height(xz - vec2f(0., k)), height(xz + vec2f(0., k))); }
        let k = noise(xz * 2.3, 2.3); bn = normalize(bn - vec3f(k.x - .5, 0., k.y - .5) * mix(.10, .02, ss(.97, 1., wet)));
    }
    n = normalize(mix(bn, n, cover));
    let nv = max(dot(n, e), 0.); var f = .02 + .98 * pow(1. - nv, 5.); f = mix(f * mix(.8, 1., film) * film, f, cover); if (!grid) { f = min(f, .72); }
    // below: the scene bent by the surface, dimmed by the water it passes
    let base = seen(px); var c = base;
    if (cover > 0.) {
        var dv = max(zs - zc, 0.); let vn_ = (g.view * vec4f(n - up * n.y, 0.)).xy * vec2f(1., -1.); var u2 = px + vn_ * clamp(dv, 0., .6) * .16 / max(dist * .4, .5); let d2 = solid_at(u2); if (d2 < zc) { u2 = px; } else { dv = max(d2 - zc, 0.); }
        let path = select(dv, min(dv, max(d, 0.) * 6.), grid); let turb = ss(.2, 1.6, sp) * ss(.0, .12, d); let light = sc * sun_shadow(p, up, frag);
        let tr = exp(-mix(vec3f(.95, .30, .24), vec3f(2.2, 2.4, 3.2), turb * .7) * path); let back = pow(max(dot(-e, sun), 0.), 3.); let amb = mix(g.hor_c.rgb, g.sky_c.rgb, .5);
        var body = (light * (.045 + .10 * back) + amb * .18) * mix(vec3f(.16, .52, .50), vec3f(.62, .50, .34), turb * .75);
        body += light * vec3f(.05, .20, .16) * ss(.10, .45, length(wn.xz)) * back * .32; // light through a rising face: the green lip of a wave
        c = mix(base, seen(u2) * tr + body * (1. - tr), cover);
        // sand the waves carry off: a brown cloud that drifts with the flow
        if (b.a < 0.) { let cl = mix(lace(q0 * .23, .23).b, lace(q1 * .23, .23).b, w1); let k = 1. - exp(b.a * (1.2 + 5. * ss(.35, .75, cl)) * ss(.002, .05, d)); c = mix(c, (light * .24 + amb * .62) * vec3f(.34, .245, .155), k * cover * .9); }
    }
    var r = reflect(-e, n); r.y = max(r.y, .012); r = normalize(r); var rf = sky_full(r, clamp(rough * 5., 0., 4.)); var hit = 0.;
    if (f > .035 && g.dial.z > 0. && dist < 34.) { let h = ssr(p + n * .004, r, jit); rf = mix(rf, min(h.rgb, vec3f(6.)), h.a); hit = h.a; }
    c = mix(c, rf, clamp(f, 0., 1.));
    let sh = sun_shadow(p, n, frag); let h = normalize(e + sun); let gl = mix(.10, .17, clamp(dist / 60., 0., 1.));
    c += sc * sh * (1. - hit) * min(ggx(max(dot(n, h), 0.), mix(.12, gl + .10 * rough, cover)) * (.02 + .98 * pow(1. - max(dot(e, h), 0.), 5.)), 9.) * max(dot(n, sun), 0.) * mix(film * .8, 1., cover);
    // foam: a web that rides the flow and thins to rings, then lies on the sand and pops
    var fo = select(0., a.a, grid);
    if (!grid || p.z < WZ0 + 6.) {
        let s2 = WZ0 - p.z; let bar = ss(14., 30., s2) * ss(75., 45., s2); let cr = v.c.x;
        fo = max(fo, bar * ss(.35, .95, cr + .35 * vn(xz * vec2f(.12, .3))) + ss(-6., 4., s2) * ss(24., 6., s2) * ss(.75, 1.25, cr) * .7 + bar * .30 * ss(-.9, .4, cr));
    }
    let lay = max(b.a, 0.) * (1. - cover);
    if (fo > .01 || lay > .01) {
        var l = mix(lace(q0 * .42, .42), lace(q1 * .42, .42), w1); var k = lace(select(q0, q1, w1 >= .5) * 1.7 + .2, 1.7); if (dist > 30.) { l = lace(xz * .06 + time * .01, .06); k = lace(xz * .21, .21); }
        let web = l.r * .62 + k.r * .38; let wm = ss(1.02 - fo * .92, 1.22 - fo * .80, web + .30 * l.b) * ss(0., .12, fo) * ss(.0004, .003, d + .002);
        let z0 = lace(xz * .42, .42); let z1 = lace(xz * 1.7 + .2, 1.7); let m2 = ss(1.02 - lay * .80, 1.16 - lay * .72, z0.r * .55 + z1.r * .45 + .22 * z0.b) * ss(0., .10, lay); let k2 = max(wm * cover, m2 * .9);
        let th = .55 + .45 * k.a; let fnn = normalize(n + vec3f(k.g - .5, 0., l.g - .5) * .8);
        c = mix(c, vec3f(.86, .88, .88) * (sc * sh * (max(dot(fnn, sun), 0.) * .75 + .25) / PI * th + ambient(fnn, 1.) * 1.05 * th), clamp(k2, 0., 1.) * mix(.92, .80, m2));
    }
    if (g.sun.w > 1.5 && cover > 0.) { c = mix(c, mix(vec3f(.1, .3, .8), vec3f(1., .35, .1), clamp(sp * .5, 0., 1.)) * (.6 + .6 * max(dot(n, sun), 0.)), .7); }
    if (g.sun.w > .5 && g.sun.w < 1.5) { c = mix(c, base, .75); }
    return vec4f(mix(c, fogged(c, p), cover), 1. - cover);
}
