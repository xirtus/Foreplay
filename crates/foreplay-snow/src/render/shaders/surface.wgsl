@fragment fn fs_terrain(v: V) -> @location(0) vec4f {
    let p = v.p; let xz = p.xz; let dist = length(g.cam.xyz - p); let inside = on_square(p, .1); let frag = v.pos.xy;
    var s = vec4f(.5, .17, 0., 0.); if (inside) { s = snow_data(xz); }
    var n: vec3f;
    if (inside && dist < 9.) { let c = hcubic(xz); n = normalize(vec3f(-c.y, 1., -c.z)); }
    else { let e = max(.02, dist * .0022); n = normalize(vec3f(land_height(xz - vec2f(e, 0.)) - land_height(xz + vec2f(e, 0.)), 2. * e, land_height(xz - vec2f(0., e)) - land_height(xz + vec2f(0., e)))); }
    let dep = s.x; let dens = s.y; let loose = s.z;
    // wind ripples and settled undulation on untouched snow
    let calm = (1. - ss(.05, .3, loose)) * ss(.06, .2, dep) * (1. - ss(.22, .4, dens)); let far = ss(40., 8., dist);
    if (calm * far > 0.) {
        var r = vnd(vec3f(xz * vec2f(2.2, 8.), 0.) + vnd(vec3f(xz * 1.3, 2.)).yzw * .5).yzw * .018 * far;
        let f = ss(12., 3., dist); if (f > 0.) { r += vnd(vec3f(xz * 24., 4.)).yzw * .03 * f; }
        n = normalize(n - vec3f(r.x, 0., r.y) * calm);
    }
    // water darkens and smooths it, refrozen crust is smooth and glossy
    var w = 0.; if (inside && dep > .004) { w = s.w; }
    let slush = ss(.10, .26, w + .02 * vn(xz * 14.)); let crusted = ss(.2, .9, -w) * (1. - ss(.1, .4, loose));
    soak = max(max(ss(0., .06, w) * .35, .35 + .65 * slush) * step(.0005, w), crusted * .30);
    let gn = n; n = snow_relief(p, n, dist, (.13 + 1.25 * ss(.1, .8, loose)) * (1. - .8 * slush) * (1. - .6 * crusted), .75 * (1. - .8 * max(slush, crusted)));
    var ao = 1.; var glow = 0.; var sh = sun_shadow(p, gn, frag);
    if (inside && dist < 45.) {
        let lg = light_glow(xz);
        if (dist < 30.) { ao = mix(lg.g, 1., ss(18., 30., dist)); }
        if (sh > .004) { sh = min(sh, lg.r); }
        glow = lg.b * ss(30., 8., dist) * ss(.02, .10, dep);
    }
    var c = shade_snow(p, n, gn, ao, sh, dens * 1.05, .12 * loose, 1.);
    if (glow > 0.) { c += g.sun_c.rgb * vec3f(.55, .80, 1.15) * (glow * .035); }
    if (!inside && dist > 70.) {
        let st = ss(.80, .62, n.y + .10 * vn(xz * .09)); let fo = ss(.15, .5, vn(xz * .03) + .55 * vn(xz * .4) + .25) * ss(34., 12., p.y) * ss(80., 120., dist);
        c = mix(c, shade_cloth(p, n, vec3f(.13, .125, .135), 1., sh, .9, 0.), st * .8); c = mix(c, shade_cloth(p, n, vec3f(.018, .032, .03), .8, sh, .9, 0.), fo * .85);
    }
    // stone or frozen turf where the snow is gone
    var bare = 0.; if (inside) { bare = ss(.016, .004, dep + .006 * vn(xz * 60.)); }
    if (bare > 0.) {
        let tc = clamp((p.z + 11.) / 12., 0., 1.); let cx = -7. + 4. * tc * tc * (3. - 2. * tc); let path = max(abs(p.x - cx) - .72, abs(p.z + 5.) - 6.) < 0.;
        let grit = vn(xz * 90.) * .5 + vn(xz * 22.); var stone = mix(vec3f(.105, .115, .13), vec3f(.17, .17, .175), .5 + .5 * vn(xz * 5.)) * (1. + .18 * grit);
        let row = floor(p.z / .46); stone *= .82 + .36 * h21(vec2f(floor(p.x / .62 + fract(sin(row) * 7.) * .5), row));
        let turf = mix(vec3f(.10, .085, .055), vec3f(.17, .15, .08), .5 + .5 * vn(xz * 30.));
        c = mix(c, shade_cloth(p, normalize(gn + vec3f(vn(xz * 70.), 0., vn(p.zx * 70.)) * .12), select(turf, stone, path), ao, sh, select(.9, .32, path), 0.), bare);
    }
    if (g.mark.w > 0.) { let r = length(xz - g.mark.xy) / g.mark.w; c = mix(c, vec3f(.14, .77, 1.33), .55 * ss(.10, 0., abs(r - 1.)) * g.mark.z); }
    return vec4f(fogged(c, p), 1.);
}

// everything made of snow that is not the ground
@fragment fn fs_snow(v: V, @builtin(front_facing) front: bool) -> @location(0) vec4f {
    let p = v.p; let dist = length(g.cam.xyz - p); let frag = v.pos.xy; var n = normalize(v.n); if (!front) { n = -n; } var gn = n; let near = on_square(p, .1);
    var ground_y = p.y;
    if (near && (m.snow.w > 0. || dist < 14.)) { ground_y = height(p.xz); }
    // sink the foot of anything standing in the snow into the drift around it
    if (m.snow.w > 0. && near) { let k = ss(m.snow.w, 0., p.y - ground_y); if (k > 0.) { let c = hcubic(p.xz); n = normalize(mix(n, normalize(vec3f(-c.y, 1., -c.z)), k * .75)); gn = n; } }
    n = snow_relief(v.l * m.snow.z, n, dist, 1., 1.);
    var ao = clamp(1. - max(v.t.x, 0.) * .85, .12, 1.) * mix(.72, 1., ss(-.9, .3, n.y)); var sh = sun_shadow(p, gn, frag);
    if (near && dist < 14.) {
        let u = p.y - ground_y;
        if (u < .35) {
            let lg = light_glow(p.xz);
            if (sh > .004) { sh = min(sh, mix(lg.r, 1., ss(.05, .35, u))); }
            if (u < .25) { ao *= mix(1., lg.g, ss(.25, 0., u)); }
        }
    }
    return vec4f(fogged(shade_snow(p, n, gn, ao, sh, m.snow.x, m.snow.y, 1.), p), 1.);
}

// one stockinette stitch: two leaning strands per cell. xy = slope, z = height
fn knit(q: vec2f) -> vec3f {
    let u = q * vec2f(1., 1.25); let f = fract(u); let s = select(-1., 1., f.x < .5); let x = abs(f.x - .5) * 2.; var y = f.y + .55 * x - .3; y = fract(y + .5) - .5;
    let a = (x - .5) / .52; let b = y / .46; return vec3f(s * a * .9, -b, sqrt(max(1. - a * a * .8 - b * b, 0.)));
}
// Knit, parka, boots, wood, stone, bark. The kind comes from the mesh unless the material sets it.
// people: cloth, shiny things, skin and hair (`play::folk::Made`)
@fragment fn fs_folk(v: V, @builtin(front_facing) front: bool) -> @location(0) vec4f {
    let p = v.p; let vn0 = normalize(v.n); let e = normalize(g.cam.xyz - p); var n = vn0; if (dot(n, e) < -.15) { n = -n; }
    let dist = length(g.cam.xyz - p); let k = i32(floor(v.id + .5)); var alb = v.ln; var ro = .85; var sheen = .7;
    if (k == 1) { ro = .28; sheen = .1; } else if (k == 2) { ro = .48; sheen = .25; } else if (k == 3) { ro = .5; sheen = .06; alb *= .6; }
    var sh = sun_shadow(p, vn0, v.pos.xy);
    if (on_square(p, .1) && dist < 14. && sh > .004) { let u = p.y - height(p.xz); if (u < .35) { sh = min(sh, mix(light_glow(p.xz).r, 1., ss(.05, .35, u))); } }
    // under a roof (`cake.x`) light comes in from the sides only
    let open = mix(mix(.62, 1., n.y * .5 + .5), .30 + .32 * (1. - abs(n.y)), m.cake.x);
    var c = shade_cloth(p, n, alb, open, sh, ro, sheen);
    // light goes on a little way in skin, and comes back red
    if (k == 2) { let nl = dot(n, g.sun.xyz); c += alb * vec3f(1., .28, .14) * g.sun_c.rgb * sh * max(ss(-.35, .25, nl) - max(nl, 0.), 0.) * .06; }
    return vec4f(fogged(c, p), 1.);
}
@fragment fn fs_mat(v: V, @builtin(front_facing) front: bool) -> @location(0) vec4f {
    let p = v.p; let q = v.l; let dist = length(g.cam.xyz - p); let frag = v.pos.xy; let vn0 = normalize(v.n); var n = vn0; if (!front) { n = -n; } let ln = normalize(v.ln);
    var k = i32(m.col.w); if (k < 0) { k = i32(floor(v.id + .5)); }
    if (m.col.w < -1.5) { // the figure: garment edges cut in rest space, finer than the mesh
        if (m.col2.w > .5 && (q.y > .99 || abs(q.x) > .232)) { discard; }
        if (k > 3 && q.y > 1.54) { let brim = 1.668 + (q.z - .004) * .11; k = select(5, 4, q.y > brim); let e = vec2f(q.x / .090, (q.y - 1.646) / .040); if (k == 5 && dot(e, e) < 1. && q.z > .03) { k = 7; } else if (k == 5 && abs(q.y - 1.650) < .012 && q.z <= .06) { k = 13; } }
        else if (k < 4 && abs(q.x) < .24 && q.y < 1.1) { if (q.y > .862 + .008 * sin(q.x * 30.)) { k = 1; } else { k = select(3, 2, q.y > .283); } }
    }
    var alb = m.col.rgb; var ro = .85; var sheen = .3; var ao = 1.;
    switch k {
        case 0, 4, 6: { // knit: gloves, beanie, scarf
            let glove = k == 0; let den = select(120., 205., glove); var w = pow(abs(ln), vec3f(5.)); w /= w.x + w.y + w.z;
            let kk = knit(q.xy * den) * (w.z + w.y) + knit(q.zy * den) * w.x; let fade = ss(select(5., 2.2, glove), select(1.2, .5, glove), dist);
            let t = normalize(cross(vec3f(0., 1., 0.), n) + 1e-4); let b = cross(n, t); n = normalize(n + (t * kk.x + b * kk.y) * .55 * fade);
            let fz = vn3(q * 2100.) * .5 + vn3(q * 900.) * .5; ao = mix(1., .35 + .65 * kk.z, fade * .9);
            alb = select(m.col2.rgb, m.col.rgb, glove) * (1. + .22 * fz * ss(1.2, .3, dist)) * mix(.92, 1.08, vn3(q * 160.) * .5 + .5); ro = .95; sheen = 1.1;
            if (glove && q.y < -.004) { let rib = sin(atan2(q.x * .9, q.z) * 34.); n = normalize(n + t * rib * .4 * fade); ao *= .75 + .25 * rib; }
        }
        case 1: { // parka: quilted shell
            let r = fract(q.y * 7. + .02 * sin(q.x * 20.)); n = normalize(n + vec3f(0., 1., 0.) * (r - .5) * .5 * ss(12., 2., dist)); let e = min(r, 1. - r) * 16.; ao = 1. - .55 * exp(-e * e);
            let wv = vnd(q * vec3f(26., 12., 26.)); n = normalize(n + wv.yzw * .022); alb = m.col.rgb * (.93 + .07 * wv.x); ro = .55; sheen = .5; if (q.y > 1. && abs(q.x) < .006 && q.z > 0.) { alb = vec3f(.05); ro = .3; }
        }
        case 2: { let wv = vnd(q * vec3f(22., 10., 22.)); n = normalize(n + wv.yzw * .03); alb = vec3f(.045, .055, .075) * (1. + .2 * wv.x); ro = .7; }
        case 3: { let sole = q.y < .05; alb = select(vec3f(.13, .075, .04) * (1. + .3 * vn3(q * 60.)), vec3f(.02), sole); n = normalize(n + vnd(q * 70.).yzw * .02); ro = select(.45, .7, sole); }
        case 5: { alb = vec3f(.66, .42, .32); ro = .5; sheen = .2; }
        case 7: { let e = normalize(g.cam.xyz - p); return vec4f(fogged(sky_color(reflect(-e, n)) * vec3f(1., .72, .35) * (.35 + .65 * pow(1. - max(dot(n, e), 0.), 3.)) + g.sun_c.rgb * ggx(max(dot(n, normalize(e + g.sun.xyz)), 0.), .12) * .05, p), 1.); }
        case 8: { let r = vn3(q * vec3f(3., 60., 60.)) + .5 * vn3(q * vec3f(9., 190., 190.)); alb = mix(m.col.rgb, m.col2.rgb, .5 + .5 * r); n = normalize(n + vnd(q * vec3f(4., 70., 70.)).yzw * .05); ro = .8; ao = v.t.y; }
        case 9: { let a = vnd(q * 7.); let b = vnd(q * 31.); alb = m.col.rgb * (.8 + .25 * a.x + .15 * b.x); n = normalize(n + a.yzw * .05 + b.yzw * .045); ro = .85; ao = v.t.y; }
        case 10: { let r = vn3(q * vec3f(38., 5., 38.)); alb = mix(vec3f(.055, .038, .028), vec3f(.16, .115, .085), .5 + .5 * r); n = normalize(n + vnd(q * vec3f(40., 6., 40.)).yzw * .10); ro = .95; }
        case 11: { ro = .28; }
        case 12: { return vec4f(fogged(m.col.rgb * (.8 + .35 * vn3(q * 3. + g.cam.w * .6)), p), 1.); }
        case 13: { alb = m.col2.rgb; ro = .6; }
        case 14: { return vec4f(fogged(vec3f(4.6, 3.5, 2.1), p), 1.); }
        default: {}
    }
    var sh = sun_shadow(p, vn0, frag);
    if (on_square(p, .1) && dist < 14. && sh > .004) { let u = p.y - height(p.xz); if (u < .35) { sh = min(sh, mix(light_glow(p.xz).r, 1., ss(.05, .35, u))); } }
    ao *= mix(.62, 1., n.y * .5 + .5); var c = shade_cloth(p, n, alb, ao, sh, ro, sheen);
    // snow that stuck: palms and fingertips first, broken up by the weave
    var cake = 0.; let ck = m.cake;
    if (ck.x > 0.) {
        let t = vn3(q * 46. + ck.z) * .55 + vn3(q * 130.) * .35 + vn3(q * 420.) * .25; let some = ss(0., .3, ck.x);
        let lv = mix(-.80, .62, ck.x) + ck.y * (ss(-.35, .75, -ln.z) * .34 - .42 + ss(.09, .17, q.y) * .16) * some; cake = ss(-.03, .10, t + lv) * ss(0., .06, ck.x);
    }
    for (var i = 0; i < 8; i++) { let h = m.hit[i]; if (h.w > 0.) { let d = q - h.xyz; let a = atan2(d.y, d.x + d.z); cake = max(cake, ss(1.05, .75, length(d) / h.w * (1. + .35 * vn(vec2f(a * 2.6, f32(i) * 9.)) + .35 * vn3(q * 38. + f32(i))))); } }
    if (ck.w > 0. && k > 0) { cake = max(cake, ss(.45, .8, n.y + .4 * vn3(q * 30.)) * ck.w); }
    if (cake > 0.) { c = mix(c, shade_snow(p, snow_relief(q, vn0, dist, 1.2, 1.2), vn0, .8, sh, .25, .35, 1.), cake); }
    return vec4f(fogged(c, p), 1.);
}

// conifer sprays: crossed cards whose needles are cut here
@fragment fn fs_needle(v: V, @builtin(front_facing) front: bool) -> @location(0) vec4f {
    let u = v.l.xy; let dist = length(g.cam.xyz - v.p); let frag = v.pos.xy; let w = (1. - .55 * u.y) * ss(0., .08, u.y);
    let a = abs(u.x) / max(w, .02); let lane = u.y * 30. - a * 7. + step(0., u.x) * .5; let f = abs(fract(lane) - .5) * 2.;
    let th = mix(.80, .25, a) * ss(1.02, .86, a); let stem = 1. - ss(.02, .035, abs(u.x));
    var cov = max(step(1. - th, f), stem); if (dist > 9.) { cov = max(cov, step(h21(floor(frag)), th * .9) * step(a, .98)); }
    if (cov < .5 || dist < .35 + .5 * h21(frag)) { discard; }
    var n = normalize(v.n); if (!front) { n = -n; } let up = vec3f(0., 1., 0.); let sh = sun_shadow(v.p, up, frag); let e = normalize(g.cam.xyz - v.p);
    let alb = mix(m.col.rgb, m.col.rgb * vec3f(1.5, 1.35, .9), v.t.y * .6) * mix(1., .5, stem); let tr = pow(max(dot(-e, g.sun.xyz), 0.), 2.) * .7;
    let c = shade_cloth(v.p, normalize(n + up * .6), alb, .35 + .65 * u.y, sh, .6, .4) + alb * vec3f(1.2, 1.3, .5) * g.sun_c.rgb * sh * tr * .25;
    let fr = ss(.35, .9, vn3(v.p * 9.) + n.y * .5 + .1) * .8;
    return vec4f(fogged(mix(c, shade_snow(v.p, up, n, .8, sh, .15, .4, 1.), fr * step(.3, f)), v.p), 1.);
}

// The picture behind the ice at distance z, `off` to the side. Whoever stands in front of the ice is in that
// picture too, but must never be seen through it: where they are, look less far to the side. Straight ahead is
// always behind the ice, or the ice would not be drawn there.
fn through_ice(uv: vec2f, off: vec2f, z: f32) -> vec3f {
    let n = vec2i(textureDimensions(depth_t)) - 1; var k = 1.;
    for (var i = 0; i < 5; i++) {
        let c = vec2i((uv - off * k) * g.res.xy); var near = 1e9;
        for (var j = 0; j < 5; j++) { let q = clamp(c + vec2i((j % 3 - 1) * (1 - j / 3), select(0, j * 2 - 7, j > 2)) * 2, vec2i(0), n); near = min(near, textureLoad(depth_t, q, 0).r); }
        if (near > z) { break; }
        k = select(k - .25, 0., i > 2);
    }
    return textureSampleLevel(scene_t, lin_s, uv - off * k, 0.).rgb;
}
// hanging ice: refracts what is behind it, absorbs red, carries bubbles
@fragment fn fs_ice(v: V, @builtin(front_facing) front: bool) -> @location(0) vec4f {
    let uv = v.pos.xy / g.res.xy; if (lin(v.pos.z) > textureLoad(depth_t, vec2i(v.pos.xy), 0).r * 1.0002) { discard; }
    // an outline of where a block goes: a sparse screen-door of it
    if (v.t.y > 1.5) { let k = floor(v.pos.xy); if (fract(52.98 * fract(dot(k, vec2f(.0671, .0058)))) > .22) { discard; } }
    let p = v.p; let e = normalize(g.cam.xyz - p); let dist = length(g.cam.xyz - p); var n = normalize(v.n); if (!front) { n = -n; }
    let a = vnd(v.l * 9. + v.t.y * 7.); let b = vnd(v.l * 34.); let wn = normalize(n + a.yzw * .05 + b.yzw * .02 * ss(8., 1., dist));
    let nv = max(dot(wn, e), 0.); let fr = .02 + .98 * pow(1. - nv, 5.); let off = (g.view * vec4f(wn, 0.)).xy * vec2f(1., -1.) * (.045 + .02 * a.x) / max(dist * .35, .4);
    let z = lin(v.pos.z) * .998; let bg = vec3f(through_ice(uv, off * .94, z).r, through_ice(uv, off, z).g, through_ice(uv, off * 1.07, z).b);
    let tr = exp(-vec3f(5.2, 1.35, .55) * (.22 + .16 * a.x + .30 * (1. - nv))); let sh = sun_shadow(p, n, v.pos.xy); let sun = g.sun.xyz;
    // trapped air: small blobs seen through the face
    var bub = 0.; var q = v.l - refract(-e, wn, .76) * .03; for (var i = 0; i < 3; i++) { let s = 26. + 22. * f32(i); let c = floor(q * s); let h = h33(c + f32(i) * 5.); let r = length(fract(q * s) - .5 - (h - .5) * .6); bub += exp(-r * r * 70. / (h.x + .25)) * step(.72, h.y); q -= e * .03; }
    let cloud = ss(0., .9, a.x * .5 + .5 * vnd(v.l * 4. + 3.).x + .25);
    let scat = (g.sun_c.rgb * sh * (.10 + .22 * max(dot(n, sun) * .5 + .5, 0.) + .30 * pow(max(dot(-e, sun), 0.), 2.)) + mix(g.hor_c.rgb, g.sky_c.rgb, .7) * .55 + lamps(p, -n, .9) * .85 + lamps(p, n, .8) * .30) * vec3f(.55, .83, .97);
    var c = mix(bg * tr, scat, clamp(.22 + .38 * cloud + .5 * bub, 0., .9));
    let fro = ss(.35, .95, n.y + .5 * a.x) * .75 + v.t.x * .55 * ss(-.3, .5, b.x + a.x); c = mix(c, shade_snow(p, wn, n, .85, sh, .3, .3, 1.), clamp(fro, 0., .85));
    c = mix(c, sky_color(reflect(-e, wn)), fr * .75) + g.sun_c.rgb * sh * ggx(max(dot(wn, normalize(e + sun)), 0.), .16) * .05;
    return vec4f(fogged(c, p), 1.);
}

struct SkyV { @builtin(position) pos: vec4f, @location(0) d: vec3f }
@vertex fn vs_sky(@builtin(vertex_index) i: u32) -> SkyV {
    let u = vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2. - 1.; let e = vec3f(u.x / g.proj[0][0], u.y / g.proj[1][1], -1.);
    return SkyV(vec4f(u, 0., 1.), transpose(mat3x3f(g.view[0].xyz, g.view[1].xyz, g.view[2].xyz)) * e);
}
fn fbm(q: vec2f) -> f32 { var p = q; var s = 0.; var a = .5; for (var i = 0; i < 5; i++) { s += a * vn(p); p = p * 2.03 + 7.; a *= .5; } return s; }
@fragment fn fs_sky(v: SkyV) -> @location(0) vec4f {
    let d = normalize(v.d); let s = dot(d, g.sun.xyz); let sc = g.sun_c.rgb; var c = sky_color(d) + sc * ss(.99965, .99985, s) * 14.;
    if (d.y > .01) { let q = d.xz / (d.y + .16) * .55 + g.cam.w * .0015; let k = ss(.05, .75, fbm(q * vec2f(1., 1.9)) + .18); c = mix(c, g.hor_c.rgb * 1.15 + sc * .05 * (1. + 3. * pow(max(s, 0.), 6.)), k * .42 * ss(.01, .2, d.y)); }
    let an = acos(clamp(s, -1., 1.)) * 57.2958 - 22.; // 22 degree halo: ice crystals in the air
    return vec4f(c + sc * .012 * exp(-an * an) * vec3f(1.1, 1., .9), 1.);
}
