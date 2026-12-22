@fragment fn fs_terrain(v: V) -> @location(0) vec4f {
    let p = v.p; let xz = p.xz; let foot = Foot(dpdx(p), dpdy(p)); let dist = length(g.cam.xyz - p); let inside = on_square(p); let frag = v.pos.xy;
    var s = vec4f(p.y, .5, 0., .85 * ss(5., 8., p.z)); if (inside) { s = hs(xz); }
    var b: vec4f;
    if (p.z < WZ1 - .25 && p.z > WZ0 + .1) { b = sea_b(xz); } else if (p.z < 0.) { b = vec4f(1., p.y, 1., 0.); }
    else { b = mix(vec4f(0., sea_b(vec2f(p.x, WZ1 - .25)).gb, 0.), vec4f(0., g.sea.x + min(.55 * (p.y - g.sea.x), .36), 0., 0.), ss(WZ1 - .25, WZ1 + 2.6, p.z)); }
    var n: vec3f;
    if (inside && dist < 8.) { let c = hcubic(xz); n = normalize(vec3f(-c.y, 1., -c.z)); }
    else { let e = max(.02, dist * .0022); n = normalize(vec3f(land_height(xz - vec2f(e, 0.)) - land_height(xz + vec2f(e, 0.)), 2. * e, land_height(xz - vec2f(0., e)) - land_height(xz + vec2f(0., e)))); }
    let loose = s.a; var da = g.sea.x - p.y; if (p.z < WZ1 - .1 && p.z > WZ0 + .1) { da = sea_a(xz).r - p.y; } var wet = moist(p, b, s.b); if (da > .002) { wet = 1.; }
    // washed sand carries what the last waves wrote on it
    let rel = p.y - g.sea.x; let firm = 1. - ss(.05, .3, loose); let wash = firm * ss(.62, .40, rel) * ss(-.25, .02, rel) * ss(20., 8., dist); var wr = vec3f(0.);
    if (wash > 0.) {
        let e = max(.004, dist * .0012); let fine = ss(5., 2., dist); let k = ss(-.05, .45, vn(xz * vec2f(.62, .40) + 11.)); let w = warp_(xz);
        let h0 = swell_(w, k, fine); let hx = swell_(w + vec2f(e, 0.), k, fine); let hz = swell_(w + vec2f(0., e), k, fine); wr = vec3f(h0, lines_(xz, p.y));
        var dl = 0.; if (dist < 9.) { dl = lines_(xz, p.y + .092 * e) - wr.z; } n = normalize(n - vec3f(hx.x - h0.x, 0., hz.x - h0.x + .0016 * dl) / e * wash * 1.25);
    }
    // the dry upper beach is combed by the wind
    let dry = ss(.20, .06, wet) * ss(.35, .75, loose) * ss(.30, .80, rel) * ss(18., 5., dist); var crest = 0.;
    if (dry > 0.) {
        let e = max(.003, dist * .0012); let r0 = ripple_(xz); let rx = ripple_(xz + vec2f(e, 0.)); let rz = ripple_(xz + vec2f(0., e));
        let amp = .0055 * dry * (.55 + .45 * vn(xz * .45 + 9.)); crest = r0.y * dry;
        n = normalize(n - vec3f(rx.x - r0.x, 0., rz.x - r0.x) / e * amp);
    }
    let gn = n; var z = grain_normal(p, foot, n, dist, mix(.40, .85, loose) * mix(1., .45, ss(.93, 1., wet)));
    z.tone -= .13 * crest; // coarse, darker grains collect on the crests
    let jit = h21(frag + .5);
    var ao = 1.; if (inside && dist < 24.) { ao = mix(ground_ao(p, jit), 1., ss(14., 24., dist)); }
    var sh = sun_shadow(p, gn, frag);
    if (inside && dist < 36. && sh > .01) { sh = min(sh, ground_shadow(p + vec3f(0., .003, 0.), jit, 1.5)); }
    // broad tone: patches, dark heavy minerals left in streaks along the shore and in the runnels, grit at each reach of the water
    z.tone += .16 * vn(xz * .37 + 2.) + .10 * vn(xz * 1.3) + .09 * vn(xz * 4.1 + 5.); let tide = wr.z * wash;
    if (firm > 0. && rel < 1.1) {
        let q = xz + vec2f(.5 * vn(xz * .7), .22 * vn(xz * 1.1 + 4.)); let a = vn(q * vec2f(.55, 2.3) + 8.) + .55 * vn(q * vec2f(1.6, 7.9)) + .30 * vn(q * vec2f(5., 21.));
        z.tone -= (firm * ss(.35, 1.05, a) * ss(1.1, .7, rel) * .75 + wash * wr.y * .35) * .30;
    }
    // small things lying about: pinholes where air came out, shell bits, pebbles
    var hole = 0.; var bit = vec4f(0.);
    if (dist < 6. && da < .02) {
        let near = ss(6., 3.5, dist);
        { let q = xz / .075; let c = floor(q); let h = h33(vec3f(c, 3.));
          if (h.z < .30 * ss(-.1, .5, vn(xz * .8 + 20.)) * firm) {
            let o = q - c - .2 - .6 * h.xy; let r = length(o) * .075; let e = .0010 + .0014 * h.x; hole = ss(e * 1.15, e * .8, r) * near; let d = normalize(o + 1e-4);
            z.n = normalize(z.n + vec3f(d.x, 0., d.y) * .28 * ss(e * 3.2, e * 1.5, r) * ss(e * .9, e * 1.4, r) * near);
          } }
        { let q = xz / .11 + 7.3; let c = floor(q); let h = h33(vec3f(c, 11.));
          if (h.z < .16 + .75 * tide + .10 * ss(.1, .6, vn(xz * .6 + 31.))) {
            let an = h.x * 6.28; let o = (q - c - .25 - .5 * h.xy) * .11; let d = vec2f(o.x * cos(an) + o.y * sin(an), (o.y * cos(an) - o.x * sin(an)) * (1.3 + 1.6 * h.y)); let e = mix(.0018, .0065, h.x * h.x * h.y) + .0006; let r = length(d) / e + .18 * vn(xz * 900.); let k = ss(1., .86, r) * near;
            if (k > 0.) {
                let t = fract(h.z * 37.); var c3 = vec3f(.34, .30, .26); if (t < .45) { c3 = vec3f(.62, .56, .49); } else if (t < .65) { c3 = vec3f(.52, .36, .28); } else if (t < .85) { c3 = vec3f(.12, .11, .105); }
                bit = vec4f(c3, k); z.n = normalize(mix(z.n, normalize(gn + vec3f(d.x, 0., d.y) / e * .55), k));
            } else if (r < 1.7) { z.tone -= .18 * ss(1.7, 1., r) * near; }
          } }
    }
    if (da > 0.) {
        let k = ss(0., .10, da) * exp(-da * 1.1); let q = xz * 1.1 + da * .6 * g.sun.xz; let t = g.cam.w * .55;
        let a = textureSampleGrad(lace_t, rep_s, q * .55 + vec2f(.031, .017) * t, foot.dx.xz * .6, foot.dy.xz * .6).r; let c = textureSampleGrad(lace_t, rep_s, q * .62 - vec2f(.023, .034) * t + .4, foot.dx.xz * .68, foot.dy.xz * .68).r;
        sh *= mix(1., .62 + pow(min(a, c), 2.2) * 4.5, k * ss(26., 6., dist));
    }
    ao *= 1. - .85 * hole; if (tide > 0.) { z.kind = mix(z.kind, step(.4, h31(floor(p * 420.))) * .968, step(.93 - .30 * tide, h31(floor(p * 260.) + 3.)) * ss(5., 1.5, dist) * .8); }
    var c = shade_sand(p, gn, wet, ao, sh, 0., z); c *= 1. - .8 * hole; if (bit.a > 0.) { c = mix(c, shade_mat(p, z.n, bit.rgb * mix(1., .7, wet), ao, sh, .45, .1, wet * .6), bit.a); }
    if (!inside && p.z > 16.) { // marram grass on the dunes, rock on the headland
        let k = ss(.0, .45, vn(xz * .33) + .5 * vn(xz * 1.7) + ss(1.2, 3., p.y) * .5 - .15);
        c = mix(c, shade_mat(p, normalize(z.n + vec3f(vn(xz * 9.), 0., vn(p.zx * 9.)) * .35), mix(vec3f(.13, .15, .055), vec3f(.25, .22, .10), .5 + .5 * vn(xz * 2.1)), .75, sh, .95, .3, 0.), k * .85);
    }
    if (!inside && p.y > 4.5) { let st = ss(.93, .72, z.n.y + .08 * vn(xz * .2)); c = mix(c, shade_mat(p, z.n, mix(vec3f(.055, .085, .030), vec3f(.16, .135, .095), st), 1., sh, .95, .2, 0.), ss(4.5, 7., p.y)); }
    if (g.sun.w > .5 && g.sun.w < 1.5) { c = moisture_view(wet, z.n, sh, ao); }
    for (var i = 0; i < 2; i++) { let k = g.mark[i]; if (k.w > 0.) { let r = length(xz - k.xy) / k.w; c = mix(c, vec3f(1., .95, .85) * 2.4, .55 * ss(.10, .0, abs(r - 1.)) * k.z); } }
    return vec4f(fogged(c, p), 1.);
}

// everything made of sand that is not the ground
@fragment fn fs_sand(v: V, @builtin(front_facing) front: bool) -> @location(0) vec4f {
    var n = normalize(v.n); let p = v.p; let frag = v.pos.xy; let q = v.l * m.sand.y; let foot = Foot(dpdx(q), dpdy(q)); let dist = length(g.cam.xyz - p); if (!front) { n = -n; } var gn = n;
    let inside = on_square(p); var s = m.sand.x; var gh = vec4f(-9., .5, 0., 0.); if (inside && dist < 30.) { gh = hs(p.xz); } var b = vec4f(0., -9., 0., 0.); var za = -9.;
    if (inside && p.z < WZ1 - .1) {
        b = sea_b(p.xz);
        for (var i = 0; i < 4; i++) { let o = vec2f(select(0., select(-1., 1., i == 0), i < 2), select(0., select(-1., 1., i == 2), i > 1)) * .10; if (sea_b(p.xz + o).r > .004) { za = max(za, sea_a(p.xz + o).r); } }
    }
    if (m.sand.x < -.5) { s = v.t.y; }
    if (m.sand.x < -1.5) { // built sand: its own moisture, more where it wicks from below, full where a wave just stood
        s = max(s, retention(max(p.y - b.g, 0.) * 1.15) * .9); s = max(s, ss(.10, .0, p.y - gh.r) * b.b); if (p.y < za + .012) { s = 1.; } s = max(s, ss(za + .06, za, p.y));
    }
    let film = ss(.74, .97, s) * .92;
    if (m.sand.z > 0. && inside && dist < 14.) { let k = ss(m.sand.z, 0., p.y - gh.r); if (k > 0.) { let c = hcubic(p.xz); n = normalize(mix(n, normalize(vec3f(-c.y, 1., -c.z)), k * .6)); gn = n; } }
    let z = grain_normal(q, foot, n, dist, mix(1.10, .85, m.sand.w) * mix(1., .62, film));
    var ao = clamp(1. - max(v.t.x, 0.) * .85, .12, 1.) * mix(.70, 1., ss(-.9, .3, z.n.y));
    var sh = sun_shadow(p, gn, frag); let up = p.y - gh.r;
    if (inside && dist < 14.) { if (up < 1. && sh > .01) { sh = min(sh, ground_shadow(p + gn * .006, .5, 1.2)); } if (up < .22) { ao *= mix(1., ground_ao(p + vec3f(0., .01, 0.), h21(frag)), ss(.22, .0, up)); } }
    var c = shade_sand(p, gn, clamp(s, 0., 1.), ao, sh, film, z);
    if (g.sun.w > .5 && g.sun.w < 1.5) { c = moisture_view(s, z.n, sh, ao); }
    return vec4f(fogged(c, p), 1.);
}

fn vgrad(q: vec3f, e: f32) -> vec3f { let x = vec3f(e, 0., 0.); let y = vec3f(0., e, 0.); let z = vec3f(0., 0., e); return vec3f(vn3(q + x) - vn3(q - x), vn3(q + y) - vn3(q - y), vn3(q + z) - vn3(q - z)) / (2. * e); }
// Skin, neoprene, cloth, straw, plastic, wood. The kind is in aux.x unless the material sets it.
@fragment fn fs_mat(v: V, @builtin(front_facing) front: bool) -> @location(0) vec4f {
    var n = normalize(v.n); let p = v.p; let q = v.l; let foot = Foot(dpdx(q), dpdy(q)); let frag = v.pos.xy; if (!front) { n = -n; } let dist = length(g.cam.xyz - p); let ln = normalize(v.ln);
    let sets = m.col.w >= 0.; var k = select(floor(v.id + .5), m.col.w, sets);
    if (m.col.w < -1.5 && m.col.w > -2.5 && k > 4.5 && k < 5.5 && v.t.y > .5) { k = 1.; } /* the surfer's skin under her suit, hemmed between vertices */ let col = m.col.rgb; let col2 = m.col2.rgb; let cake4 = m.cake; let sun = g.sun.xyz; let gn = normalize(v.n);
    var alb = col; var ro = .6; var sheen = .2; var ao = 1.; var wet = cake4.w * .35; let skin = k < .5 || (k > 4.5 && k < 5.5);
    if (m.col2.w > .5 && (q.y > .99 || abs(q.x) > .232)) { discard; } // your own body seen from inside: only what hangs below the eyes
    if (skin) {
        alb = vec3f(.545, .350, .250) * (1. + .07 * (vn3(q * 30.) * .5 + vn3(q * 90.) * .3)); ro = .52; sheen = .5;
        if (k < .5 && dist < 1.6) { // hand: knuckle folds, nails, a pinker palm
            alb = mix(alb, vec3f(.68, .40, .29), ss(.0, .8, -ln.z) * .7); let f = ss(1.6, .4, dist);
            let cr = sin(q.y * 520. + vn3(q * 120.) * 3.) * ss(.3, .9, abs(ln.z)) * ss(.10, .115, q.y); n = normalize(n + vgrad(q * 560., .5) * .035 * f + vec3f(0., cr * .05 * f, 0.));
            ao *= 1. - .10 * f * ss(.4, 1., cr); let na = ss(.35, .65, v.t.y); alb = mix(alb, vec3f(.74, .48, .40), na * .7); ro = mix(ro, .24, na); if (na > .5) { n = gn; }
        }
        let nl = dot(n, sun); alb *= mix(vec3f(1.), vec3f(1.10, .96, .91), ss(.45, .0, nl) * ss(-.4, .1, nl)); // light bleeds red across the terminator
    } else if (k < 1.5) { // neoprene with a panel seam
        let x = abs(q.x) + .05 * sin(q.y * 9.); alb = mix(col, col2, ss(.115, .12, x) * step(.95, q.y)); alb *= 1. - .45 * exp(-pow((x - .1175) * 300., 2.)); n = normalize(n + vgrad(q * vec3f(24., 12., 24.), .5) * .045); ro = .48; sheen = .5;
    } else if (k > 3.5 && k < 4.5) { // straw hat
        let r = length(q.xz - vec2f(0., .004)); let a = atan2(q.x, q.z); let w = sin(r * 900. + q.y * 700.) * sin(a * 120. + floor(r * 143.) * PI); alb = vec3f(.66, .50, .27) * (1. + .22 * w * ss(3., .5, dist)); ro = .8; sheen = .4; if (abs(q.y - 1.705) < .014 && r < .125) { alb = col * 1.2; }
    } else if (k > 5.5 && k < 6.5) { alb = vec3f(.10, .055, .030) * (1. + .5 * vn3(q * vec3f(160., 30., 160.))); ro = .5; sheen = .6; } // hair
    else if (k > 6.5 && k < 7.5) { // glass
        let e = normalize(g.cam.xyz - p);
        return vec4f(fogged(sky_full(reflect(-e, n), 0.) * vec3f(.42, .36, .32) * (.35 + .65 * pow(1. - max(dot(n, e), 0.), 3.)) + g.sun_c.rgb * ggx(max(dot(n, normalize(e + sun)), 0.), .12) * .05, p), 1.);
    } else if (k > 7.5 && k < 8.5) { let a = vn3(q * vec3f(3., 60., 60.)) + .5 * vn3(q * vec3f(9., 190., 190.)); alb = mix(col, col2, .5 + .5 * a); n = normalize(n + vgrad(q * vec3f(4., 70., 70.), .5) * .07); ro = .85; ao = v.t.y; } // weathered wood
    else if (k > 8.5 && k < 9.5) { let a = vn3(q * 7.); let b = vn3(q * 31.); alb = col * (.8 + .25 * a + .2 * b); n = normalize(n + vgrad(q * 7., .5) * .10 + vgrad(q * 31., .5) * .08); ro = .75; ao = v.t.y; let w = ss(.45, .1, p.y - g.sea.x); alb *= 1. - .45 * w; wet = max(wet, w * .7); } // rock
    else if (k > 10.5 && k < 11.5) { ro = .30; } // metal
    else if (k > 11.5 && k < 12.5) { ro = .32; sheen = .4; } // bucket plastic
    else if (k > 14.5 && k < 15.5) { alb = vec3f(.86, .83, .74); let s = abs(q.x); if (s < .018) { alb = col; } else if (abs(s - .05) < .008) { alb = col2; } if (abs(q.y - .62) < .10) { alb = mix(alb, col2, step(.5, fract(q.y * 22.))); } ro = .18; } // surfboard
    else { alb = col2; ro = .6; }
    var sh = sun_shadow(p, gn, frag); var hg = -9.; var za = -9.;
    if (on_square(p) && dist < 14.) {
        hg = height(p.xz); if (p.z < WZ1 - .1 && sea_b(p.xz).r > .002) { za = sea_a(p.xz).r; } if (p.y - hg < .5 && sh > .01) { sh = min(sh, ground_shadow(p + gn * .006, .5, 1.1)); }
        ao *= mix(.55, 1., ss(.0, .12, p.y - hg)); wet = max(wet, ss(.10, .0, p.y - za) * .8);
    }
    ao *= mix(.62, 1., n.y * .5 + .5);
    var c = shade_mat(p, n, alb * (1. - .22 * wet), ao, sh, ro, sheen, wet * .8);
    // sand that stuck: palms and fingertips first, then a crust broken along the creases
    var cake = 0.;
    if (cake4.x > 0.) {
        let a = vn3(q * 60. + cake4.z) * .34 + vn3(q * 210.) * .34 + vn3(q * 720.) * .42; let lv = mix(-.95, .55, cake4.x) + cake4.y * (ss(-.35, .75, -ln.z) * .52 - .46 + ss(.09, .17, q.y) * .24) * ss(0., .3, cake4.x);
        let d = abs(foot.dx) + abs(foot.dy); let gq = grain_space(q) / max(.00042, d.x + d.y + d.z); let r0 = h31(floor(gq)) * .7 + h31(floor(gq * .41 + 9.)) * .3; cake = ss(r0 - .10, r0 + .10, ss(-.34, .42, a + lv)) * ss(0., .06, cake4.x);
        if (cake4.w > 0.) { cake = mix(cake, ss(-.42, .22, vn3(q * 38. + cake4.z) * .6 + vn3(q * 95.) * .35 + vn3(q * 300.) * .12 + lv + .10), cake4.w); }
    }
    if (skin && (k > 4. || sets)) { let low = ss(.09, .0, p.y - hg) * step(-8., hg) * step(za, p.y); cake = max(cake, ss(.12, .3, vn3(q * 220.) * .6 + low * .9 - .35) * step(cake4.y, .5)); }
    if (cake > 0.) { let z = grain_normal(q * 1.7, Foot(foot.dx * 1.7, foot.dy * 1.7), gn, dist, .8); c = mix(c, shade_sand(p, gn, mix(mix(.10, .35, cake4.y), .97, cake4.w), .9, sh, cake4.w * .35, z), cake * .92); }
    return vec4f(fogged(c, p), 1.);
}
@fragment fn fs_grass(v: GrassV) -> @location(0) vec4f {
    let e = normalize(g.cam.xyz - v.p); let alb = mix(vec3f(.10, .125, .040), vec3f(.40, .33, .15), clamp(v.k + v.u.y * .5 - .1, 0., 1.)); let up = vec3f(0., 1., 0.); let sh = sun_shadow(v.p, up, v.pos.xy); let tr = pow(max(dot(-e, g.sun.xyz), 0.), 2.);
    return vec4f(fogged(alb * (g.sun_c.rgb * sh * (.45 + .9 * tr) / PI + ambient(up, .35 + .65 * v.u.y)), v.p), 1.);
}
@fragment fn fs_sky(v: SkyV) -> @location(0) vec4f {
    let d = normalize(v.d); return vec4f(sky_full(d, 0.) + g.sun_c.rgb * smoothstep(.99962, .99985, dot(d, g.sun.xyz)) * 10., 1.);
}
