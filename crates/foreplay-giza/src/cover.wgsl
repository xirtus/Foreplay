// fields in long strips off the canals, palms' shade left to the trees themselves
struct Crop { c: vec3f, s: vec2f }
fn fields(x: vec2f, px: f32) -> Crop {
    let a = .32 + (noise(x / 3900.).x - .5) * .5; let r = mat2x2f(cos(a), sin(a), -sin(a), cos(a)); let bent = noise(x / 5200.).xy; let q = r * x + (bent - .5) * 110.; let big = vec2f(310., 178.); let b = floor(q / big); let turn = h21(b + 3.) > .5; var u = q - b * big; if (turn) { u = u.yx; }
    let wide_ = 14. + 22. * h21(b + 9.); let k = floor(u.x / wide_); let f = u.x / wide_ - k; let id = h21(b * 7.1 + k); let len = select(big.y, big.x, turn); let half_ = floor(u.y / (len * (.35 + .3 * id))); let own = h21(vec2f(id * 91., half_ + 5.)); let own2 = h21(vec2f(own * 77., 2.));
    let mud = mix(vec3f(.115, .082, .055), vec3f(.175, .128, .086), noise(x / 37.).x) * (.85 + .3 * grainy(x, 2.3, px).x); let go = realm.when.z; var c = mud; var s = vec2f(0.);
    let row = sin(u.x * 2. * PI / .75) * smoothstep(.35, .06, px); let leaf = grainy(x, .9, px); let when = go - .25 * (own2 - .5);
    let green = mix(mix(vec3f(.070, .112, .034), vec3f(.145, .172, .058), own), vec3f(.205, .195, .085), smoothstep(.70, 1., h21(vec2f(own * 31., 8.)))) * (.7 + .55 * leaf.x); let gold = mix(vec3f(.43, .31, .115), vec3f(.52, .40, .185), own) * (.78 + .4 * leaf.y);
    let sown = own2 > .22; if (sown && when > 0.) { c = mix(mud, green, smoothstep(.1, .75, when) * (.62 + .38 * row)); c = mix(c, gold, smoothstep(1.15, 1.8, when)); }
    if (go < 0.) { let crack = grainy(x, 5.7, px); c = mix(c * 1.25, vec3f(.36, .27, .16) * (.8 + .3 * leaf.y), sat(-go) * select(0., .55, own > .35)); c *= 1. - .35 * smoothstep(.60, .66, crack.x) * smoothstep(.12, .02, px); }
    // banks between the strips, and ditches round the blocks
    let bank = 1. - smoothstep(.5, 1.1, min(f, 1. - f) * wide_ - px * .3); let v = min(u.y, len - u.y); let ditch = 1. - smoothstep(1.2, 2.6, min(v, min(u.x, select(big.x, big.y, turn) - u.x)) - px * .3);
    c = mix(c, mud * 1.35, bank * .7 * smoothstep(9., 1., px)); c = mix(c, vec3f(.070, .088, .040), ditch * .8 * smoothstep(14., 2., px)); s += vec2f(row, 0.) * .10;
    return Crop(c, s);
}
fn mirrored(p: vec3f, d: vec3f) -> vec4f { // the pyramids in the water
    var near = 1e6; var o = vec4f(0.);
    for (var i = 0; i < 9; i++) { let t = realm.tombs[i]; if (t.size.y < .5) { continue; } let r = through_pyramid(t, p, d); if (r.y <= r.x || r.x <= 0. || r.x >= near) { continue; } near = r.x;
        let q = p + d * r.x - t.at.xyz; let s = t.at.w / t.size.x; var n = vec3f(0., 1., 0.); if (q.y < t.size.y - .5) { n = select(vec3f(0., s, sign(q.z)), vec3f(sign(q.x), s, 0.), abs(q.x) > abs(q.z)); } n = normalize(n);
        let c = mix(vec3f(.47, .36, .235), vec3f(.76, .70, .58), t.size.w) * (.9 + .2 * noise(vec2f(q.x + q.z, q.y * 3.) / 21.).x); o = vec4f(c * (g.sun_c.rgb * max(dot(n, g.sun.xyz), 0.) + sky_light(n) / PI), 1.); let k = 1. - exp(-g.sun_c.w * near); o = vec4f(mix(o.rgb, haze_color(d), k), 1.); }
    return o;
}
fn water(p: vec3f, deep_: f32, view: vec3f, dist: f32, px: f32) -> vec3f {
    let t = realm.river.w; let x = p.xz; let calm = smoothstep(0., 1.4, deep_); let e = vec2f(.02, .013) * t; var s = vec2f(0.);
    for (var i = 0; i < 4; i++) { let l = 23. / pow(2.7, f32(i)); let w = smoothstep(l * .5, l * .08, px); if (w <= 0.) { continue; } let n = noise(x / l + e * (2.3 + f32(i)) * vec2f(1., select(-1., 1., i % 2 == 0))); s += (n.xy - .5) * w * .055 * (.5 + noise(x / 330. + t * .004).z); }
    s *= calm; let n = normalize(vec3f(s.x, 1., s.y)); var r = reflect(-view, n); r.y = abs(r.y); let f = .02 + .98 * pow(1. - sat(dot(n, view)), 5.); let rough = smoothstep(.05, 3., px) * .02;
    var up = sky_full(normalize(r + vec3f(0., rough, 0.))); let m = mirrored(p, r); up = mix(up, m.rgb, m.a);
    let shade = sun_past(p); let silty = mix(vec3f(.060, .070, .040), vec3f(.165, .105, .058), realm.when.y); let light = g.sun_c.rgb * max(g.sun.y, 0.) * shade + g.above.rgb; let bed = vec3f(.13, .095, .062) * exp(-deep_ * vec3f(1.6, 1.3, 1.9)); let body = (silty * (1. - exp(-deep_ * 2.2)) + bed) * light / PI * 1.15;
    let h = normalize(view + g.sun.xyz); let glint = pow(sat(dot(n, h)), mix(900., 160., smoothstep(.0, 2., px))) * 14.; return mix(body, up, f) + g.sun_c.rgb * shade * glint * f * 4.;
}
