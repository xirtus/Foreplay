// what a ray that leaves the water sees: the dunes round it, or the sky
fn mirrored(p: vec3f, d: vec3f) -> vec3f {
    var t = 1.2; var was = 0.;
    for (var i = 0; i < 26; i++) {
        let q = p + d * t; if (q.y < quick_height(q.xz, .5 + t * .06)) {
            var a = was; var b = t; for (var k = 0; k < 5; k++) { let m = .5 * (a + b); let r = p + d * m; if (r.y < quick_height(r.xz, .5 + m * .06)) { b = m; } else { a = m; } }
            let r = p + d * b; let h = ground(r.xz, .6 + b * .05); let n = normalize(vec3f(-h.y, 1., -h.z)); let w = place(r.xz); let c = g.sand.rgb * mix(1., .36, damp(r.xz, w.z) * w.w);
            let sh = shade_above(r.xz, 0., .5); let o = c * (g.sun_c.rgb * sh * max(dot(n, g.sun.xyz), 0.) + sky_light(n) / PI); return mix(o, haze_color(d), 1. - exp(-g.sun_c.w * b));
        }
        was = t; t *= 1.24; t += .12;
    }
    return sky_full(d);
}
fn water(p: vec3f, deep_: f32, view: vec3f, dist: f32, px: f32, pix: vec2f) -> vec3f {
    let x = p.xz; let t = g.eye.w; var s = vec2f(0.);
    // the wind's own small waves, less in the lee of the banks and none at the very edge
    for (var i = 0; i < 3; i++) { let l = 1.9 / pow(2.9, f32(i)); let w = smoothstep(l * .4, l * .05, px); if (w <= 0.) { continue; } let n = noise(x / l - g.wind.xy * t * (.10 + .09 * f32(i)) / l * vec2f(1., 1.) + f32(i) * .3); s += (n.xy - .5) * w * .030; }
    s *= smoothstep(0., .08, deep_) * (.35 + .9 * noise(x / 3.7 + t * .02).z);
    if (in_drift(x)) { s += cubic_of(skin_t, (x - g.drift.xy) / g.drift.z, g.drift.z / f32(textureDimensions(skin_t).x)).yz; }
    let n = normalize(vec3f(-s.x, 1., -s.y)); var r = reflect(-view, n); r.y = max(abs(r.y), .004); r = normalize(r); let f = .02 + .98 * pow(1. - sat(dot(n, view)), 5.);
    let sh = shade_above(x, 0., px) * sun_open(p, vec3f(0., 1., 0.), pix); let open = mix(.25, 1., sky_open(p, vec3f(0., 1., 0.), pix)); let way = deep_ * 2.2;
    // the bed, with the light that the waves gather on it
    let y = x + s * deep_ * 3.; let e = noise(y / .37 + t * .03).xy - .5; let e2 = noise(y / .29 - t * .04 + .5).zw - .5; let lines = pow(sat(1. - length(e + e2) * 2.1), 5.) * 1.6; let bed = g.sand.rgb * vec3f(.42, .40, .42) * (.75 + .5 * grainy(y, 1.7, px).x);
    let light = g.sun_c.rgb * max(g.sun.y, 0.) * sh * (1. + (lines - .3) * smoothstep(.02, .15, deep_) * smoothstep(.03, .004, px)) + g.above.rgb * open;
    let loose = skin(x).y; let silt = 1. - exp(-way * (1.6 + 9. * loose)); let body = (bed * exp(-way * vec3f(1.1, .75, .9)) * (1. - silt) + g.sand.rgb * vec3f(.34, .40, .52) * silt) * light / PI;
    let h = normalize(view + g.sun.xyz); let glint = pow(sat(dot(n, h)), 700.) * 16. * sh;
    return mix(body, mirrored(p, r) * mix(.4, 1., open), f) + g.sun_c.rgb * glint * f * 3.;
}
