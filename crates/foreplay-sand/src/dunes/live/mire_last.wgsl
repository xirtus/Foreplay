    if (gloss > .01) {
        z.glint *= 1. - smoothstep(.02, .12, gloss);
        let r = reflect(-view, smooth_n); let up = normalize(vec3f(r.x, max(r.y, .02), r.z)); let f = .022 + .9 * pow(1. - sat(dot(smooth_n, view)), 5.); let seen = mix(sky_at(up), mirrored(v.p + vec3f(0., .02, 0.), up), step(.35, gloss));
        o = mix(o, seen * mix(.35, 1., ao), f * gloss); let hv = normalize(view + g.sun.xyz); let k = mix(60., 420., gloss); o += sun * pow(sat(dot(smooth_n, hv)), k) * (k + 8.) / 25. * f * gloss;
    }
