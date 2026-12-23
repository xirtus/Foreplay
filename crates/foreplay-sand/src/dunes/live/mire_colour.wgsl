    var gloss = 0.; var smooth_n = vec3f(0., 1., 0.);
    if (by_soak(x)) {
        let own = place(x); let top = skin(x); let shore = h.x - soak.at.w; let wet = damp(x, min(own.z, shore + .06)) * own.w; let soup = top.y; let quick = own.y * smoothstep(.2, .9, wet);
        // wet grains are darker and deeper in colour; where water stands between them they shine
        let g0 = grainy(x, 2.9, px); let g1 = grainy(x, .37, px); let soaked = g.sand.rgb * vec3f(.43, .385, .39) * (.80 + .30 * g0.x + .16 * (g1.y - .5));
        c = mix(c, soaked, wet); c = mix(c, g.sand.rgb * vec3f(.40, .44, .55) * (.90 + .2 * g1.z), sat(quick * .26 + soup * .85));
        // black threads and scraps that the water carried to its edge
        c *= 1. - .35 * smoothstep(.62, .74, g0.w * .6 + g1.w * .4) * smoothstep(.16, .03, abs(shore - .10)) * wet;
        // salt where the last of it dries
        let salt = smoothstep(.05, .30, wet) * smoothstep(.75, .42, wet) * smoothstep(.45, .72, noise(x / 1.9).z * .55 + g1.x * .45); c = mix(c, vec3f(.66, .56, .45), salt * .55);
        // pressed sand opens, drinks its water and looks dry for a moment
        c = mix(c, g.sand.rgb * vec3f(.80, .82, .90), top.w * wet * .75);
        // the skin of quick sand is smooth, with small dimples where water comes up; firm wet sand is grained
        let e = .012 + px; let d0 = grainy(x, .33, px).x; let d1 = vec2f(grainy(x + vec2f(e, 0.), .33, px).x - d0, grainy(x + vec2f(0., e), .33, px).x - d0) / e;
        let dimple = noise(x / 1.35 + .3); let pit = noise(x / .31); let b = smoothstep(.70, .80, pit.x * .7 + dimple.y * .3) * quick * smoothstep(.03, .006, px);
        s = mix(s, h.yz + d1 * mix(.0042, .0011, sat(quick + soup)), wet); s += (pit.yz - .5) * b * .5; c *= 1. - .25 * b;
        air *= 1. - wet; still = mix(still, 1., wet);
        gloss = wet * (.08 + .24 * smoothstep(.72, 1., wet) + .68 * sat(quick * .8 + soup + top.z * 40.)) * (1. - .85 * top.w); smooth_n = normalize(vec3f(-s.x, 1., -s.y));
    }
    // the dry pit gives itself away: loose sand has no ripples and lies a shade paler
    { let r = length(x - soak.pit.xy) / soak.pit.z + (noise(x / 3.1).x - .5) * .3; let k = smoothstep(1.35, .95, r); if (k > 0.) { s = mix(s, h.yz + (s - h.yz) * .15, k); c = mix(c, g.sand.rgb * vec3f(1.04, 1.10, 1.22), k * .55); } }
