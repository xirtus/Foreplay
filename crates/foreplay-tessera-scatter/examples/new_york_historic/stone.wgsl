        case 40u: {                                            // granite; a: 0 grey, 1 tan steps, 2 buff of the bridge, 4 pink Stony Creek, 5 red Missouri
            var lo = vec3f(0.30, 0.295, 0.285); var hi = vec3f(0.46, 0.45, 0.43);
            if (s.a > 0.5) { lo = vec3f(0.350, 0.305, 0.245); hi = vec3f(0.430, 0.380, 0.315); }
            if (s.a > 1.5) { lo = vec3f(0.270, 0.232, 0.195); hi = vec3f(0.445, 0.395, 0.340); }
            if (s.a > 3.5) { lo = vec3f(0.36, 0.265, 0.225); hi = vec3f(0.47, 0.365, 0.315); }
            if (s.a > 4.5) { lo = vec3f(0.40, 0.255, 0.220); hi = vec3f(0.50, 0.340, 0.295); }
            var c = mix(lo, hi, r);
            // now and then a grey or a rust-coloured stone
            if (s.a < 3.5) {
                c = mix(c, vec3f(0.33, 0.32, 0.30), step(0.86, r2) * 0.7);
                c = mix(c, vec3f(0.36, 0.255, 0.170), step(0.90, r3) * 0.5);
            }
            c *= 0.80 + 0.36 * fbm3(w * 0.9 + r * 7.0);
            // mica, quartz and feldspar up close
            let grain = vnoise(w * 95.0);
            c *= mix(1.0, 0.66 + 0.68 * grain, smoothstep(25.0, 4.0, dist));
            let run = vnoise(vec3f(w.x * 1.7, w.y * 0.10, w.z * 1.7)) * 0.6 + vnoise(vec3f(w.x * 5.0, w.y * 0.3, w.z * 5.0)) * 0.4;
            c *= 1.0 - 0.42 * smoothstep(0.52, 0.80, run) * (1.0 - abs(n0.y));
            c = mix(c, vec3f(0.10, 0.095, 0.085), smoothstep(0.1, -0.7, n0.y) * 0.45);
            c *= 1.0 - 0.45 * s.aux * smoothstep(400.0, 20.0, dist);
            o.albedo = c; o.rough = 0.85;
            let rough_face = select(0.05, 0.42, s.a > 1.5 && s.a < 3.5);
            o.n = bump(w, n0, 3.2, rough_face * smoothstep(220.0, 40.0, dist));
            o.n = bump(w, o.n, 13.0, rough_face * 0.6 * smoothstep(70.0, 10.0, dist));
        }
        case 41u: {                                            // painted steel; a: 1 Brooklyn tan, 2 grey green, 3 black
            var c = vec3f(0.250, 0.170, 0.115);
            if (s.a > 1.5) { c = vec3f(0.13, 0.17, 0.145); }
            if (s.a > 2.5) { c = vec3f(0.03, 0.032, 0.034); }
            c *= 0.86 + 0.26 * fbm3(w * 1.3 + r * 5.0);
            let rust = smoothstep(0.60, 0.80, fbm3(w * vec3f(2.4, 0.9, 2.4) + r * 31.0));
            c = mix(c, vec3f(0.155, 0.060, 0.025), rust * 0.55 * step(s.a, 1.5));
            c = mix(c, c * 0.6, smoothstep(0.0, -0.8, n0.y) * 0.4);
            o.albedo = c; o.rough = 0.50; o.f0 = 0.045;
        }
        case 42u: {                                            // dressed limestone and marble; a: 0 pale limestone, 1 Bedford limestone with soot, 2 grey Tuckahoe marble, 3 Vermont marble, 4 marble kept clean inside, 5 the same in grey
            var c = mix(vec3f(0.62, 0.605, 0.565), vec3f(0.71, 0.695, 0.655), r);
            var soot = 0.35;
            if (s.a > 0.5) { c = mix(vec3f(0.375, 0.340, 0.285), vec3f(0.455, 0.42, 0.36), r); soot = 0.75; }
            if (s.a > 1.5) { c = mix(vec3f(0.44, 0.415, 0.365), vec3f(0.60, 0.565, 0.495), r); c = mix(c, vec3f(0.40, 0.395, 0.385), step(0.72, r2) * 0.6); soot = 0.85; }
            if (s.a > 2.5) { c = mix(vec3f(0.555, 0.560, 0.555), vec3f(0.67, 0.672, 0.665), r); c = mix(c, vec3f(0.53, 0.525, 0.52), step(0.78, r2) * 0.55); soot = 0.55; }
            if (s.a > 3.5) { c = mix(vec3f(0.60, 0.59, 0.56), vec3f(0.72, 0.71, 0.68), r); soot = 0.0; }
            if (s.a > 4.5) { c = mix(vec3f(0.225, 0.235, 0.245), vec3f(0.31, 0.32, 0.33), r); }
            let vein = abs(vnoise(w * vec3f(0.8, 2.4, 0.8) + r * 20.0) - 0.5);
            if (s.a > 1.5) { c *= 0.90 + 0.12 * smoothstep(0.0, 0.09, vein); }
            c *= 0.88 + 0.22 * fbm3(w * 1.5 + r * 5.0);
            let run = vnoise(vec3f(w.x * 4.0, w.y * 0.22, w.z * 4.0)) * vnoise(vec3f(w.x * 1.1, w.y * 0.1, w.z * 1.1) + 5.0);
            c = mix(c, c * vec3f(0.60, 0.575, 0.54), smoothstep(0.25, 0.52, run) * soot * (1.0 - abs(n0.y)));
            c = mix(c, vec3f(0.115, 0.108, 0.10), smoothstep(0.15, -0.7, n0.y) * soot * 0.62);
            c *= 1.0 - 0.28 * s.aux * smoothstep(120.0, 10.0, dist);
            o.albedo = c; o.rough = select(0.75, 0.55, s.a > 1.5);
            o.n = bump(w, n0, 16.0, 0.05 * smoothstep(70.0, 8.0, dist));
        }
        case 43u: {                                            // galvanised rope, a lay of wires
            let twist = 0.5 + 0.5 * sin((w.x + w.z) * 60.0 + w.y * 170.0);
            o.albedo = vec3f(0.40, 0.40, 0.385) * mix(0.9, 0.6 + 0.6 * twist, smoothstep(14.0, 3.0, dist)); o.rough = 0.45; o.metal = 0.35; o.f0 = 0.2;
        }
        case 44u: {                                            // paving; a = 3 asphalt, 1 granite setts, else flagstones
            var c = mix(vec3f(0.27, 0.26, 0.245), vec3f(0.36, 0.35, 0.325), r);
            if (s.a > 2.5 && s.a < 4.5) { c = vec3f(0.070, 0.070, 0.072) * (0.8 + 0.5 * fbm3(w * vec3f(0.35, 1.0, 2.2))); c *= mix(1.0, 0.6 + 0.8 * vnoise(w * 90.0), near); }
            else {
                if (s.a > 4.5) {
                    // flagstones laid in rows
                    let row = floor(w.z / 1.22);
                    let q = vec2f(w.x / 1.52 + 0.5 * (row - 2.0 * floor(row * 0.5)), w.z / 1.22);
                    let id = u32(abs(floor(q.x) * 131.0 + row * 7919.0 + 400000.0));
                    c = mix(vec3f(0.25, 0.245, 0.235), vec3f(0.36, 0.35, 0.33), h1(id));
                    let e = min(min(fract(q.x), 1.0 - fract(q.x)) * 1.52, min(fract(q.y), 1.0 - fract(q.y)) * 1.22);
                    c *= mix(1.0, 0.42 + 0.58 * smoothstep(0.004, 0.014, e), smoothstep(60.0, 12.0, dist));
                }
                c *= 0.78 + 0.4 * fbm3(w * 1.8 + r * 4.0); c *= mix(1.0, 0.8 + 0.4 * vnoise(w * 80.0), near);
            }
            // gum, drips and tyre marks
            c *= 1.0 - 0.28 * smoothstep(0.80, 0.86, vnoise(w * 21.0)) * near;
            c *= 1.0 - 0.10 * smoothstep(0.45, 0.75, fbm3(w * 1.1 + 9.0));
            o.albedo = c * (1.0 - 0.25 * s.aux); o.rough = 0.88;
        }
        case 45u: {                                            // boards gone grey
            let g = fbm3(w * vec3f(14.0, 14.0, 1.8) + r * 11.0);
            var c = mix(vec3f(0.17, 0.135, 0.10), vec3f(0.34, 0.29, 0.235), g);
            c *= 0.8 + 0.4 * h1(u32(abs(floor(w.x / 0.152) * 7.0 + 90000.0)));
            o.albedo = c; o.rough = 0.85;
        }
        case 46u: {                                            // the city behind: a picks the wall, windows drawn in
            let nn = abs(n0);
            let u = select(w.x, w.z, nn.x > nn.z);
            let pitch = 2.3 + 0.9 * r; let floor_h = 3.7 + 0.5 * r2;
            let q = vec2f(fract(u / pitch), fract((w.y - 1.0) / floor_h));
            let cell = vec2f(floor(u / pitch), floor((w.y - 1.0) / floor_h));
            var c = mix(vec3f(0.33, 0.295, 0.245), vec3f(0.45, 0.42, 0.365), r3);
            c = mix(c, vec3f(0.24, 0.135, 0.095), step(0.66, r2) * 0.85);
            c *= 0.80 + 0.32 * fbm3(w * 0.25) ;
            let wall_side = step(nn.y, 0.5);
            // courses, and stones along them
            let course = fract(w.y / 0.62); let k0 = floor(w.y / 0.62);
            let along = fract(u / 1.3 + 0.5 * (k0 - 2.0 * floor(k0 * 0.5)));
            let joint = max(step(course, 0.03), step(along, 0.014)) * smoothstep(90.0, 25.0, dist) * wall_side;
            c *= 1.0 - 0.38 * joint;
            c *= 0.93 + 0.14 * h1(u32(abs(k0) * 71.0 + abs(floor(u / 1.3 + 0.5 * (k0 - 2.0 * floor(k0 * 0.5)))) * 1993.0));
            c = mix(c, c * vec3f(0.55, 0.53, 0.5), smoothstep(0.5, 0.8, vnoise(vec3f(w.x * 1.3, w.y * 0.06, w.z * 1.3))) * 0.45 * wall_side);
            // string courses with their shadows, every fourth floor a deep one
            let deep = step(3.5, cell.y - 4.0 * floor(cell.y * 0.25) + 1.0);
            c *= 1.0 + 0.16 * step(0.955, q.y) * wall_side;
            c *= 1.0 - (0.22 + 0.25 * deep) * step(0.915 - 0.03 * deep, q.y) * step(q.y, 0.955) * wall_side;
            let iw = 0.27; let lo = 0.20; let hi = 0.80;
            let win = step(iw, q.x) * step(q.x, 1.0 - iw) * step(lo, q.y) * step(q.y, hi) * wall_side;
            // lintel, sill and the shadow under it
            let near_w = step(iw - 0.05, q.x) * step(q.x, 1.0 - iw + 0.05) * wall_side;
            c *= 1.0 + 0.20 * near_w * (step(hi, q.y) * step(q.y, hi + 0.075) + step(lo - 0.035, q.y) * step(q.y, lo));
            c *= 1.0 - 0.45 * near_w * step(lo - 0.065, q.y) * step(q.y, lo - 0.035);
            o.rough = 0.85;
            if (win > 0.5) {
                let h = h1(s.seed + u32(abs(cell.x) * 31.0 + abs(cell.y) * 977.0));
                let e = vec2f((q.x - iw) / (1.0 - 2.0 * iw), (q.y - lo) / (hi - lo));
                let reveal = max(step(0.90, e.y), step(0.93, e.x));
                let frame = max(max(step(e.x, 0.07), step(0.86, e.x)), max(step(e.y, 0.03), step(abs(e.y - 0.48), 0.02)));
                let bar = max(frame, step(abs(e.x - 0.465), 0.018));
                c = mix(vec3f(0.018, 0.021, 0.026), vec3f(0.21, 0.20, 0.175), step(0.62, h) * step(0.35 + 0.5 * h, e.y));
                c = mix(c, vec3f(0.16, 0.15, 0.13), bar);
                c *= 1.0 - 0.8 * reveal;
                o.rough = mix(0.10, 0.6, max(bar, reveal)); o.f0 = 0.05;
            }
            // far walls fade into the air
            o.albedo = mix(c, vec3f(0.42, 0.47, 0.54), clamp((dist - 150.0) / 2600.0, 0.0, 0.65));
        }
        case 47u: {                                            // street: asphalt with setts by the kerb lines; a = 1 park lawn, 2 river bank
            var c = vec3f(0.085, 0.084, 0.083) * (0.72 + 0.55 * fbm3(w * 0.6));
            c *= mix(1.0, 0.62 + 0.76 * vnoise(w * vec3f(70.0, 1.0, 70.0)), near);
            c = mix(c, vec3f(0.055), smoothstep(0.55, 0.75, fbm3(w * vec3f(0.07, 0.0, 0.05) + 9.0)) * 0.35);
            let crack = abs(vnoise(w * vec3f(0.7, 0.0, 0.7) + 2.0 * vnoise(w * vec3f(2.1, 0.0, 2.1))) - 0.5);
            c *= 1.0 - 0.45 * smoothstep(0.012, 0.0, crack) * smoothstep(60.0, 10.0, dist);
            if (s.a > 0.5) {
                c = mix(vec3f(0.075, 0.105, 0.030), vec3f(0.125, 0.150, 0.050), fbm3(w * 0.5));
                c *= 0.55 + 0.9 * vnoise(w * vec3f(29.0, 3.0, 29.0));
            }
            if (s.a > 1.5) {
                let up = smoothstep(0.7, 2.1, w.y + 0.8 * fbm3(w * 0.2));
                c = mix(vec3f(0.15, 0.135, 0.11) * (0.6 + 0.8 * fbm3(w * 0.8)), c, up);
            }
            o.albedo = c; o.rough = 0.92;
            o.n = bump(w * vec3f(1.0, 0.0, 1.0), n0, 24.0, 0.12 * smoothstep(50.0, 6.0, dist));
        }
        case 48u: {                                            // enamel and stained glass; a: 1 blue sun field, 2 and 3 the discs of the numerals
            var c = mix(vec3f(0.010, 0.075, 0.125), vec3f(0.020, 0.200, 0.215), vnoise(w * 5.0));
            if (s.a > 1.5) { c = vec3f(0.215, 0.030, 0.060); }
            if (s.a > 2.5) { c = vec3f(0.110, 0.055, 0.180); }
            o.albedo = c * (0.8 + 0.4 * vnoise(w * 9.0)); o.rough = 0.22; o.f0 = 0.05;
        }
        case 49u: {                                            // the hall: 0 painted sky, 1 plaster, 2 carved lunettes, 3 Caen stone, 4 Tennessee marble, 5 Botticino marble
            var c = vec3f(0.70, 0.62, 0.465) * (0.94 + 0.10 * fbm3(w * 1.2));
            o.rough = 0.8;
            if (s.a < 0.5) {
                // paint on tiles laid in broken courses, faded and patched over a century
                let t = atan2(w.z / 18.29, max(w.y - 22.09, 0.0) / 11.81);
                let arc = 18.29 * t - 1.23 * t * t * t;
                let row = floor(arc / 0.31);
                let col = w.x / 0.62 + 0.5 * fract(row * 0.5) * 2.0;
                let age = fbm3(w * 0.22 + 3.0);
                c = mix(vec3f(0.034, 0.128, 0.120), vec3f(0.062, 0.205, 0.184), smoothstep(0.25, 0.75, age));
                c = mix(c, vec3f(0.098, 0.165, 0.135), 0.55 * smoothstep(0.55, 0.80, fbm3(w * 0.55 + 21.0)));
                c *= 0.88 + 0.22 * vnoise(vec3f(floor(col), row, 1.0) * 1.7);
                let g = min(abs(fract(col + 0.5) - 0.5) * 0.62, abs(fract(arc / 0.31 + 0.5) - 0.5) * 0.31);
                c *= 1.0 - 0.42 * smoothstep(0.020 + 0.0006 * dist, 0.004, g) * smoothstep(75.0, 18.0, dist);
                // the Milky Way, a broad band of stippled dust; its line as in `nyc_star_chart::milky_way`
                let q = vec2f(w.x + 7.0, arc - 19.0);
                let along = dot(q, vec2f(0.8023, -0.5970));
                let off = (dot(q, vec2f(0.5970, 0.8023)) - 2.2 * sin(along * 0.11)) / 4.6;
                let cloud = exp(-off * off) * smoothstep(0.30, 0.68, fbm3(vec3f(w.x, arc, 4.0) * 0.42 + 0.8 * fbm3(w * 0.9)));
                var dust = 0.0;
                for (var i = 0; i < 3; i = i + 1) {
                    // three sizes of grain, each on its own turned lattice so that no rows show
                    let turn = 0.5 + 1.1 * f32(i);
                    let at = vec2f(w.x * cos(turn) - arc * sin(turn), w.x * sin(turn) + arc * cos(turn)) / (0.13 + 0.06 * f32(i));
                    let id = vec2i(floor(at));
                    let h = vec3f(h3(vec3i(id, i)), h3(vec3i(id, i + 10)), h3(vec3i(id, i + 20)));
                    dust += smoothstep(0.24, 0.10, length(fract(at) - 0.2 - 0.6 * h.xy)) * step(1.0 - 0.75 * cloud, h.z);
                }
                c += vec3f(0.30, 0.275, 0.20) * (0.10 * cloud + 0.80 * min(dust, 1.0));
                o.rough = 0.62;
            }
            if (s.a > 1.5 && s.a < 2.5) { c = vec3f(0.62, 0.585, 0.53) * (0.90 + 0.16 * fbm3(w * 2.0)); }
            if (s.a > 2.5 && s.a < 3.5) {
                c = mix(vec3f(0.600, 0.485, 0.335), vec3f(0.650, 0.530, 0.372), r);
                c *= 0.92 + 0.16 * fbm3(w * vec3f(1.4, 5.0, 1.4) + r * 9.0);
                c *= 1.0 - 0.30 * s.aux * smoothstep(40.0, 4.0, dist);
                o.rough = 0.62;
            }
            if (s.a > 3.5) {
                let pink = s.a < 4.5;
                let q = w * 1.1 + r * 17.0;
                // clouded, with a few thin broken veins that run one way in each slab
                let u = q * vec3f(0.5, 0.9, 0.5) + 0.7 * vec3f(fbm3(q * 1.3), fbm3(q * 1.3 + 7.0), fbm3(q * 1.3 + 13.0));
                let vein = abs(vnoise(u * 1.6) - 0.5);
                c = select(mix(vec3f(0.59, 0.505, 0.385), vec3f(0.66, 0.575, 0.450), r), mix(vec3f(0.515, 0.430, 0.360), vec3f(0.605, 0.515, 0.440), r), pink);
                c *= 0.86 + 0.26 * fbm3(q * 1.6);
                c = mix(c, c * vec3f(0.72, 0.62, 0.56), smoothstep(0.018, 0.0, vein) * 0.6 * smoothstep(0.40, 0.62, vnoise(q * 0.9 + 5.0)));
                c *= 1.0 - 0.30 * s.aux * smoothstep(30.0, 3.0, dist);
                o.rough = select(0.30, 0.10 + 0.07 * vnoise(w * 3.0), pink && n0.y > 0.9);
                o.f0 = 0.05;
            }
            o.albedo = c;
        }
        case 50u: {                                            // what shines: 0 daylight behind panes, 1 lit rooms, 2 bulbs, 3 opal glass, 4 street globes by day
            o.albedo = vec3f(0.78, 0.76, 0.70); o.rough = 0.25; o.f0 = 0.05;
            if (s.a < 0.5) { o.glow = vec3f(1.75, 1.95, 2.20) * (0.80 + 0.30 * smoothstep(-0.3, 1.0, sin(w.y * 0.25 + 1.2) + 0.4 * fbm3(w * 0.3))); }
            else if (s.a < 1.5) { let q = fbm3(vec3f(w.x * 0.7, w.y * 0.35, w.z * 0.7)); o.glow = vec3f(1.05, 0.62, 0.27) * (0.25 + 1.1 * q * q * 1.8); }
            else if (s.a < 2.5) { o.glow = vec3f(5.2, 3.9, 2.25); }
            else if (s.a > 4.5) { o.glow = vec3f(0.42, 0.29, 0.155) * (0.35 + 0.65 * smoothstep(-4.2, -0.4, w.y)) * (0.8 + 0.4 * fbm3(vec3f(w.x, 0.0, w.z) * 0.5)); }
            else if (s.a < 3.5) { o.glow = vec3f(2.05, 1.62, 0.92) * (0.88 + 0.12 * vnoise(w * 7.0)); }
        }
        case 52u: {                                            // red canvas of the awnings
            let stripe = step(0.5, fract(w.x / 0.30));
            o.albedo = mix(vec3f(0.40, 0.022, 0.030), vec3f(0.50, 0.050, 0.055), stripe) * (0.88 + 0.2 * fbm3(w * 1.5)); o.rough = 0.85;
        }
        case 53u: {                                            // gold leaf, never a clean mirror
            o.albedo = vec3f(0.86, 0.58, 0.20) * (0.90 + 0.16 * vnoise(w * 11.0)); o.rough = 0.42; o.metal = 0.45; o.f0 = 0.3;
        }
        case 51u: {                                            // river: long swell under short wind waves
            let e = 0.6;
            let q = w * vec3f(0.55, 0.0, 0.8);
            let hh = fbm3(q); let hx = fbm3(q + vec3f(e, 0.0, 0.0)); let hz = fbm3(q + vec3f(0.0, 0.0, e));
            let q2 = w * vec3f(0.06, 0.0, 0.09);
            let g2 = vec2f(fbm3(q2 + vec3f(e, 0.0, 0.0)) - fbm3(q2), fbm3(q2 + vec3f(0.0, 0.0, e)) - fbm3(q2));
            let k = 1.0 / (1.0 + dist * 0.004);
            o.n = normalize(vec3f((hh - hx) * 0.55 * k - g2.x * 0.10, 1.0, (hh - hz) * 0.55 * k - g2.y * 0.10));
            o.albedo = vec3f(0.030, 0.050, 0.047); o.rough = 0.10; o.f0 = 0.025;
        }
        default:
