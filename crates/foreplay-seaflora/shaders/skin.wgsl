// SPDX-License-Identifier: MPL-2.0
// What the surface of a sea plant looks like close up: relief, veins, bands and crust, all from
// `look` alone, no textures. Fragment stage only. It fades out by itself when it gets too small
// to see. Light, fog and caustics are the caller's.

struct SeaSkin {
    color: vec3<f32>,
    // How much light passes through, 0 to 1.
    thin: f32,
    normal: vec3<f32>,
    // 0 chalk, 1 wet leather.
    gloss: f32,
}

fn sea_hash(p: vec2<f32>) -> f32 {
    var q = fract(p * vec2<f32>(0.1031, 0.1030));
    q += dot(q, q.yx + 33.33);
    return fract((q.x + q.y) * q.x);
}

fn sea_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(sea_hash(i), sea_hash(i + vec2<f32>(1.0, 0.0)), u.x),
        mix(sea_hash(i + vec2<f32>(0.0, 1.0)), sea_hash(i + vec2<f32>(1.0, 1.0)), u.x),
        u.y,
    );
}

// Soft cloudy noise with no grain along the axes, 0 to 1.
fn sea_soft(p: vec2<f32>) -> f32 {
    let a = vec2<f32>(p.x * 0.80 - p.y * 0.60, p.x * 0.60 + p.y * 0.80);
    let b = vec2<f32>(p.x * 0.28 + p.y * 0.96, p.y * 0.28 - p.x * 0.96) * 2.1 + 3.7;
    let c = vec2<f32>(p.x * 0.91 + p.y * 0.41, p.y * 0.91 - p.x * 0.41) * 4.3 + 8.1;
    return sea_noise(a) * 0.5 + sea_noise(b) * 0.3 + sea_noise(c) * 0.2;
}

// Round nubs, one in most cells of 4 mm, each somewhere else in its cell.
fn sea_nub(p: vec2<f32>) -> f32 {
    let q = p * 250.0 + 0.5 * vec2<f32>(sea_noise(p * 60.0), sea_noise(p.yx * 60.0));
    let i = floor(q);
    let at = vec2<f32>(0.22) + 0.56 * vec2<f32>(sea_hash(i), sea_hash(i + 17.0));
    let size = 0.02 + 0.26 * sea_hash(i + 31.0);
    return step(0.09, size) - step(0.09, size) * smoothstep(size * 0.3, size, length(q - i - at));
}

// Height in metres at `p` metres along and across. `kind` as in mesh.rs `Skin`.
fn sea_relief(kind: i32, p: vec2<f32>, age: f32) -> f32 {
    switch kind {
        case 0: {
            // long wrinkles that run beside the middle, fork and end, with pits between
            let bend = sea_noise(p * vec2<f32>(28.0, 40.0)) * 5.0 + sea_noise(p * vec2<f32>(70.0, 210.0)) * 2.2;
            let ridge = 1.0 - abs(sin(p.y * 330.0 + bend));
            let broken = smoothstep(0.15, 0.7, sea_noise(p * vec2<f32>(85.0, 260.0) + 9.0));
            return 0.0016 * ridge * broken + 0.0006 * sea_soft(p * 60.0);
        }
        case 1: { return 0.0005 * sea_noise(p * vec2<f32>(60.0, 500.0)); }
        case 2: { return 0.00012 * sea_noise(p * vec2<f32>(500.0, 900.0)); }
        case 3: {
            let crust = smoothstep(0.80 - age * 0.45, 1.0 - age * 0.40, sea_soft(p * vec2<f32>(130.0, 260.0)));
            return 0.00002 * sin(p.y * 4200.0) + 0.00035 * crust * (0.6 + 0.4 * sea_soft(p * 900.0)) + 0.00025 * sea_soft(p * vec2<f32>(60.0, 160.0));
        }
        case 4: { return 0.00035 * sea_noise(p * 900.0) + 0.0005 * sea_noise(p * 260.0); }
        case 5: { return 0.0022 * sea_noise(p * 75.0) + 0.0008 * sea_noise(p * 210.0) + 0.0002 * sea_noise(p * 800.0); }
        case 6: { return 0.0004 * sin(p.x * 1050.0) + 0.0002 * sea_noise(p * 900.0); }
        case 7: { return 0.0022 * sea_soft(p * vec2<f32>(16.0, 48.0)) + 0.0004 * sea_soft(p * vec2<f32>(70.0, 190.0)); }
        case 8: { return -0.0006 * exp(-abs(p.y) * 3500.0) + 0.0001 * sea_noise(p * 1500.0); }
        case 10: { return 0.0009 * sea_nub(p) + 0.0010 * sea_noise(p * 55.0); }
        default: { return 0.0; }
    }
}

// `at` is the world position; `normal` must already face the eye.
fn sea_skin(look: vec4<f32>, color: vec4<f32>, normal: vec3<f32>, at: vec3<f32>) -> SeaSkin {
    let dx = dpdx(at);
    let dy = dpdy(at);
    let px = dpdx(look.xy);
    let py = dpdy(look.xy);
    let kind = i32(floor(look.z + 0.004));
    let age = clamp(look.z - f32(kind), 0.0, 1.0);
    let p = look.xy;
    // how much skin one pixel covers, against the size of what is on it
    let pixel = max(length(px), length(py));
    let sizes = array<f32, 11>(0.0045, 0.004, 0.002, 0.0011, 0.002, 0.006, 0.002, 0.010, 0.001, 0.001, 0.003);
    let seen = 1.0 - smoothstep(0.35, 1.1, pixel / sizes[clamp(kind, 0, 10)]);

    var c = color.rgb;
    var thin = color.a;
    var gloss = 0.55;
    var n = normal;
    if seen > 0.0 {
        // the slope of the relief, laid on the surface without tangents
        let h = sea_relief(kind, p, age);
        let hx = (sea_relief(kind, p + px, age) - h) * seen;
        let hy = (sea_relief(kind, p + py, age) - h) * seen;
        let r1 = cross(dy, normal);
        let r2 = cross(normal, dx);
        let det = dot(dx, r1);
        let slope = (r1 * hx + r2 * hy) * sign(det);
        n = normalize(max(abs(det), 1e-14) * normal - slope);
    }
    let speck = sea_noise(p * 700.0);
    switch kind {
        case 0: {
            let ridge = sea_relief(0, p, age) / 0.0016;
            c *= 1.0 + (0.4 - ridge) * 0.16 * seen;
            thin *= 1.0 - 0.25 * ridge * seen;
            // white lace of moss animals and rust on old blades
            let q = p + 0.012 * vec2<f32>(sea_noise(p * 60.0), sea_noise(p.yx * 60.0 + 7.0)) + vec2<f32>(p.y, -p.x) * 0.5;
            let lace = smoothstep(0.88 - age * 0.32, 0.95 - age * 0.32, sea_noise(q * 31.0) * 0.55 + sea_noise(q.yx * 97.0 + 3.0) * 0.3 + sea_noise(q * 390.0) * 0.15);
            c = mix(c, vec3<f32>(0.30, 0.265, 0.175) * (0.75 + 0.5 * speck), lace * step(0.3, age) * 0.75);
            thin *= 1.0 - 0.7 * lace * step(0.3, age);
            gloss = 0.7;
        }
        case 1: { c *= 0.8 + 0.4 * sea_noise(p * vec2<f32>(45.0, 400.0)); gloss = 0.5; }
        case 2: { c *= 0.92 + 0.16 * sea_noise(p * 300.0); gloss = 0.85; }
        case 3: {
            let crust = smoothstep(0.80 - age * 0.45, 1.0 - age * 0.40, sea_soft(p * vec2<f32>(130.0, 260.0)));
            c *= 1.0 + 0.07 * sin(p.y * 4200.0) * seen;
            c *= 0.80 + 0.4 * sea_soft(p * vec2<f32>(40.0, 300.0));
            // a soft brown fur of tiny algae first, then pale crust in the middle of it
            let fur = smoothstep(0.62 - age * 0.45, 0.85 - age * 0.35, sea_soft(p * vec2<f32>(130.0, 260.0)));
            c = mix(c, vec3<f32>(0.105, 0.080, 0.035) * (0.7 + 0.6 * speck), fur * 0.65);
            c = mix(c, vec3<f32>(0.30, 0.235, 0.165) * (0.6 + 0.6 * speck), crust * 0.7);
            thin *= 1.0 - 0.45 * fur - 0.35 * crust;
            gloss = 0.6 * (1.0 - 0.7 * fur);
        }
        case 4: { c *= 0.78 + 0.44 * sea_noise(p * 520.0); c = mix(c, vec3<f32>(0.45, 0.46, 0.38), smoothstep(0.72, 0.9, sea_noise(p * 330.0 + 4.0)) * age * 0.6); gloss = 0.2; }
        case 5: {
            // two cells thick here, four there
            let cells = sea_noise(p * 95.0) * 0.6 + sea_noise(p * 420.0) * 0.4;
            c *= 0.72 + 0.56 * cells;
            thin *= 0.75 + 0.5 * (1.0 - cells);
            gloss = 0.45;
        }
        case 6: {
            let wide = 0.5 + 0.5 * sea_noise(vec2<f32>(floor(p.x * 167.0), 3.0));
            let band = smoothstep(0.35, 0.95, sin(p.x * 1050.0 + sea_noise(p * 120.0) * 1.6)) * wide;
            let show = 1.0 - smoothstep(0.3, 0.9, pixel / 0.006);
            c *= 0.85 + 0.3 * sea_noise(p * vec2<f32>(260.0, 60.0));
            c = mix(c, vec3<f32>(0.40, 0.40, 0.31), mix(0.32, 0.12 + band * 0.7, show));
            thin *= 1.0 - 0.5 * band;
            gloss = 0.25;
        }
        case 7: {
            // flesh of uneven thickness, with dark streaks along the way it grew
            let flesh = sea_soft(p * vec2<f32>(9.0, 34.0));
            c *= 0.70 + 0.6 * flesh;
            thin *= 0.72 + 0.56 * flesh;
            let streak = smoothstep(0.62, 0.74, sea_soft(p * vec2<f32>(55.0, 150.0) + 5.0));
            c *= 1.0 - 0.45 * streak * seen;
            thin *= 1.0 - 0.55 * streak * seen;
            // small round colonies of moss animals on old ends
            let lace = smoothstep(0.80 - age * 0.25, 0.86 - age * 0.25, sea_soft(p * 38.0 + 2.0));
            c = mix(c, vec3<f32>(0.28, 0.25, 0.18) * (0.7 + 0.5 * speck), lace * step(0.25, age) * 0.7);
            thin *= 1.0 - 0.7 * lace * step(0.25, age);
            gloss = 1.0 - 0.6 * lace * step(0.25, age);
        }
        case 8: {
            c *= 1.0 - 0.45 * exp(-abs(p.y) * 2600.0) * seen;
            // the dark dots are pores with a tuft of hair
            c *= 1.0 - 0.5 * smoothstep(0.8, 0.9, sea_noise(p * 1100.0)) * seen;
            c = mix(c, vec3<f32>(0.40, 0.38, 0.30), smoothstep(0.80, 0.92, sea_noise(p * 260.0 + 2.0)) * age * 0.7);
            gloss = 0.6;
        }
        case 10: {
            let nub = sea_nub(p);
            c *= 0.80 + 0.35 * sea_noise(p * 48.0);
            c = mix(c, c * 1.8 + vec3<f32>(0.03, 0.015, 0.012), nub * 0.5 * seen);
            gloss = 0.8;
        }
        default: { gloss = 0.3; }
    }
    return SeaSkin(c, thin, n, gloss);
}

// Light on a sea plant: soft flesh full of water under a wet film. `eye` and `to_sun` point away
// from the surface; `sun` is the colour of the light, `lit` how much of it is not in shadow;
// `above` and `below` are the light of the water overhead and underfoot.
fn sea_light(s: SeaSkin, eye: vec3<f32>, to_sun: vec3<f32>, sun: vec3<f32>, lit: f32, above: vec3<f32>, below: vec3<f32>) -> vec3<f32> {
    let n = s.normal;
    let side = dot(n, to_sun);
    // light creeps through the flesh and round the edge of the shade, and comes out more coloured
    let hard = max(side, 0.0);
    let soft = max((side + 0.45) / 1.45, 0.0);
    let hue = s.color / max(max(s.color.r, max(s.color.g, s.color.b)), 1e-4);
    let deep = s.color * mix(vec3<f32>(1.0), hue, 0.6);
    let up = n.y * 0.5 + 0.5;
    let front = mix(below, above, up);
    let behind = mix(above, below, up);
    var c = s.color * (sun * lit * hard * 0.75 + front) + deep * sun * lit * (soft * soft - hard * hard * 0.4) * 0.6;
    // what crosses the blade keeps only the blade's own colour, and is strongest towards the sun
    let ahead = pow(max(dot(-eye, to_sun), 0.0), 3.0);
    let glow = mix(s.color * 2.2, hue * 0.145, s.thin) * s.thin;
    c += glow * (sun * mix(0.18, 1.0, lit) * (max(-side, 0.0) * (0.75 + 1.3 * ahead) + 0.10) + behind * 0.9);
    // the film of slime: a tight glint inside a wide sheen
    let h = normalize(eye + to_sun);
    let d = max(dot(n, h), 0.0);
    let edge = pow(1.0 - max(dot(n, eye), 0.0), 4.0);
    let wet = 0.035 * pow(d, 12.0) + 0.40 * pow(d, 150.0);
    c += sun * lit * wet * s.gloss * smoothstep(-0.05, 0.15, side) * (0.35 + edge);
    c += mix(below, above, reflect(-eye, n).y * 0.5 + 0.5) * (0.02 + 0.16 * edge) * s.gloss;
    return c;
}
