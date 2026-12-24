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
            return 0.0011 * ridge * ridge * broken + 0.0003 * sea_noise(p * 800.0);
        }
        case 1: { return 0.0005 * sea_noise(p * vec2<f32>(60.0, 500.0)); }
        case 2: { return 0.00012 * sea_noise(p * vec2<f32>(500.0, 900.0)); }
        case 3: {
            let crust = smoothstep(0.75 - age * 0.75, 0.95 - age * 0.55, sea_noise(p * 420.0) * 0.6 + sea_noise(p * 1300.0) * 0.4);
            return 0.00006 * sin(p.y * 6500.0) + 0.0006 * crust * step(0.02, age);
        }
        case 4: { return 0.00035 * sea_noise(p * 900.0) + 0.0005 * sea_noise(p * 260.0); }
        case 5: { return 0.0022 * sea_noise(p * 75.0) + 0.0008 * sea_noise(p * 210.0) + 0.0002 * sea_noise(p * 800.0); }
        case 6: { return 0.0004 * sin(p.x * 1050.0) + 0.0002 * sea_noise(p * 900.0); }
        case 7: { return 0.0004 * sea_noise(p * vec2<f32>(18.0, 90.0)); }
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
            let ridge = sea_relief(0, p, age) / 0.0012;
            c *= 1.0 + (0.35 - ridge) * 0.22 * seen;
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
            let crust = smoothstep(0.75 - age * 0.75, 0.95 - age * 0.55, sea_noise(p * 420.0) * 0.6 + sea_noise(p * 1300.0) * 0.4);
            c *= 1.0 + 0.16 * sin(p.y * 6500.0) * seen;
            c = mix(c, vec3<f32>(0.40, 0.35, 0.23) * (0.5 + 0.8 * speck), crust * step(0.02, age) * seen * 0.8);
            thin *= 1.0 - 0.8 * crust * seen;
            gloss = 0.5 * (1.0 - 0.8 * crust);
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
        case 7: { c *= 0.86 + 0.28 * sea_noise(p * vec2<f32>(9.0, 60.0)); gloss = 0.95; }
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
