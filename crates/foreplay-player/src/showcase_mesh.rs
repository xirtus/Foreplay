// SPDX-License-Identifier: MPL-2.0
//! Small, closed, faceted meshes for the gameplay trials. Local forward is -Z.
use bevy_math::{Quat, Vec3, vec3};
use foreplay_player::showcase::api::{Item, Shape};
use std::f32::consts::{FRAC_PI_2, TAU};

const INK: u32 = 0x18223c;
const NAVY: u32 = 0x2f4461;
const CREAM: u32 = 0xfff1c8;
const GOLD: u32 = 0xffbb48;
const GLASS: u32 = 0x296384;
const CORAL: u32 = 0xf55742;
const MINT: u32 = 0x7dfae4;
const SIDES: [f32; 2] = [-1., 1.];

fn tint(color: u32, gain: f32) -> u32 {
    let channel = |shift: u32| ((((color >> shift) & 255) as f32 * gain).min(255.) as u32) << shift;
    channel(16) | channel(8) | channel(0)
}

type Faces<'a> = dyn FnMut([Vec3; 3], u32) + 'a;

// A cross section, CCW viewed from +Y. Identical samples are shared at
// every seam, including the last-to-first segment.
fn oval<const N: usize>(center: Vec3, x: f32, z: f32) -> [Vec3; N] {
    std::array::from_fn(|i| {
        let (s, c) = (TAU * i as f32 / N as f32).sin_cos();
        center + vec3(x * c, 0., -z * s)
    })
}

fn rect(center: Vec3, x: f32, z: f32) -> [Vec3; 4] {
    [
        vec3(x, 0., z),
        vec3(x, 0., -z),
        vec3(-x, 0., -z),
        vec3(-x, 0., z),
    ]
    .map(|p| center + p * 0.5)
}

fn strip<const N: usize>(f: &mut Faces, a: [Vec3; N], b: [Vec3; N], color: u32) {
    for i in 0..N {
        let j = (i + 1) % N;
        f([a[i], a[j], b[j]], color);
        f([a[i], b[j], b[i]], color);
    }
}

fn loft<const N: usize>(f: &mut Faces, a: [Vec3; N], b: [Vec3; N], color: u32) {
    strip(f, a, b, color);
    for i in 1..N - 1 {
        f([a[0], a[i + 1], a[i]], color);
        f([b[0], b[i], b[i + 1]], color);
    }
}

fn block(f: &mut Faces, p: Vec3, size: Vec3, color: u32) {
    let dy = Vec3::Y * size.y * 0.5;
    loft(
        f,
        rect(p - dy, size.x, size.z),
        rect(p + dy, size.x, size.z),
        color,
    );
}

fn tube<const N: usize>(f: &mut Faces, a: Vec3, b: Vec3, r: f32, end: f32, color: u32) {
    let rotation = Quat::from_rotation_arc(Vec3::Y, (b - a).normalize());
    let circle = oval::<N>(Vec3::ZERO, 1., 1.).map(|p| rotation * p);
    loft(
        f,
        circle.map(|d| a + d * r),
        circle.map(|d| b + d * end),
        color,
    );
}

fn orb(f: &mut Faces, p: Vec3, r: Vec3, color: u32) {
    let section = |angle: f32| {
        let (s, c) = angle.sin_cos();
        oval::<8>(p + Vec3::Y * (s * r.y), c * r.x, c * r.z)
    };
    let mut ring = section(-FRAC_PI_2 * 2. / 3.);
    for i in 0..8 {
        f([ring[(i + 1) % 8], ring[i], p - Vec3::Y * r.y], color);
    }
    for i in -1..=2 {
        let next = section(i as f32 * FRAC_PI_2 / 3.);
        strip(f, ring, next, color);
        ring = next;
    }
    for i in 0..8 {
        f([ring[i], ring[(i + 1) % 8], p + Vec3::Y * r.y], color);
    }
}

fn gate(f: &mut Faces, color: u32) {
    // 26 segments, diamond section. The marked quarter arcs read well at a distance.
    let cross = |i: usize| {
        let (s, c) = (TAU * (i % 26) as f32 / 26.).sin_cos();
        let d = vec3(c, s, 0.);
        [
            d * 0.50,
            d * 0.463 - Vec3::Z * 0.045,
            d * 0.426,
            d * 0.463 + Vec3::Z * 0.045,
        ]
    };
    let mut a = cross(0);
    for i in 0..26 {
        let b = cross(i + 1);
        strip(
            f,
            a,
            b,
            if matches!(i, 0 | 6 | 13 | 19) {
                CREAM
            } else {
                color
            },
        );
        a = b;
    }
}

fn pine(f: &mut Faces, color: u32) {
    tube::<5>(
        f,
        vec3(0., -0.5, 0.),
        vec3(0., 0.16, 0.),
        0.078,
        0.047,
        0x6f493b,
    );
    for (base, top, r, tone) in [
        (-0.26, 0.22, 0.5, 0.79),
        (-0.09, 0.36, 0.41, 1.),
        (0.11, 0.5, 0.29, 1.22),
    ] {
        let ring = oval::<9>(vec3(0., base, 0.), r, r);
        for i in 0..9 {
            let j = (i + 1) % 9;
            f(
                [ring[i], ring[j], vec3(0.035, top, -0.026)],
                tint(color, tone),
            );
            f(
                [ring[j], ring[i], vec3(0., base, 0.)],
                tint(color, tone * 0.68),
            );
        }
    }
}

fn gem(f: &mut Faces, color: u32) {
    let a = oval::<6>(vec3(0., -0.24, 0.), 0.36, 0.36);
    let b = oval::<6>(vec3(0., 0.21, 0.), 0.5, 0.5);
    strip(f, a, b, color);
    for i in 0..6 {
        let j = (i + 1) % 6;
        f([a[j], a[i], vec3(0., -0.5, 0.)], tint(color, 0.73));
        f(
            [b[i], b[j], vec3(0., 0.5, 0.)],
            tint(color, if i % 2 == 0 { 1.25 } else { 1.06 }),
        );
    }
}

// The rider keeps a staggered stance on a separate deck. Walkers swing
// opposing arms and legs, with bent knees on the returning foot.
fn person(f: &mut Faces, shape: Shape, color: u32, t: f32, speed: f32) {
    let skate = shape == Shape::Skater;
    let rival = shape == Shape::Rival;
    let gait = (t * 9.).sin() * speed;
    let bob = 0.026 * gait.abs() + 0.009 * (t * 3.).sin();
    let hip = vec3(0., -0.113 + bob, if skate { 0.11 } else { 0. });
    let chest = hip + vec3(0., 0.49, if skate { -0.22 } else { -0.035 * speed });
    let head = chest + vec3(0., 0.265, -0.02);
    let skin = if rival {
        INK
    } else if skate {
        0xae6240
    } else {
        0xe3a472
    };
    let trim = if skate { CREAM } else { GOLD };
    let cloth = if rival { 0x373050 } else { NAVY };
    for side in SIDES {
        let step = gait * side;
        let foot = if skate {
            vec3(side * 0.037, -0.81, side * 0.23)
        } else {
            vec3(side * 0.137, -0.81 + 0.1 * step.max(0.), step * 0.23)
        };
        let knee = foot.lerp(hip, 0.52) + vec3(side * 0.083, 0., if skate { -0.18 } else { -0.08 });
        tube::<6>(f, hip + Vec3::X * side * 0.1, knee, 0.12, 0.094, cloth);
        tube::<6>(f, knee, foot, 0.098, 0.07, cloth);
        let shoe = |p: Vec3| {
            if skate {
                foot + Quat::from_rotation_y(-1.17) * p
            } else {
                foot + p
            }
        };
        let sole = |y| rect(vec3(0., y, -0.06), 0.175, 0.307).map(shoe);
        loft(f, sole(-0.09), sole(-0.048), CREAM);
        loft(
            f,
            sole(-0.048),
            rect(vec3(0., 0.06, -0.018), 0.16, 0.23).map(shoe),
            INK,
        );

        let shoulder = chest + vec3(side * 0.205, -0.03, 0.);
        let elbow = shoulder
            + if skate {
                vec3(side * 0.255, -0.14, side * 0.12)
            } else {
                vec3(side * 0.104, -0.253, -step * 0.15)
            };
        let hand = elbow
            + if skate {
                vec3(side * 0.214, -0.13 + 0.065 * step, -0.06)
            } else {
                vec3(0., -0.18, -0.12 - step * 0.11)
            };
        tube::<7>(f, shoulder, elbow, 0.118, 0.087, color);
        tube::<6>(
            f,
            elbow,
            hand,
            0.092,
            0.064,
            if skate { skin } else { cloth },
        );
        tube::<6>(
            f,
            elbow.lerp(hand, 0.64),
            elbow.lerp(hand, 0.85),
            0.09,
            0.086,
            trim,
        );
        orb(
            f,
            hand,
            vec3(0.084, 0.096, 0.082),
            if skate { INK } else { skin },
        );
    }
    loft(
        f,
        oval::<8>(hip - Vec3::Y * 0.055, 0.226, 0.16),
        oval(chest, 0.286, 0.185),
        color,
    );
    tube::<8>(f, hip, hip + Vec3::Y * 0.074, 0.228, 0.23, INK);
    block(
        f,
        hip + vec3(0., 0.03, -0.224),
        vec3(0.125, 0.089, 0.036),
        trim,
    );
    tube::<8>(
        f,
        chest - Vec3::Y * 0.026,
        chest + Vec3::Y * 0.09,
        0.235,
        0.18,
        if rival { color } else { CORAL },
    );
    orb(f, head, vec3(0.187, 0.212, 0.19), skin);
    for side in SIDES {
        let eye = head + vec3(side * 0.074, 0., -0.173);
        block(
            f,
            eye,
            vec3(if rival { 0.077 } else { 0.037 }, 0.055, 0.026),
            if rival { MINT } else { INK },
        );
    }
    if skate {
        orb(f, head + Vec3::Y * 0.091, vec3(0.217, 0.156, 0.222), GOLD);
        block(
            f,
            head + vec3(0., 0.065, -0.195),
            vec3(0.295, 0.033, 0.22),
            INK,
        );
        // Contrasting roll-top bag faces the follow camera.
        let bag = chest + vec3(0., -0.17, 0.24);
        block(f, bag, vec3(0.345, 0.345, 0.16), 0x186775);
        block(
            f,
            bag + vec3(0., 0.146, 0.028),
            vec3(0.372, 0.09, 0.19),
            MINT,
        );
        block(
            f,
            bag + vec3(0., 0., 0.084),
            vec3(0.083, 0.174, 0.014),
            GOLD,
        );
    } else {
        let hem = hip
            + vec3(
                0.06 * gait,
                -0.246,
                0.28 + speed * 0.18 + 0.034 * (t * 4.).sin(),
            );
        loft(
            f,
            rect(hem, 0.675, 0.06),
            rect(chest + Vec3::Z * 0.17, 0.413, 0.08),
            tint(color, 0.77),
        );
        loft(
            f,
            rect(hem, 0.681, 0.067),
            rect(hem + vec3(0., 0.056, -0.012), 0.67, 0.084),
            trim,
        );
        // A compass badge follows the actual cape plane, even at a run.
        let collar = chest + Vec3::Z * 0.21;
        let edge = hem + Vec3::Z * 0.03;
        let normal = Vec3::X.cross(collar - edge).normalize();
        let crest = edge.lerp(collar, 0.54);
        tube::<4>(
            f,
            crest - normal * 0.006,
            crest + normal * 0.013,
            0.146,
            0.136,
            trim,
        );
        tube::<4>(
            f,
            crest + normal * 0.012,
            crest + normal * 0.022,
            0.084,
            0.071,
            if rival { INK } else { CREAM },
        );
        if rival {
            // Faceted hood and two upturned, gold-tipped ears.
            orb(
                f,
                head + vec3(0., 0.052, 0.052),
                vec3(0.242, 0.215, 0.228),
                color,
            );
            for side in SIDES {
                let p = head + vec3(side * 0.159, 0.073, 0.);
                tube::<5>(f, p, p + vec3(side * 0.14, 0.18, 0.045), 0.09, 0.016, GOLD);
            }
        } else {
            tube::<10>(
                f,
                head + Vec3::Y * 0.096,
                head + Vec3::Y * 0.197,
                0.24,
                0.16,
                0x462d35,
            );
            // Straw sunhat, band and streamer.
            tube::<12>(
                f,
                head + Vec3::Y * 0.1,
                head + Vec3::Y * 0.135,
                0.35,
                0.33,
                GOLD,
            );
            tube::<10>(
                f,
                head + Vec3::Y * 0.129,
                head + Vec3::Y * 0.257,
                0.201,
                0.167,
                CREAM,
            );
            tube::<10>(
                f,
                head + Vec3::Y * 0.138,
                head + Vec3::Y * 0.182,
                0.21,
                0.195,
                CORAL,
            );
            tube::<4>(
                f,
                head + vec3(0., 0.155, 0.18),
                chest + vec3(0.15 * gait, 0., 0.36),
                0.048,
                0.069,
                CORAL,
            );
        }
    }
}

fn rally(f: &mut Faces, color: u32, t: f32, speed: f32) {
    // Tapered sill, shoulder and glazed cabin. All wheel hubs face outward.
    let sill = rect(vec3(0., -0.416, 0.), 1.53, 3.49);
    let waist = rect(vec3(0., -0.16, 0.), 1.74, 3.71);
    let hood = rect(vec3(0., 0.075, 0.), 1.66, 3.47);
    loft(f, sill, waist, tint(color, 0.79));
    loft(f, waist, hood, color);
    loft(
        f,
        rect(vec3(0., 0.07, 0.133), 1.555, 2.23),
        rect(vec3(0., 0.55, 0.21), 1.288, 1.235),
        GLASS,
    );
    loft(
        f,
        rect(vec3(0., 0.53, 0.21), 1.36, 1.31),
        rect(vec3(0., 0.625, 0.21), 1.275, 1.19),
        CREAM,
    );
    for side in SIDES {
        for axle in [-1.17, 1.17] {
            let center = vec3(side * 0.783, -0.292, axle);
            let at = |x| center + Vec3::X * (side * x);
            tube::<14>(f, at(-0.15), at(0.116), 0.333, 0.333, INK);
            tube::<12>(f, at(0.117), at(0.134), 0.222, 0.195, CREAM);
            tube::<8>(f, at(0.135), at(0.15), 0.093, 0.093, NAVY);
            for i in 0..4 {
                let angle = FRAC_PI_2 * i as f32 - t * 22. * speed;
                let offset = vec3(0., angle.cos(), angle.sin()) * 0.135;
                tube::<5>(
                    f,
                    at(0.133) + offset,
                    at(0.138) + offset,
                    0.042,
                    0.042,
                    NAVY,
                );
            }
        }
        let at = |x, y, z| vec3(side * x, y, z);
        tube::<4>(
            f,
            at(0.782, 0.07, 0.25),
            at(0.654, 0.54, 0.25),
            0.053,
            0.046,
            color,
        );
        block(f, at(0.862, 0.168, -0.621), vec3(0.202, 0.106, 0.18), color);
        block(
            f,
            at(0.555, -0.045, -1.811),
            vec3(0.413, 0.157, 0.124),
            0xffe896,
        );
        block(
            f,
            at(0.573, -0.05, 1.813),
            vec3(0.419, 0.15, 0.126),
            0xff302e,
        );
        block(f, at(0.719, -0.05, 1.823), vec3(0.095, 0.148, 0.125), GOLD);
        block(f, at(0.126, 0.08, -1.344), vec3(0.164, 0.016, 0.77), CREAM);
        block(f, at(0.126, 0.08, 1.501), vec3(0.164, 0.016, 0.457), CREAM);
        block(
            f,
            vec3(0., -0.246, side * 1.817),
            vec3(1.68, 0.136, 0.155),
            NAVY,
        );
    }
    block(f, vec3(0., -0.071, -1.816), vec3(0.57, 0.155, 0.14), INK);
    block(f, vec3(0., -0.248, 1.904), vec3(0.428, 0.11, 0.021), GOLD);
}

fn kestrel(f: &mut Faces, color: u32, t: f32, speed: f32) {
    // Seaplane-style swept wings with raised tips and painted bands.
    for side in SIDES {
        let section = |x: f32| {
            let chord = 1.22 - 0.192 * x;
            let p = vec3(side * x, 0.037 * x, 0.129 * x - 0.459);
            let edge = |y, z| p + vec3(0., y, z * chord);
            let mut points = [
                edge(0., -0.5),
                edge(0.092, -0.24),
                edge(0.044, 0.5),
                edge(-0.04, 0.26),
            ];
            if side < 0. {
                points.reverse();
            }
            points
        };
        for (a, b, paint) in [
            (0.08, 2.45, CREAM),
            (2.45, 2.79, color),
            (2.79, 2.99, CREAM),
            (2.99, 3.5, color),
        ] {
            loft(f, section(a), section(b), paint);
        }
        let wheel = vec3(side * 0.49, -0.586, -0.79);
        tube::<5>(
            f,
            vec3(side * 0.21, -0.14, -0.79),
            wheel,
            0.046,
            0.036,
            NAVY,
        );
        tube::<10>(
            f,
            wheel - Vec3::X * 0.058,
            wheel + Vec3::X * 0.058,
            0.164,
            0.164,
            INK,
        );
        tube::<8>(
            f,
            wheel,
            wheel + Vec3::X * (0.068 * side),
            0.085,
            0.085,
            GOLD,
        );
        tube::<5>(
            f,
            vec3(side * 0.1, -0.21, -0.57),
            vec3(side * 1.62, 0.074, -0.26),
            0.032,
            0.032,
            NAVY,
        );
    }
    let along = |z: f32| vec3(0., 0., z);
    tube::<10>(f, along(-2.075), along(-1.54), 0.281, 0.394, color);
    tube::<10>(f, along(-1.54), along(-0.26), 0.394, 0.377, color);
    tube::<10>(f, along(-0.26), along(2.39), 0.377, 0.091, color);
    orb(f, vec3(0., 0.292, -0.673), vec3(0.319, 0.39, 0.73), GLASS);
    tube::<8>(
        f,
        vec3(0., 0.28, -0.73),
        vec3(0., 0.28, -0.649),
        0.402,
        0.402,
        CREAM,
    );
    // Tailplane and swept vertical stabilizer.
    loft(
        f,
        rect(vec3(0., 0.027, 2.021), 2.176, 0.644),
        rect(vec3(0., 0.094, 2.082), 2.109, 0.58),
        CREAM,
    );
    loft(
        f,
        rect(vec3(0., 0.068, 1.935), 0.124, 0.94),
        rect(vec3(0., 0.635, 2.282), 0.078, 0.37),
        color,
    );
    loft(
        f,
        rect(vec3(0., 0.635, 2.282), 0.078, 0.37),
        rect(vec3(0., 0.749, 2.323), 0.071, 0.31),
        GOLD,
    );
    tube::<10>(f, along(-2.149), along(-2.063), 0.287, 0.289, NAVY);
    for i in 0..3 {
        let rot = Quat::from_rotation_z(t * 29. * speed + TAU * i as f32 / 3.);
        let blade = |y, w| rect(vec3(0., y, -2.199), w, 0.057).map(|p| rot * p);
        loft(f, blade(0.055, 0.075), blade(0.618, 0.108), INK);
        loft(f, blade(0.618, 0.108), blade(0.729, 0.084), GOLD);
    }
    tube::<10>(f, along(-2.499), along(-2.138), 0.042, 0.163, GOLD);
}

/// Emit world-space triangles, counterclockwise when viewed from the exterior.
/// Actor source meshes are authored in metres. Primitive shapes use unit extents.
pub fn emit(item: &Item, time: f32, moving: f32, mut triangle: impl FnMut([Vec3; 3], u32)) {
    let nominal = match item.shape {
        Shape::Car => vec3(1.8, 1.25, 3.8),
        Shape::Glider => vec3(7., 1.5, 5.),
        Shape::Hero | Shape::Rival | Shape::Skater => vec3(0.85, 1.8, 0.65),
        _ => Vec3::ONE,
    };
    let scale = item.size / nominal;
    if scale.min_element() <= 0. {
        return;
    }
    let f = &mut |points: [Vec3; 3], color| {
        triangle(
            points.map(|p| item.position + item.rotation * (p * scale)),
            color,
        )
    };
    let speed = moving.clamp(0., 1.);
    let color = item.color;
    match item.shape {
        Shape::Box => block(f, Vec3::ZERO, Vec3::ONE, color),
        Shape::Sphere => orb(f, Vec3::ZERO, Vec3::splat(0.5), color),
        Shape::Crystal => gem(f, color),
        Shape::Tree => pine(f, color),
        Shape::Ring => gate(f, color),
        Shape::Car => rally(f, color, time, speed),
        Shape::Glider => kestrel(f, color, time, speed),
        Shape::Hero | Shape::Rival | Shape::Skater => person(f, item.shape, color, time, speed),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn every_solid_has_closed_edges_and_positive_signed_volume() {
        use Shape::*;
        for shape in [
            Box, Sphere, Crystal, Tree, Ring, Hero, Rival, Skater, Car, Glider,
        ] {
            let budget = match shape {
                Ring => 220,
                Box | Sphere | Crystal | Tree => 100,
                _ => 1500,
            };
            for (time, moving) in [(0., 0.), (1.25, 0.37), (17.421, 1.)] {
                let item = Item::new(shape, vec3(-4., 1.5, -74.), vec3(1.4, 1.8, 2.2), 0x58b2ee)
                    .rotated(Quat::from_rotation_y(0.63) * Quat::from_rotation_x(0.46));
                let mut edges = BTreeMap::new();
                let mut count = 0;
                let mut volume = 0.;
                emit(&item, time, moving, |points, paint| {
                    count += 1;
                    assert!(paint <= 0xffffff);
                    let [a, b, c] = points.map(|p| (p - item.position).as_dvec3());
                    let area = (b - a).cross(c - a);
                    assert!(
                        area.is_finite() && area.length_squared() > 1e-16,
                        "{shape:?} face {count}"
                    );
                    volume += a.dot(area);
                    // Exact endpoint pairs must cancel with opposite signs.
                    let keys = points.map(|p| p.to_array().map(f32::to_bits));
                    for i in 0..3 {
                        let (u, v) = (keys[i], keys[(i + 1) % 3]);
                        let edge = (u.min(v), u.max(v));
                        let n = edges.entry(edge).or_insert(0);
                        *n += if u < v { 1 } else { -1 };
                        if *n == 0 {
                            edges.remove(&edge);
                        }
                    }
                    // Emission completes one closed primitive before the next.
                    if edges.is_empty() {
                        assert!(volume > 0., "{shape:?} inverted solid at face {count}");
                        volume = 0.;
                    }
                });
                assert!(edges.is_empty(), "{shape:?} open or misoriented edge");
                assert!((1..=budget).contains(&count), "{shape:?} faces {count}");
                if time == 0. {
                    eprintln!("{shape:?} {count} triangles");
                }
            }
        }
    }

    #[test]
    fn unit_box_and_ring_hole_match_their_collision_conventions() {
        let item = Item::new(Shape::Box, Vec3::ZERO, vec3(2., 4., 8.), GOLD);
        emit(&item, 0., 0., |p, _| {
            assert!(p.iter().all(|v| v.abs() == item.size * 0.5));
        });
        let ring = Item::new(Shape::Ring, Vec3::ZERO, vec3(15., 15., 0.5), MINT);
        emit(&ring, 0., 0., |points, _| {
            for p in points {
                assert!((6.38..=7.501).contains(&p.truncate().length()));
                assert!(p.z.abs() < 0.25);
            }
        });
    }
}
