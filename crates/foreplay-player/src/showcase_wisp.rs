// SPDX-License-Identifier: MPL-2.0
//! Orchard votives. Each guardian carries a flame inside a chased bronze
//! lantern. The mask looks slightly upward to meet the garden chase camera.
use bevy_math::{Quat, Vec3, vec3};
use foreplay_player::showcase::api::Item;
use std::f32::consts::{PI, TAU};

type Faces<'a> = dyn FnMut([Vec3; 3], u32) + 'a;
const GOLD: u32 = 0x05ffc368;
const BRASS: u32 = 0x05c07b39;
const BRONZE: u32 = 0x05773e26;
const IVORY: u32 = 0x07fff1c9;
const INK: u32 = 0x0a241a2c;
const LIGHT: u32 = 0x06fff5ca;

fn strip<const N: usize>(f: &mut Faces, a: [Vec3; N], b: [Vec3; N], color: u32) {
    for i in 0..N {
        let j = (i + 1) % N;
        f([a[i], a[j], b[j]], color);
        f([a[i], b[j], b[i]], color);
    }
}
fn ring<const N: usize>(p: Vec3, x: f32, z: f32) -> [Vec3; N] {
    std::array::from_fn(|i| {
        let (s, c) = (TAU * i as f32 / N as f32).sin_cos();
        p + vec3(x * s, 0., z * c)
    })
}
// Faceted tear-cut stones with a raised upper girdle.
fn jewel<const N: usize>(f: &mut Faces, p: Vec3, r: Vec3, color: u32) {
    let top = p + Vec3::Y * r.y * 0.28;
    let a = ring::<N>(top, r.x, r.z);
    let b = ring::<N>(p - Vec3::Y * r.y * 0.22, r.x * 0.89, r.z * 0.89);
    strip(f, b, a, color);
    for i in 0..N {
        let j = (i + 1) % N;
        f([a[i], a[j], p + Vec3::Y * r.y], color);
        f([b[j], b[i], p - Vec3::Y * r.y], color);
    }
}

// Square-section filigree. Transport the cross section down the curve to
// avoid abrupt half turns on the tighter curls.
fn wire(f: &mut Faces, path: &[Vec3], width: f32, color: u32) {
    let mut axis = (path[1] - path[0]).normalize().any_orthonormal_vector();
    let mut last = None;
    for (i, &p) in path.iter().enumerate() {
        let tangent = (path[(i + 1).min(path.len() - 1)] - path[i.saturating_sub(1)]).normalize();
        let cross = tangent
            .cross(axis)
            .normalize_or(tangent.any_orthonormal_vector());
        axis = cross.cross(tangent);
        let section = [axis, cross, -axis, -cross].map(|d| p + d * width);
        if let Some(prev) = last {
            strip(f, prev, section, color);
        }
        last = Some(section);
    }
}

struct Enamel {
    accent: u32,
    fire: u32,
    glaze: u32,
    silk: u32,
}

fn mask(f: &mut Faces, paint: &Enamel) {
    // Offset the porcelain rim over a dark lacquer backing. Eyelids,
    // highlights and the raised central ridge follow the curved front.
    let face = |x: f32, y: f32, d: f32| {
        let z = (1. - (x / 0.265).powi(2) - (y / 0.257).powi(2))
            .max(0.)
            .sqrt();
        vec3(x, y, -0.205 * z - d)
    };
    let mut last = ring::<20>(vec3(0., -0.266, -0.084), 0.021, 0.016);
    for (y, w, d, z, c) in [
        (-0.210, 0.112, 0.092, -0.034, BRASS),
        (-0.150, 0.181, 0.144, -0.016, IVORY),
        (-0.050, 0.249, 0.195, 0., IVORY),
        (0.047, 0.253, 0.198, 0., IVORY),
        (0.121, 0.239, 0.173, 0., IVORY),
        (0.149, 0.249, 0.172, 0., GOLD),
        (0.219, 0.169, 0.123, 0., paint.glaze),
        (0.257, 0.048, 0.045, 0., BRASS),
    ] {
        let next = ring(vec3(0., y, z), w, d);
        strip(f, last, next, c);
        last = next;
    }
    jewel::<8>(f, vec3(0., 0.264, 0.), vec3(0.053, 0.08, 0.05), paint.fire);
    for s in [-1., 1.] {
        // Pointed almond eyes with a sloping brow, lit pupil and cheek inlay.
        for (width, height, offset, color) in [
            (0.096, 0.052, 0.009, BRASS),
            (0.085, 0.040, 0.019, INK),
            (0.061, 0.024, 0.027, paint.fire),
        ] {
            let center = face(s * 0.116, -0.013, offset + 0.005);
            let rim: [Vec3; 12] = std::array::from_fn(|j| {
                let (v, u) = (TAU * j as f32 / 12.).sin_cos();
                face(
                    s * (0.116 + width * u),
                    -0.013 + width * u * 0.34 + height * v * (1. - 0.37 * u.abs()),
                    offset,
                )
            });
            for j in 0..12 {
                f([center, rim[j], rim[(j + 1) % 12]], color);
            }
        }
        jewel::<5>(
            f,
            face(s * 0.105, -0.015, 0.037),
            vec3(0.014, 0.027, 0.011),
            LIGHT,
        );
        wire(
            f,
            &[
                (0.026, 0.057),
                (0.093, 0.091),
                (0.163, 0.077),
                (0.224, 0.112),
            ]
            .map(|(x, y)| face(s * x, y, 0.015)),
            0.012,
            GOLD,
        );
        wire(
            f,
            &[
                (0.20, -0.061),
                (0.14, -0.094),
                (0.115, -0.15),
                (0.064, -0.182),
            ]
            .map(|(x, y)| face(s * x, y, 0.014)),
            0.011,
            paint.glaze,
        );
        jewel::<5>(
            f,
            face(s * 0.14, -0.105, 0.017),
            vec3(0.019, 0.033, 0.014),
            paint.accent,
        );

        let scroll: [Vec3; 14] = std::array::from_fn(|j| {
            let t = j as f32 / 13.;
            let (sin, cos) = (t * 5.2 - 1.67).sin_cos();
            let r = 0.139 - 0.113 * t;
            vec3(s * (0.232 + cos * r), 0.275 + sin * r, 0.01 - t * 0.10)
        });
        wire(f, &scroll, 0.019, GOLD);
        jewel::<6>(f, scroll[13], vec3(0.029, 0.044, 0.025), paint.fire);
        let stud = vec3(0.251 * s, 0.015, 0.);
        jewel::<8>(f, stud, vec3(0.042, 0.098, 0.086), BRASS);
        jewel::<6>(
            f,
            stud - Vec3::Z * 0.061,
            vec3(0.041, 0.053, 0.035),
            paint.fire,
        );
    }
    jewel::<6>(f, face(0., 0.112, 0.012), vec3(0.058, 0.112, 0.037), GOLD);
    jewel::<6>(
        f,
        face(0., 0.112, 0.043),
        vec3(0.038, 0.071, 0.024),
        paint.fire,
    );
    jewel::<5>(f, face(0., -0.052, 0.015), vec3(0.027, 0.075, 0.037), BRASS);
}

// Cambered vanes with a central gilt shaft, a narrow painted tip, and two
// overlapping ranks. The fan pivots at the shoulders. Outer tips lag behind.
fn fan(f: &mut Faces, paint: &Enamel, s: f32, t: f32) {
    let hinge = vec3(s * 0.119, 0.084, 0.055);
    let beat = (t * 4.).sin();
    let feather = |u: f32, v: f32, inner: bool| {
        let row = if inner { 0.67 } else { 1. };
        let phase = t * 4. - v * 0.72 - u * 0.41;
        let a = 0.71 - 1.75 * u + 0.115 * beat;
        let length = (0.71 - 0.17 * u) * v * row;
        let (dy, dx) = (a + 0.20 * (1. - v)).sin_cos();
        let rise = 0.114 * (PI * v).sin() * row;
        let sweep = 0.065 + 0.088 * phase.sin() + 0.046 * u;
        hinge
            + vec3(
                s * dx * length,
                dy * length + rise,
                (sweep + 0.14 * v) * v * row - if inner { 0.075 * v } else { 0. },
            )
    };
    for inner in [false, true] {
        let count = if inner { 7 } else { 10 };
        for k in 0..count {
            let u = k as f32 / (count - 1) as f32;
            let tone = if inner {
                paint.accent
            } else if k % 3 == 0 {
                IVORY
            } else {
                paint.glaze
            };
            let mut last = None;
            let mut shaft = [Vec3::ZERO; 6];
            for (j, (v, w)) in [
                (0., 0.009),
                (0.27, 0.033),
                (0.54, 0.065),
                (0.76, 0.059),
                (0.93, 0.032),
                (1., 0.003),
            ]
            .into_iter()
            .enumerate()
            {
                let p = feather(u, v, inner);
                let span = (feather(u + 0.01, v.max(0.1), inner)
                    - feather(u - 0.01, v.max(0.1), inner))
                .normalize()
                    * w;
                let keel = Vec3::Z * w * 0.45;
                let section = [p - span, p - keel, p + span, p + keel];
                shaft[j] = p - keel;
                if let Some(prev) = last {
                    strip(f, prev, section, if j == 5 { GOLD } else { tone });
                }
                last = Some(section);
            }
            wire(f, &shaft[1..5], 0.005, if inner { GOLD } else { BRASS });
        }
    }
}

fn lantern(f: &mut Faces, paint: &Enamel, t: f32) {
    let p = vec3(0., -0.109, 0.);
    let flare = 1. + 0.073 * (t * 5.).sin();
    jewel::<10>(f, p, vec3(0.174, 0.266, 0.164) * flare, paint.fire);
    jewel::<7>(f, p - Vec3::Z * 0.165, vec3(0.067, 0.165, 0.043), LIGHT);
    for (y, r) in [(0.079, 0.171), (-0.332, 0.088)] {
        let a = ring::<14>(Vec3::Y * y, r, r);
        let b = ring::<14>(Vec3::Y * (y + 0.032), r * 1.19, r * 1.19);
        strip(f, a, b, GOLD);
        strip(
            f,
            b,
            ring(Vec3::Y * (y + 0.066), r * 0.91, r * 0.91),
            BRONZE,
        );
    }
    for i in 0..6 {
        let rail: [Vec3; 9] = std::array::from_fn(|j| {
            let u = j as f32 / 8.;
            let (sin, cos) = ((i as f32 + 0.5) * TAU / 6. + 0.15 * (TAU * u).sin()).sin_cos();
            let r = 0.079 + 0.08 * u + 0.12 * (PI * u).sin();
            vec3(r * sin, -0.324 + 0.413 * u, r * cos)
        });
        wire(f, &rail, 0.021, if i % 2 == 0 { GOLD } else { BRASS });
        jewel::<5>(f, rail[4], vec3(0.021, 0.041, 0.021), paint.glaze);
    }
    // Gilt-edged ribbons pick up a travelling wave below the fixed clasp.
    for s in [-1., 1.] {
        let mut last: Option<[Vec3; 5]> = None;
        for i in 0..=12 {
            let u = i as f32 / 12.;
            let phase = t * 3. - u * 5. + s;
            let p = vec3(
                s * (0.13 + 0.26 * u + 0.078 * (u * TAU).sin()) + u * 0.08 * phase.cos(),
                -0.22 - u * 0.45 + u * 0.047 * phase.sin(),
                0.014 - 0.30 * u + 0.08 * phase.sin() * u,
            );
            let width = (0.055 + 0.033 * (PI * u).sin()) * (1. - u.powi(4) * 0.91);
            let edge = Quat::from_rotation_y(phase.sin()) * Vec3::X * width;
            let row = [
                p - edge,
                p - edge * 0.78,
                p - Vec3::Z * width * 0.38,
                p + edge * 0.78,
                p + edge,
            ];
            if let Some(prev) = last {
                for j in 0..4 {
                    let tone = if j == 0 || j == 3 { GOLD } else { paint.silk };
                    f([prev[j], prev[j + 1], row[j + 1]], tone);
                    f([prev[j], row[j + 1], row[j]], tone);
                }
            }
            last = Some(row);
            if i == 12 {
                jewel::<5>(f, p, vec3(0.025, 0.047, 0.024), paint.fire);
            }
        }
    }
    let sway = 0.055 * (t * 3. - 0.82).sin();
    wire(
        f,
        &[
            vec3(0., -0.33, 0.),
            vec3(sway * 0.54, -0.48, -0.145),
            vec3(sway, -0.62, -0.225),
        ],
        0.015,
        GOLD,
    );
    jewel::<8>(
        f,
        vec3(sway * 0.54, -0.48, -0.145),
        vec3(0.062, 0.082, 0.060),
        BRASS,
    );
    jewel::<6>(
        f,
        vec3(sway, -0.625, -0.225),
        vec3(0.054, 0.108, 0.052),
        paint.fire,
    );
    for i in 0..10 {
        let a = t * 1.32 + i as f32 * 2.4;
        let y = (t * 2.4 / TAU + i as f32 * 0.1).fract();
        let radius = 0.26 + 0.22 * (y * PI).sin();
        let p = vec3(a.cos() * radius, -0.73 + y * 0.68, a.sin() * radius);
        jewel::<4>(
            f,
            p,
            vec3(0.013, 0.032, 0.013) * (0.31 + 0.69 * (PI * y).sin()),
            paint.fire,
        );
    }
}

pub(crate) fn emit(item: &Item, seconds: f32, mut face: impl FnMut([Vec3; 3], u32)) {
    if !seconds.is_finite() || !item.size.is_finite() || item.size.min_element() <= 0. {
        return;
    }
    // A common period for the flutter, sway, bob and orbit rates.
    let t = seconds.rem_euclid(100. * PI);
    // The smallest warning ring has a clear inner radius of 0.852 m.
    let scale = item.size / vec3(1., 1.8, 0.8) * 0.84;
    let violet = item.color == 0x9650c9;
    let flash = item.color == 0xffffff;
    let paint = Enamel {
        accent: 0x0a000000 | item.color,
        fire: if flash {
            0x06ffffff
        } else if violet {
            0x06d484ff
        } else {
            0x06ff6840
        },
        glaze: if violet { 0x0a46265f } else { 0x0a15525b },
        silk: if violet { 0x0a9257dd } else { 0x0add4e2f },
    };
    let bob = Vec3::Y * ((t * 3.).sin() * 0.044);
    let f = &mut |points: [Vec3; 3], color: u32| {
        // Retain the metal frame and eye sockets during white hit flashes.
        let color = if flash && color != INK && color >> 24 != 5 {
            0x06ffffff
        } else {
            color
        };
        face(
            points.map(|p| item.position + item.rotation * ((bob + p) * scale)),
            color,
        );
    };
    for s in [-1., 1.] {
        fan(f, &paint, s, t);
    }
    lantern(f, &paint, t);
    let tilt = Quat::from_rotation_x(0.47 + 0.045 * (t * 3. + 0.9).sin());
    mask(
        &mut |points, color| f(points.map(|p| vec3(0., 0.352, -0.044) + tilt * p), color),
        &paint,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_player::showcase::api::Shape;

    fn rival(color: u32) -> Item {
        Item::new(Shape::Rival, Vec3::ZERO, vec3(1., 1.8, 0.8), color)
    }

    #[test]
    fn clear_health_bar_and_warning_ring() {
        let mut far = 0f32;
        let mut radial = 0f32;
        let mut count = 0;
        let mut tiny = f32::INFINITY;
        for i in 0..360 {
            count = 0;
            emit(
                &rival(0xd2533d),
                i as f32 * (100. * PI / 359.),
                |[a, b, c], color| {
                    count += 1;
                    assert!(matches!(color >> 24, 5 | 6 | 7 | 9 | 10));
                    tiny = tiny.min((b - a).cross(c - a).length());
                    for p in [a, b, c] {
                        assert!(p.is_finite() && p.y.abs() < 0.9);
                        far = far.max(p.abs().max_element());
                        radial = radial.max(p.length());
                    }
                },
            );
            assert!((1..=5500).contains(&count));
        }
        eprintln!("{count} tris, extent {far}, radius {radial}, smallest doubled area {tiny}");
        assert!(radial < 0.852 && tiny > 1e-8);
    }

    #[test]
    fn pose_color_and_time_reach_geometry() {
        let mesh = |item: &Item, t| {
            let mut data = vec![];
            emit(item, t, |p, c| data.push((p, c)));
            data
        };
        let original = mesh(&rival(0xd2533d), 0.);
        let iris = mesh(&rival(0x9650c9), 0.);
        let mut white = rival(0xffffff);
        white.rotation = Quat::from_rotation_y(0.84);
        white.position = vec3(-1., 0.9, 2.);
        let flash = mesh(&white, 0.);
        assert_ne!(original, mesh(&rival(0xd2533d), 0.37));
        assert!(original.iter().any(|(_, c)| *c == 0x0ad2533d));
        assert!(iris.iter().any(|(_, c)| *c == 0x0a9650c9));
        assert_eq!(original.len(), flash.len());
        for ((p, _), (q, c)) in original.iter().zip(flash) {
            assert!(c == INK || c == 0x06ffffff || c >> 24 == 5);
            for k in 0..3 {
                assert!((white.position + white.rotation * p[k]).distance(q[k]) < 1e-5);
            }
        }
    }
}
