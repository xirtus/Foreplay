// SPDX-License-Identifier: MPL-2.0
//! Offshore scenery, generated once in world space. No course collision or terrain offset.
use bevy_math::{Vec3, vec3};
use foreplay_player::showcase::Game;
use std::f32::consts::TAU;

const SEA: f32 = -1.45;
type Paint<'a> = dyn FnMut([Vec3; 3], u32) + 'a;

struct Seed(u32);
impl Seed {
    fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        (self.0 >> 8) as f32 / 16777216.
    }
    fn signed(&mut self) -> f32 {
        2. * self.unit() - 1.
    }
}

fn tint(color: u32, scale: f32) -> u32 {
    let mut c = color & 0xff000000;
    for shift in [0, 8, 16] {
        c |= ((((color >> shift) & 255) as f32 * scale).min(255.) as u32) << shift;
    }
    c
}

// Wind and wave action break the same joint into a large tilted slab
// and a few low splinters. The dark skirts meet the water below the clip.
fn shard(p: Vec3, axis: Vec3, r: f32, rock: u32, seed: &mut Seed, face: &mut Paint<'_>) {
    let cross = axis.cross(Vec3::Y);
    let tilt = seed.signed() * 0.42;
    let h = r * (0.31 + seed.unit().powi(2) * 0.89);
    let lid = if p.y > SEA + 0.8 && seed.unit() < 0.32 {
        0x0b757e45
    } else {
        tint(rock, 1.08)
    };
    let crown = p + Vec3::Y * h + axis * (r * tilt);
    let rim: [_; 6] = std::array::from_fn(|j| {
        let a = TAU * (j as f32 + seed.signed() * 0.22) / 6.;
        let d = r * (0.67 + seed.signed() * 0.23);
        let ray = (axis * a.cos() * 1.28 + cross * a.sin() * 0.74) * d;
        let top = p + ray + Vec3::Y * h * (0.58 + tilt * a.cos() + seed.signed() * 0.23);
        let foot = p + ray * (1.63 + 0.37 * seed.signed()) - Vec3::Y * (r * 0.63);
        (top, foot)
    });
    for j in 0..6 {
        let (a, b) = rim[j];
        let (c, d) = rim[(j + 1) % 6];
        face([a, crown, c], lid);
        face([a, c, b], rock);
        face([b, c, d], tint(rock, 0.78));
    }
}

// A slim, opaque core carries the silhouette beyond the needle texture's
// last visible mip. Each offset whorl fans out into paired UV triangles.
fn spruce(p: Vec3, h: f32, seed: &mut Seed, face: &mut Paint<'_>) {
    let green = tint(
        if seed.unit() < 0.42 {
            0x547039
        } else {
            0x305847
        },
        0.78 + 0.47 * seed.unit(),
    );
    let lean = vec3(0.11 * seed.signed(), 1., 0.06 * seed.signed()) * h;
    let phase = seed.unit() * TAU;
    let radial = |a: f32| vec3(a.cos(), 0., a.sin());
    let start = p - 0.07 * lean;
    let waist = p + lean * 0.44;
    let tip = p + lean * 0.96;
    let ring: [_; 4] = std::array::from_fn(|j| {
        waist
            + radial(phase + TAU * j as f32 / 4.) * (h * (0.068 + 0.05 * seed.unit()))
            + lean * seed.signed() * 0.11
    });
    for j in 0..4 {
        let (a, b) = (ring[j], ring[(j + 1) % 4]);
        face([a, b, start], tint(green, 0.64));
        face([a, tip, b], tint(green, 0.84));
    }
    let width = h * (0.26 + seed.unit() * 0.16);
    for i in 0..13 {
        let t = i as f32 / 12.;
        let ray = radial(phase + i as f32 * 2.39996 + seed.signed() * 0.24);
        let root = p + lean * (0.17 + 0.64 * t);
        let axis = ray * width * (1. - 0.86 * t * t) * (1. + 0.23 * seed.signed())
            + lean * (-0.087 + 0.32 * t + seed.signed() * 0.08);
        let side = (ray.cross(Vec3::Y) * seed.signed() + Vec3::Y) * h * (0.19 - 0.068 * t);
        let c = tint(green, 0.81 + 0.42 * t + 0.18 * seed.signed());
        face(
            [root - side, root + side, root + axis + side],
            0x12000000 | c,
        );
        face(
            [root - side, root + axis + side, root + axis - side],
            0x13000000 | c,
        );
    }
}

// The section runs from submerged scree across two wave-cut benches, a steep
// scarp and turf, then down the sheltered side. Coordinates are fractions of
// half-depth and local ridge height. Recesses persist through successive beds.
const SECTION: [(f32, f32); 16] = [
    (1., -0.06),
    (0.86, 0.037),
    (0.72, 0.072),
    (0.64, 0.24),
    (0.57, 0.28),
    (0.54, 0.46),
    (0.46, 0.51),
    (0.45, 0.66),
    (0.39, 0.72),
    (0.28, 0.78),
    (0.12, 0.91),
    (-0.13, 1.),
    (-0.32, 0.87),
    (-0.58, 0.61),
    (-0.81, 0.25),
    (-1., -0.06),
];

fn cascade(lip: Vec3, front: Vec3, side: Vec3, face: &mut Paint<'_>) {
    let point = |t: f32, s: f32| {
        lip + front * (1.6 * t + 12.75 * t.sqrt())
            + Vec3::Y * ((SEA - lip.y - 0.6) * t)
            + side * (s * (0.49 + 0.98 * t * t) + 0.16 * (9. * t + s).sin())
    };
    for (i, &color) in [0x839eaa, 0xb8d3d7, 0xe3edef, 0xa4bdc3, 0xc7dadd]
        .iter()
        .enumerate()
    {
        let s = i as f32 - 2.5;
        for k in 0..18 {
            let t = (k as f32 / 18.).powi(2);
            let u = ((k + 1) as f32 / 18.).powi(2);
            let [a, b, c, d] = [point(t, s), point(t, s + 1.), point(u, s), point(u, s + 1.)];
            face([a, c, b], color);
            face([b, c, d], color);
        }
    }
}

pub(crate) fn emit(game: Game, mut face: impl FnMut([Vec3; 3], u32)) {
    // Center x/z, half length and depth, relief, seaward bearing (degrees
    // from +Z), forest density. The channels between these ridges frame the sun.
    let (rock, sward, tree, coast): (u32, u32, f32, &[[f32; 7]]) = match game {
        Game::Hyper => (
            0x039d9382,
            0x0b708448,
            4.6,
            &[
                [-78., -25., 55., 22., 19., 90., 0.81],
                [85., -53., 44., 18., 30., -70., 0.68],
                [-55., -113., 48., 18., 28., 18., 0.76],
                [39., -104., 31., 13., 17., -24., 0.55],
                [4., -86., 7., 4., 4., -10., 0.12],
                [70., 38., 34., 15., 13., -120., 0.48],
                [-37., 66., 39., 13., 23., 158., 0.72],
            ],
        ),
        Game::Adventure => (
            0x03b4a48c,
            0x0b8a934c,
            2.3,
            &[
                [25., -15., 15., 7., 6., -86., 0.65],
                [-27., -11., 17., 8., 8., 84., 0.7],
                [23., -43., 19., 9., 11., -16., 0.88],
                [-42., -48., 17., 11., 8., 14., 0.6],
                [-7., -47., 4., 3., 3., 11., 0.05],
                [7., -33., 3., 2., 2., -12., 0.],
            ],
        ),
        Game::Driving => (
            0x039c7a65,
            0x0b999044,
            4.1,
            &[
                [79., -50., 54., 20., 23., -84., 0.4],
                [-85., -109., 62., 24., 16., 83., 0.62],
                [87., -155., 38., 18., 31., -69., 0.51],
                [43., -208., 39., 21., 22., -12., 0.42],
                [-84., -220., 43., 23., 18., 16., 0.49],
                [-17., -191., 11., 5., 4., -8., 0.06],
                [11., -183., 7., 4., 6., 17., 0.],
            ],
        ),
        Game::Skating => (
            0x038d8983,
            0x0b778447,
            2.7,
            &[
                [56., -42., 31., 12., 10., -85., 0.61],
                [-54., -37., 27., 11., 14., 91., 0.62],
                [31., -88., 24., 10., 13., -17., 0.7],
                [-38., -87., 20., 11., 8., 14., 0.45],
                [11., -70., 6., 4., 6., 9., 0.],
                [-8., -75., 4., 2., 2.7, -9., 0.],
                [-3., -92., 8., 3., 1.8, 19., 0.],
            ],
        ),
        Game::Flying => (
            0x037d8582,
            0x0b5f804b,
            6.4,
            &[
                [132., -161., 88., 48., 67., -82., 0.77],
                [-150., -297., 108., 69., 85., 82., 0.88],
                [157., -416., 121., 62., 54., -99., 0.85],
                [-101., -477., 53., 32., 32., 95., 0.64],
                [97., -630., 99., 49., 57., -17., 0.8],
                [-91., -627., 64., 37., 19., 7., 0.64],
                [-81., -121., 42., 18., 16., 89., 0.47],
            ],
        ),
    };
    for (index, &[x, z, length, depth, height, bearing, density]) in coast.iter().enumerate() {
        let mut seed = Seed(52819 + index as u32 * 4731);
        let (s, c) = bearing.to_radians().sin_cos();
        let front = vec3(s, 0., c);
        let side = vec3(c, 0., -s);
        let phase = seed.unit() * TAU;
        let steps = if length < 10. {
            24
        } else if game == Game::Flying {
            40
        } else {
            56
        };
        let mut prev = [Vec3::ZERO; SECTION.len()];
        for i in 0..=steps {
            let t = i as f32 / steps as f32;
            let a = TAU * t;
            let taper = (0.5 * a).sin().max(0.).powf(0.55);
            let bite = (a * 3. + phase).sin() * 0.14
                + (a * 7. - phase).cos() * 0.078
                + seed.signed() * 0.055;
            let profile = 0.83
                + 0.21 * (a + phase).sin()
                + 0.14 * (a * 4. + phase).cos()
                + 0.067 * (a * 11. - phase).sin()
                + 0.053 * seed.signed();
            let base = vec3(x, SEA, z)
                + side * (length * (2. * t - 1.))
                + front * (depth * 0.12 * (2. * a + phase).sin());
            let section = SECTION.map(|(v, y)| {
                let d =
                    (v * (0.85 + 0.15 * (a + phase).cos()) + bite + seed.signed() * 0.026) * taper;
                let h = height * (profile * y + 0.028 * seed.signed()) * taper;
                base + front * (depth * d) + Vec3::Y * (h - 0.23 * (1. - taper))
            });
            if i > 0 {
                let block = tint(rock, 1. + seed.signed() * 0.087);
                for j in 0..SECTION.len() - 1 {
                    let color = match j {
                        0 => tint(block, 0.64),
                        2 | 5 | 7 => tint(block, 0.87),
                        8..=13 if seed.unit() < density + 0.13 => {
                            tint(sward, 1. + seed.signed() * 0.12)
                        }
                        _ => block,
                    };
                    let [a, b, c, d] = [prev[j], section[j], prev[j + 1], section[j + 1]];
                    if i > 1 {
                        face([a, b, c], color);
                    }
                    if i < steps {
                        face([b, d, c], color);
                    }
                }
            }
            if taper > 0.33 {
                // Clusters follow the bedding. Detached splinters break the
                // shoreline and the darker tones mark the tidal zone.
                for j in [0, 2, 4, 6, 8] {
                    let shoal = j == 0;
                    if seed.unit() < if shoal { 0.62 } else { 0.31 } {
                        let axis = (side + front * seed.signed() * 0.53).normalize();
                        let size = depth * taper * (0.054 + seed.unit().powi(2) * 0.135);
                        let mut p = section[j];
                        if shoal {
                            p.y = SEA - size * 0.11;
                        }
                        let tone = tint(
                            rock,
                            if shoal {
                                0.68
                            } else {
                                0.81 + seed.unit() * 0.29
                            },
                        );
                        shard(p, axis, size, tone, &mut seed, &mut face);
                        if shoal || seed.unit() < 0.58 {
                            let q = p + axis * size * 0.83 + front * size * 0.32;
                            shard(
                                q,
                                axis,
                                size * (0.33 + 0.38 * seed.unit()),
                                tint(tone, 0.92),
                                &mut seed,
                                &mut face,
                            );
                        }
                    }
                }
                for &p in &section[9..=12] {
                    if seed.unit() < density * (0.81 + 0.43 * (5. * a + phase).cos()) {
                        spruce(p, tree * (0.46 + seed.unit() * 0.88), &mut seed, &mut face);
                    }
                }
                if game == Game::Flying && index == 0 && i == steps / 2 {
                    cascade(section[8], front, side, &mut face);
                }
            }
            prev = section;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn conifer_sprays_share_the_material_diagonal() {
        for game in Game::ALL {
            let mut expected = None;
            let mut count = 0;
            emit(game, |[a, b, c], color| {
                if let Some(pair) = expected.take() {
                    assert_eq!((a, b, color), pair);
                    count += 1;
                } else if color >> 24 == 18 {
                    expected = Some((a, c, color + (1 << 24)));
                } else {
                    assert_ne!(color >> 24, 19);
                }
            });
            assert!(expected.is_none() && count > 0);
        }
    }

    #[test]
    fn bounded_repeatable_offshore_mesh() {
        for game in Game::ALL {
            let (left, right, far, near) = match game {
                Game::Hyper => (-41., 41., -61., 33.),
                Game::Adventure => (-13.5, 13.5, -24., 18.),
                Game::Driving => (-47., 47., -168., 36.),
                Game::Skating => (-11., 11., -60., 10.),
                Game::Flying => (-55., 65., -530., 30.),
            };
            let scan = || {
                let mut n = 0;
                let mut hash = 0xcbf29ce484222325u64;
                emit(game, |tri, color| {
                    assert!(tri.iter().all(|p| p.is_finite()));
                    assert!(
                        tri.iter().all(|p| p.x < left)
                            || tri.iter().all(|p| p.x > right)
                            || tri.iter().all(|p| p.z < far)
                            || tri.iter().all(|p| p.z > near),
                        "{game:?} {tri:?}"
                    );
                    let [a, b, c] = tri;
                    assert!(
                        (b - a).cross(c - a).length_squared() > 1e-14,
                        "{game:?} {tri:?}"
                    );
                    for word in tri
                        .into_iter()
                        .flat_map(|p| p.to_array().map(f32::to_bits))
                        .chain([color])
                    {
                        hash = (hash ^ u64::from(word)).wrapping_mul(0x100000001b3);
                    }
                    n += 1;
                });
                (n, hash)
            };
            let receipt = scan();
            println!("{game:?} {receipt:?}");
            assert!((5000..=55000).contains(&receipt.0));
            assert_eq!(receipt, scan());
        }
    }
}
