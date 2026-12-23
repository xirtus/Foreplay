// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A street deck with trucks and wheels, in the rig's frame: the middle of the
//! deck at the origin, the nose at +Z, +Y up, wheels on the ground at
//! `-DECK_RIDE_HEIGHT`.

use crate::SkateMesh;
use bevy_math::{Vec2, Vec3};
use foreplay_physics::skate_v2::{DECK_HALF_LENGTH, DECK_HALF_WIDTH, DECK_RIDE_HEIGHT};

/// Where the trucks sit from the middle (`m`), and the wheels' size.
pub const TRUCK_Z: f32 = 0.185;
pub const WHEEL_X: f32 = 0.088;
pub const WHEEL_RADIUS: f32 = 0.027;
const PLY: f32 = 0.0115;

/// What a part of the board is made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BoardPart {
    Grip,
    /// The seven plies seen from the side.
    Edge,
    /// The painted underside.
    Graphic,
    Truck,
    Wheel,
}

/// Height of the deck's top above its middle: concave across, kicked up at both ends.
#[must_use]
pub fn deck_top(x: f32, z: f32) -> f32 {
    let kick = (z.abs() - 0.225).max(0.0);
    // The bend is eased in over the first centimetres.
    let kick = 0.36 * (kick * kick / (kick + 0.035));
    let concave = 0.009 * (x / DECK_HALF_WIDTH).powi(2) * (1.0 - kick * 6.0).clamp(0.3, 1.0);
    kick + concave
}

/// Half the deck's width at `z`: straight sides, round ends.
fn half_width(z: f32) -> f32 {
    let end = (z.abs() - (DECK_HALF_LENGTH - 0.115)).max(0.0) / 0.115;
    DECK_HALF_WIDTH * (1.0 - end.min(1.0).powf(2.3)).max(0.0).sqrt()
}

fn deck() -> [(BoardPart, SkateMesh); 3] {
    const NZ: usize = 72;
    const NX: usize = 12;
    let point = |i: usize, k: usize, down: f32| {
        // Closer together towards the round ends.
        let t = (i as f32 / NZ as f32 * std::f32::consts::PI).cos();
        let z = -t * DECK_HALF_LENGTH * 0.9995;
        let x = half_width(z) * (2.0 * k as f32 / NX as f32 - 1.0);
        Vec3::new(x, deck_top(x, z) - down, z)
    };
    let face = |down: f32| {
        let mut m = SkateMesh::default();
        for i in 0..=NZ {
            for k in 0..=NX {
                let p = point(i, k, down);
                let e = 0.002;
                let n = Vec3::new(
                    deck_top(p.x - e, p.z) - deck_top(p.x + e, p.z),
                    2.0 * e,
                    deck_top(p.x, p.z - e) - deck_top(p.x, p.z + e),
                );
                m.positions.push(p);
                m.normals
                    .push(n.normalize() * if down > 0.0 { -1.0 } else { 1.0 });
            }
        }
        for i in 0..NZ {
            for k in 0..NX {
                let a = (i * (NX + 1) + k) as u32;
                let (b, c, d) = (a + 1, a + NX as u32 + 1, a + NX as u32 + 2);
                m.triangles.extend([[a, c, d], [a, d, b]]);
            }
        }
        m
    };
    let mut edge = SkateMesh::default();
    for k in [0, NX] {
        for i in 0..NZ {
            let (a, b) = (point(i, k, 0.0), point(i + 1, k, 0.0));
            let along = b - a;
            let n = Vec3::new(along.z, 0.0, -along.x).normalize_or(Vec3::X)
                * if k == 0 { -1.0 } else { 1.0 };
            let d = Vec3::Y * PLY;
            edge.quad([a, b, b - d, a - d], n);
        }
    }
    [
        (BoardPart::Grip, face(0.0)),
        (BoardPart::Edge, edge),
        (BoardPart::Graphic, face(PLY)),
    ]
}

/// A solid turned about the x axis from `profile` (x, radius), about `centre`.
fn turned(profile: &[Vec2], centre: Vec3, sides: usize) -> SkateMesh {
    let mut m = SkateMesh::default();
    for w in profile.windows(2) {
        let d = w[1] - w[0];
        let n = Vec2::new(-d.y, d.x).normalize_or(Vec2::Y);
        for k in 0..sides {
            let at = |p: Vec2, k: usize| {
                let (s, c) = (k as f32 / sides as f32 * std::f32::consts::TAU).sin_cos();
                (
                    centre + Vec3::new(p.x, p.y * c, p.y * s),
                    Vec3::new(n.x, n.y * c, n.y * s),
                )
            };
            let i = m.positions.len() as u32;
            for (p, n) in [at(w[0], k), at(w[1], k), at(w[1], k + 1), at(w[0], k + 1)] {
                m.positions.push(p);
                m.normals.push(n);
            }
            m.triangles.extend([[i, i + 1, i + 2], [i, i + 2, i + 3]]);
        }
    }
    m
}

/// Every part of the board that does not spin.
#[must_use]
pub fn board_mesh() -> Vec<(BoardPart, SkateMesh)> {
    let mut parts = deck().to_vec();
    let axle = WHEEL_RADIUS - DECK_RIDE_HEIGHT;
    let mut truck = SkateMesh::default();
    for side in [-1.0, 1.0] {
        let z = side * TRUCK_Z;
        // Axle, hanger, the post up to the baseplate, the plate.
        truck.append(&SkateMesh::tube(
            &[Vec3::new(-0.107, axle, z), Vec3::new(0.107, axle, z)],
            0.004,
            10,
            false,
        ));
        truck.append(&turned(
            &[
                Vec2::new(-0.066, 0.0),
                Vec2::new(-0.066, 0.0095),
                Vec2::new(-0.02, 0.014),
                Vec2::new(0.02, 0.014),
                Vec2::new(0.066, 0.0095),
                Vec2::new(0.066, 0.0),
            ],
            Vec3::new(0.0, axle, z),
            18,
        ));
        let (low, high) = (
            Vec3::new(0.0, axle + 0.004, z),
            Vec3::new(0.0, -PLY - 0.004, z - side * 0.022),
        );
        truck.append(&SkateMesh::tube(&[low, high], 0.0125, 14, false));
        truck.append(&SkateMesh::tube(
            &[
                low + Vec3::new(0.0, 0.0, side * 0.026),
                Vec3::new(0.0, -PLY - 0.004, z + side * 0.03),
            ],
            0.008,
            12,
            false,
        ));
        let plate = [-1.0, 1.0].map(|k| Vec3::new(0.0, -PLY - 0.004, z + k * 0.040));
        for x in [-0.019, 0.0, 0.019] {
            truck.append(&SkateMesh::tube(
                &plate.map(|p| p + Vec3::X * x),
                0.0065,
                8,
                false,
            ));
        }
    }
    parts.push((BoardPart::Truck, truck));
    parts
}

/// One wheel about the origin, and where the four go. They spin about x.
#[must_use]
pub fn wheel_mesh() -> (SkateMesh, [Vec3; 4]) {
    let (w, r) = (0.0165, WHEEL_RADIUS);
    let mesh = turned(
        &[
            Vec2::new(-w * 0.72, 0.0),
            Vec2::new(-w * 0.72, r * 0.45),
            Vec2::new(-w, r * 0.62),
            Vec2::new(-w, r * 0.82),
            Vec2::new(-w * 0.62, r),
            Vec2::new(w * 0.62, r),
            Vec2::new(w, r * 0.82),
            Vec2::new(w, r * 0.62),
            Vec2::new(w * 0.72, r * 0.45),
            Vec2::new(w * 0.72, 0.0),
        ],
        Vec3::ZERO,
        28,
    );
    let y = r - DECK_RIDE_HEIGHT;
    let at = [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)]
        .map(|(x, z)| Vec3::new(x * WHEEL_X, y, z * TRUCK_Z));
    (mesh, at)
}
