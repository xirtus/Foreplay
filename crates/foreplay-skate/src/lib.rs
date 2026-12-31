// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Skateboarding for Foreplay games, on top of the Skate v2 rig in
//! `foreplay-physics`.
//!
//! - [`park`]: a concrete park grown from a seed: bowls, transitions, funbox,
//!   ledges, rail and manual pad, as one riding surface and as meshes.
//! - [`rider`]: the whole body of the skater, worked out every frame from what
//!   the board does. No motion clips.
//! - [`pilot`]: rides a list of tricks by itself, through the same input a
//!   player has.
//! - [`board`]: the skateboard's mesh.

pub mod board;
pub mod park;
pub mod pilot;
pub mod rider;

pub use park::{Park, ParkSpec};
pub use pilot::{Move, Pilot};
pub use rider::{Rider, SkaterBody};

/// A triangle mesh with one normal per vertex.
#[derive(Clone, Debug, Default)]
pub struct SkateMesh {
    pub positions: Vec<bevy_math::Vec3>,
    pub normals: Vec<bevy_math::Vec3>,
    pub triangles: Vec<[u32; 3]>,
}

impl SkateMesh {
    fn quad(&mut self, p: [bevy_math::Vec3; 4], n: bevy_math::Vec3) {
        let i = self.positions.len() as u32;
        self.positions.extend(p);
        self.normals.extend([n; 4]);
        self.triangles
            .extend([[i, i + 1, i + 2], [i, i + 2, i + 3]]);
    }

    pub fn append(&mut self, other: &SkateMesh) {
        let i = self.positions.len() as u32;
        self.positions.extend(&other.positions);
        self.normals.extend(&other.normals);
        self.triangles
            .extend(other.triangles.iter().map(|t| t.map(|v| v + i)));
    }

    /// A tube along `line`, `sides` round.
    #[must_use]
    pub fn tube(line: &[bevy_math::Vec3], radius: f32, sides: u32, closed: bool) -> Self {
        use bevy_math::Vec3;
        let (n, mut m) = (line.len(), Self::default());
        if n < 2 || sides < 3 {
            return m;
        }
        for i in 0..n {
            let (a, b) = if closed {
                (line[(i + n - 1) % n], line[(i + 1) % n])
            } else {
                (line[i.saturating_sub(1)], line[(i + 1).min(n - 1)])
            };
            let along = (b - a).normalize_or(Vec3::X);
            let side = along
                .cross(if along.y.abs() > 0.9 {
                    Vec3::X
                } else {
                    Vec3::Y
                })
                .normalize();
            let up = side.cross(along);
            for k in 0..sides {
                let (s, c) = (k as f32 / sides as f32 * std::f32::consts::TAU).sin_cos();
                let out = side * c + up * s;
                m.positions.push(line[i] + out * radius);
                m.normals.push(out);
            }
        }
        for i in 0..if closed { n } else { n - 1 } as u32 {
            let j = (i + 1) % n as u32;
            for k in 0..sides {
                let l = (k + 1) % sides;
                let v = |r: u32, k: u32| r * sides + k;
                m.triangles
                    .extend([[v(i, k), v(j, k), v(j, l)], [v(i, k), v(j, l), v(i, l)]]);
            }
        }
        if !closed {
            for (ring, flip) in [(0, false), (n as u32 - 1, true)] {
                for k in 1..sides - 1 {
                    let (a, b, c) = (ring * sides, ring * sides + k, ring * sides + k + 1);
                    m.triangles.push(if flip { [a, c, b] } else { [a, b, c] });
                }
            }
        }
        m
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::Vec3;

    #[test]
    fn tube_guards_degenerate_line_and_sides() {
        let seg = [Vec3::ZERO, Vec3::X];
        for closed in [false, true] {
            assert!(SkateMesh::tube(&[], 0.03, 8, closed).positions.is_empty());
            assert!(SkateMesh::tube(&[Vec3::ZERO], 0.03, 8, closed).positions.is_empty());
            for sides in 0..3 {
                assert!(SkateMesh::tube(&seg, 0.03, sides, closed).positions.is_empty());
            }
            let valid = SkateMesh::tube(&seg, 0.03, 3, closed);
            assert_eq!(valid.positions.len(), 6);
            assert!(!valid.triangles.is_empty());
            assert!(valid.positions.iter().all(|p| p.is_finite()));
        }
    }
}
