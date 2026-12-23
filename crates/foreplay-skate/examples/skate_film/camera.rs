// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Cameras people film skating with: a long lens from the side, and a fisheye
//! held low right next to the board.

use bevy_math::{Quat, Vec2, Vec3};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Lens {
    /// Height of the picture (`°`).
    Long(f32),
    /// Half the picture's height covers this angle (`°`); the corners go dark.
    Fisheye(f32),
}

/// A camera at one moment.
#[derive(Clone, Copy, Debug)]
pub struct Eye {
    pub at: Vec3,
    /// -Z looks ahead, +X right, +Y up.
    pub turn: Quat,
    pub lens: Lens,
    /// The skater is not seen nearer than this (`m`): a camera on their own head.
    pub clear: f32,
}

impl Eye {
    pub fn new(at: Vec3, to: Vec3, roll: f32, lens: Lens) -> Self {
        Self::tilted(at, to, Vec3::Y, roll, lens)
    }

    /// With `over` up in the picture.
    pub fn tilted(at: Vec3, to: Vec3, over: Vec3, roll: f32, lens: Lens) -> Self {
        let back = (at - to).normalize_or(Vec3::Z);
        let right = over.cross(back).normalize_or(Vec3::X);
        let up = back.cross(right);
        let turn = Quat::from_mat3(&bevy_math::Mat3::from_cols(right, up, back))
            * Quat::from_rotation_z(roll);
        Self {
            at,
            turn,
            lens,
            clear: 0.0,
        }
    }

    /// The ray through `p` (-1..1, up positive) and how bright the lens is there.
    pub fn ray(&self, p: Vec2, aspect: f32) -> Option<(Vec3, f32)> {
        let q = Vec2::new(p.x * aspect, p.y);
        match self.lens {
            Lens::Long(high) => {
                let k = (high.to_radians() * 0.5).tan();
                let dim = 1.0 - 0.10 * q.length_squared() / 4.0;
                Some((
                    self.turn * Vec3::new(q.x * k, q.y * k, -1.0).normalize(),
                    dim,
                ))
            }
            Lens::Fisheye(half) => {
                let r = q.length();
                // A camera on a head fills the picture.
                let edge = if self.clear > 0.0 { 2.0 } else { 1.62 };
                let dim = 1.0 - crate::world::step(edge, edge + 0.24, r);
                if dim <= 0.0 {
                    return None;
                }
                let a = r * half.to_radians();
                let (s, c) = a.sin_cos();
                let side = q / r.max(1e-6) * s;
                Some((
                    self.turn * Vec3::new(side.x, side.y, -c),
                    dim * (1.0 - 0.12 * r * r / 3.0),
                ))
            }
        }
    }

    /// Width of a pixel a metre away.
    pub fn spread(&self, high: f32) -> f32 {
        match self.lens {
            Lens::Long(a) => 2.0 * (a.to_radians() * 0.5).tan() / high,
            Lens::Fisheye(a) => 2.0 * a.to_radians() / high,
        }
    }
}
