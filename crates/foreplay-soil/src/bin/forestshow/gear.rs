// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! What the film brings along: a digging spade and a pair of bare hands (the sand's).
use bevy_math::{Mat3, Mat4, Quat, Vec3};
use foreplay_sand::Shore;
use foreplay_sand::play::glove::{self, BONES, Hand};
use foreplay_soil::Piece;
use foreplay_soil::shapes::{Mesh, Vertex};

pub const STEEL: f32 = 0.0;
pub const WOOD: f32 = 1.0;
pub const SKIN: f32 = 2.0;

/// Where a mesh goes.
pub fn put(proto: u32, m: Mat4, of: f32) -> Piece {
    let r = |i| m.row(i).to_array();
    Piece {
        m: [r(0), r(1), r(2)],
        proto,
        seed: 7,
        a: of,
        sat: 0.0,
    }
}

/// A grid of points bent into a surface; `closed` joins the last column to the first.
fn sheet(m: &mut Mesh, (nu, nv): (u32, u32), closed: bool, f: impl Fn(f32, f32) -> (Vec3, f32)) {
    let base = m.v.len() as u32;
    let d = 1e-3;
    for j in 0..=nv {
        for i in 0..=nu {
            let (u, v) = (i as f32 / nu as f32, j as f32 / nv as f32);
            let (p, aux) = f(u, v);
            let n = (f(u + d, v).0 - f(u - d, v).0).cross(f(u, v + d).0 - f(u, v - d).0);
            m.v.push(Vertex {
                pos: p.to_array(),
                normal: n.normalize_or(Vec3::Y).to_array(),
                uv: [0.0, 0.0],
                aux,
            });
        }
    }
    let w = nu + 1;
    for j in 0..nv {
        for i in 0..nu {
            let a = base + j * w + i;
            let _ = closed;
            m.i.extend_from_slice(&[a, a + 1, a + w, a + 1, a + w + 1, a + w]);
        }
    }
}

/// The spade: steel, then wood. Tip at the origin, shaft up +y, the hollow of the blade to +z.
pub fn spade() -> [Mesh; 2] {
    const W: f32 = 0.088;
    const H: f32 = 0.275;
    let blade = |u: f32, v: f32, back: f32| {
        let x = (u * 2.0 - 1.0).clamp(-1.0, 1.0);
        // a slightly rounded cutting edge, straight sides, square shoulders
        let foot = 0.022 * x * x;
        let y = foot + (H - foot) * v;
        let half = W * (1.0 - 0.10 * (1.0 - v).powi(2));
        let hollow = 0.016 * x * x + 0.010 * (v * 2.0 - 1.0).powi(2);
        Vec3::new(x * half, y, hollow - back * 0.0028)
    };
    let mut steel = Mesh::default();
    // fresh soil sticks low on the blade
    let dirt = |v: f32| 0.42 * (1.0 - v).powf(0.7) + 0.04;
    sheet(&mut steel, (24, 24), false, |u, v| {
        (blade(u, v, 0.0), dirt(v))
    });
    sheet(&mut steel, (24, 24), false, |u, v| {
        (blade(1.0 - u, v, 1.0), dirt(v))
    });
    // the rim between both faces
    let rim = |t: f32, k: f32| {
        let t = t.rem_euclid(1.0) * 4.0;
        let f = t.fract();
        let (u, v) = match t as i32 {
            0 => (f, 0.0),
            1 => (1.0, f),
            2 => (1.0 - f, 1.0),
            _ => (0.0, 1.0 - f),
        };
        blade(u, v, 1.0 - k)
    };
    sheet(&mut steel, (96, 1), true, |t, k| (rim(t, k), 0.3));
    let tube = |m: &mut Mesh, y0: f32, y1: f32, r: &dyn Fn(f32) -> f32, z: &dyn Fn(f32) -> f32| {
        sheet(m, (20, 24), true, |u, v| {
            let a = -u * std::f32::consts::TAU;
            let y = y0 + (y1 - y0) * v;
            (Vec3::new(r(v) * a.cos(), y, z(v) + r(v) * a.sin()), 0.05)
        });
    };
    // socket: the blade folds up round the shaft
    tube(
        &mut steel,
        H - 0.085,
        H + 0.13,
        &|v| 0.012 + 0.0085 * v.sqrt(),
        &|v| 0.004 + 0.004 * v,
    );
    let mut wood = Mesh::default();
    tube(&mut wood, H + 0.12, 0.93, &|v| 0.0178 - 0.002 * v, &|v| {
        0.008 - 0.010 * (v * std::f32::consts::PI).sin()
    });
    // D handle: a round bar across the top
    sheet(&mut wood, (18, 12), true, |u, v| {
        let a = u * std::f32::consts::TAU;
        let r = 0.0165 * (1.0 - (v * 2.0 - 1.0).powi(8) * 0.5);
        (
            Vec3::new(
                (v * 2.0 - 1.0) * 0.062,
                0.94 + r * a.cos(),
                r * a.sin() + 0.008,
            ),
            0.0,
        )
    });
    [steel, wood]
}

/// Both hands and arms, right first.
pub struct Hands {
    mesh: [foreplay_sand::volume::Mesh; 2],
    skin: Vec<([u8; 4], [f32; 4])>,
    arm: Mesh,
    pub hand: [Hand; 2],
    pub elbow: [Vec3; 2],
}

impl Hands {
    pub fn new() -> Hands {
        let mut shore = Shore::new();
        let (r, l, skin) = glove::build(&mut shore, 0.0017);
        let arm = plain(&glove::forearm(&mut shore));
        Hands {
            mesh: [r, l],
            skin,
            arm,
            hand: [Hand::new(1.0), Hand::new(-1.0)],
            elbow: [Vec3::ZERO; 2],
        }
    }

    /// The four meshes as they are now: right hand, left hand, right arm, left arm.
    pub fn meshes(&self) -> [Mesh; 4] {
        let hand = |k: usize| {
            let bones: &[Mat4; BONES] = &self.hand[k].bones;
            let mut m = plain(&self.mesh[k]);
            for (v, (who, how)) in m.v.iter_mut().zip(&self.skin) {
                let (p, n) = (Vec3::from(v.pos), Vec3::from(v.normal));
                // soil on the fingers and the palm
                v.uv[0] =
                    0.10 + 0.22 * ((p.y - 0.06) / 0.12).clamp(0.0, 1.0) - 0.4 * n.z.max(0.0) * 0.3;
                let (mut q, mut o) = (Vec3::ZERO, Vec3::ZERO);
                for (b, w) in who.iter().zip(how) {
                    q += bones[*b as usize].transform_point3(p) * *w;
                    o += bones[*b as usize].transform_vector3(n) * *w;
                }
                v.pos = q.to_array();
                v.normal = o.normalize_or(Vec3::Y).to_array();
            }
            m
        };
        let arm = |k: usize| {
            let h = &self.hand[k];
            let y = (h.pos - self.elbow[k]).normalize_or(Vec3::Y);
            let z = (h.q * Vec3::Z)
                .reject_from_normalized(y)
                .normalize_or(Vec3::Z);
            let turn = Quat::from_mat3(&Mat3::from_cols(y.cross(z), y, z));
            // the wrist bone sits 0.40 up the arm
            let place = Mat4::from_rotation_translation(turn, h.pos - y * 0.398);
            let mut m = self.arm.clone();
            for v in &mut m.v {
                v.pos = place.transform_point3(v.pos.into()).to_array();
                v.normal = place.transform_vector3(v.normal.into()).to_array();
            }
            m
        };
        [hand(0), hand(1), arm(0), arm(1)]
    }
}

fn plain(m: &foreplay_sand::volume::Mesh) -> Mesh {
    Mesh {
        v: m.v
            .chunks_exact(8)
            .map(|v| Vertex {
                pos: [v[0], v[1], v[2]],
                normal: [v[3], v[4], v[5]],
                uv: [0.0, 0.0],
                aux: v[7],
            })
            .collect(),
        i: m.i.clone(),
    }
}
