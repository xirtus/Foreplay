// SPDX-License-Identifier: MPL-2.0
//! A big ball rolled across the ground: it picks up a strip as wide as where it touches, but only
//! where the stuff will pack. Set down, it becomes built, so a smaller one can go on top: that is how
//! a snowman, or a sand one, is made. Works on any [`Ground`].
use super::c3;
use crate::ground::Ground;
use crate::util::{clamp, v3};
use crate::volume::{Blob, Mesh};
use bevy_math::{Mat3, Quat, Vec3};

/// The ball slot the roller grows in; the snow's hands use 0, 1 and 5 to 12.
pub const ROLL: usize = 2;

/// How far it turns about upright while it rolls one radian: a ball pushed by two hands never runs
/// quite straight.
pub const TWIST: f32 = 0.42;

#[derive(Debug)]
pub struct Roller {
    /// packed density a rolled ball is built at, kg/m3
    pub rho: f32,
    pub on: bool,
    /// centre and turn of the ball
    pub p: Vec3,
    pub q: Quat,
    pub r: f32,
    pub kg: f32,
    /// ground covered since the last strip was taken
    acc: f32,
    /// metres melted that the mesh does not show yet
    thaw: f32,
    /// bumped whenever the mesh changes
    pub changes: u32,
}
impl Default for Roller {
    /// Packing snow.
    fn default() -> Self {
        Roller::new(330.0)
    }
}
impl Roller {
    /// A roller for stuff that packs to `rho` kg/m3.
    pub fn new(rho: f32) -> Roller {
        Roller {
            rho,
            on: false,
            p: Vec3::ZERO,
            q: Quat::IDENTITY,
            r: 0.0,
            kg: 0.0,
            acc: 0.0,
            thaw: 0.0,
            changes: 0,
        }
    }
    /// Start a ball of radius `r` from the snow at (x, z).
    pub fn start(&mut self, s: &mut impl Ground, x: f32, z: f32, r: f32) {
        s.ball_mut(ROLL).clear(r * 2.6 / 43.0);
        let seed = s.rng().f() * 50.0;
        s.ball_mut(ROLL).add(
            &Blob {
                c: v3(0.0, 0.0, 0.0),
                r: v3(r, r * 0.94, r * 1.03),
                q: [0.0, 0.0, 0.0, 1.0],
                rough: 0.4,
                facets: 0.2,
                seed,
            },
            0.02,
            0.0,
        );
        let y = s.surf(x, z);
        let kg = s.carve(x, y, z, r * 1.3, r * 0.9, r * 1.3, 0.0, 0.7);
        s.ball_mut(ROLL).mass += kg;
        self.q = Quat::IDENTITY;
        self.info(s);
        self.on = true;
        self.p = Vec3::new(x, s.surf(x, z) + self.r, z);
        self.acc = 0.0;
        self.mesh(s);
    }
    fn info(&mut self, s: &impl Ground) {
        let b = s.ball(ROLL);
        (self.r, self.kg) = (b.r, b.mass);
    }
    fn mesh(&mut self, s: &mut impl Ground) {
        s.ball_mesh(ROLL);
        self.changes = self.changes.wrapping_add(1);
    }
    pub fn mesh_of<'a>(&self, s: &'a impl Ground) -> &'a Mesh {
        &s.ball(ROLL).mesh
    }
    /// How far its skin is from its middle, `n` from there in the ball's own frame, under something as
    /// big as a palm.
    pub fn skin(&self, s: &impl Ground, n: Vec3) -> f32 {
        let (u, b) = (n.any_orthonormal_vector(), s.ball(ROLL));
        let v = n.cross(u);
        let far = |n: Vec3| {
            let mut d = self.r * 1.35;
            for _ in 0..24 {
                let off = b.sample(c3(n * d));
                if off < 5e-4 {
                    break;
                }
                d -= off.max(1e-3);
            }
            d
        };
        let wide = 0.03 / self.r.max(0.05);
        [Vec3::ZERO, u, -u, v, -v].map(|o| far((n + o * wide).normalize())).into_iter().fold(0.0, f32::max)
    }
    /// Push the ball by (dx, dz) metres over `dt` seconds.
    pub fn roll(&mut self, s: &mut impl Ground, dx: f32, dz: f32, dt: f32) {
        let l = dx.hypot(dz);
        if l < 1e-5 || !self.on {
            return;
        }
        let (ax, az) = (self.p.x, self.p.z);
        self.p.x += dx;
        self.p.z += dz;
        let axis = Vec3::new(dz / l, 0.0, -dx / l);
        let turn = Quat::from_axis_angle(axis, l / self.r);
        self.q = (Quat::from_axis_angle(Vec3::Y, l / self.r * TWIST) * turn * self.q).normalize();
        let (coh, y, d) = (
            s.packs(self.p.x, self.p.z),
            s.surf(self.p.x, self.p.z),
            s.depth(self.p.x, self.p.z),
        );
        self.acc += l;
        if self.acc > self.r * 0.17 {
            let step = std::mem::take(&mut self.acc);
            // take a strip of ground as wide as the contact patch
            let w = self.r * 0.62;
            let th = d.min(0.018 + 0.05 * self.r);
            let got = if coh > 0.25 {
                s.carve_strip(
                    self.p.x,
                    self.p.z,
                    dx.atan2(dz),
                    w,
                    step * 0.75,
                    y - th * coh,
                    0.004,
                    0.03,
                )
            } else {
                0.0
            };
            let keep = got * clamp(coh * 1.1, 0.0, 1.0);
            if got - keep > 0.0 {
                s.spill(self.p.x, self.p.z, got - keep, 0.1, 0.1, 0.0);
            }
            let inv = self.q.inverse();
            if keep > 0.0 && self.r < 0.62 {
                // the strip wraps on where the ball meets the ground, as a curved slab
                let n = inv * Vec3::NEG_Y;
                let t = keep / self.rho / (w * 2.0 * step);
                let wob = 0.12 * (self.p.x * 9.0 + self.p.z * 7.0).sin();
                let side = inv * axis;
                let c = n * (self.r - t * 0.2) + side * (wob * self.r);
                let qq = Quat::from_mat3(&Mat3::from_cols(side, n, side.cross(n)));
                let seed = s.rng().f() * 99.0;
                s.ball_mut(ROLL).add(
                    &Blob {
                        c: c3(c),
                        r: v3(w * 1.05, t * 1.1 + self.r * 0.10, self.r * 0.36),
                        q: qq.to_array(),
                        rough: 0.55,
                        facets: 0.0,
                        seed,
                    },
                    self.r * 0.16,
                    keep,
                );
                s.ball_mut(ROLL).pat(c3(n), 0.22, 0.1);
                self.info(s);
                let b = s.ball(ROLL);
                if self.r > b.half() * 0.74 {
                    let vox = b.vox * 1.22;
                    s.ball_mut(ROLL).resample(vox, v3(0.0, 0.0, 0.0));
                    self.info(s);
                }
            } else if keep > 0.0 {
                s.ball_mut(ROLL).mass += keep;
                self.info(s);
            }
            // it presses its track flat and shoulders a little snow aside at both edges
            s.press(self.p.x, self.p.z, self.r * 0.7, 20.0 + self.kg * 2.0, 0.5);
            for sd in [-1.0, 1.0] {
                let (ox, oz) = (dz / l * w * sd, -dx / l * w * sd);
                let yb = s.surf(self.p.x, self.p.z) - 0.01;
                s.plough(
                    (ax + ox, az + oz),
                    (self.p.x + ox, self.p.z + oz),
                    0.05,
                    yb,
                    0.3,
                    0.25,
                    0.5,
                    dt.max(0.01),
                );
            }
            self.mesh(s);
        }
        let ty = s.surf(self.p.x, self.p.z) + self.r * 0.955;
        self.p.y += (ty - self.p.y) * (dt * 14.0).min(1.0);
    }
    /// The ball melts back by `d` metres, down to a head's size. Returns the kilograms that ran off.
    pub fn melt(&mut self, s: &mut impl Ground, d: f32) -> f32 {
        self.thaw += d;
        if !self.on || self.thaw < 0.001 || self.r - self.thaw < 0.08 {
            self.thaw = self.thaw.min(0.001);
            return 0.0;
        }
        let k = 1.0 - std::mem::take(&mut self.thaw) / self.r;
        let b = s.ball_mut(ROLL);
        b.scale(k);
        let kg = b.mass * (1.0 - k * k * k);
        b.mass -= kg;
        self.info(s);
        self.p.y = s.surf(self.p.x, self.p.z) + self.r * 0.955;
        self.mesh(s);
        kg
    }
    /// Pat the ball from world direction `n`.
    pub fn pat(&mut self, s: &mut impl Ground, n: Vec3, amount: f32) {
        let l = self.q.inverse() * n;
        s.ball_mut(ROLL).pat(c3(l), amount, 0.3);
        self.info(s);
        self.mesh(s);
    }
    /// Leave the ball where it is as built snow; returns the kilograms that went in.
    pub fn set(&mut self, s: &mut impl Ground, k: f32) -> f32 {
        let kg = s.build_ball(ROLL, c3(self.p), self.q.to_array(), k);
        s.ball_mut(ROLL).clear(0.01);
        self.on = false;
        self.r = 0.0;
        self.kg = 0.0;
        kg
    }
    /// Lift the ball onto built snow at `top` (a snowman's next ball), then set it.
    pub fn stack(&mut self, s: &mut impl Ground, top: Vec3, k: f32) -> f32 {
        self.p = top + Vec3::Y * (self.r * 0.70);
        self.set(s, k)
    }
    /// Where both hands go: on the ball's upper back, either side of the way it is pushed.
    pub fn hands(&self, ahead: Vec3) -> [(Vec3, Vec3, Vec3); 2] {
        let r = Vec3::new(-ahead.z, 0.0, ahead.x);
        [1.0, -1.0].map(|sd| {
            let c = self.p + r * (sd * self.r * 0.55) + Vec3::Y * (self.r * 0.55)
                - ahead * (self.r * 0.55);
            let n = (c - self.p).normalize_or(Vec3::Y);
            (self.p + n * (self.r + 0.004), -n, Vec3::Y + ahead * 0.5)
        })
    }
}
