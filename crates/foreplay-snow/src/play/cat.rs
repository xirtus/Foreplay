//! A tracked snowcat with a hydraulic blade. Its tracks press the snow, the blade cuts the ground to a
//! set height and rolls a wave of snow ahead of itself, spilling some to the sides, and it breaks
//! through built snow. Every kilogram it moves is put back somewhere. A port of the browser snowcat;
//! what it looks like is in [`super::machine`].
use super::c3;
use crate::debris::Sphere;
use crate::util::{clamp, lerp};
use crate::volume::Blob;
use crate::{Snow, v3};
use bevy_math::{EulerRot, Quat, Vec2, Vec3};

/// Half the track gauge and half the length the hull is set on.
const W: f32 = 0.54;
const L: f32 = 0.95;

#[derive(Debug, Default)]
pub struct Cat {
    /// someone is driving it
    pub on: bool,
    /// it has been brought out and stands somewhere
    pub here: bool,
    /// where it stands, its heading (forward is (sin, cos)), speed and track travel
    pub p: Vec3,
    pub yaw: f32,
    pub v: f32,
    s: f32,
    /// 0 down to 1 raised
    pub lift: f32,
    pitch: f32,
    roll: f32,
    y: Option<f32>,
    /// snow being pushed, kg per second (smoothed)
    pub pile: f32,
}
impl Cat {
    pub fn new() -> Cat {
        Cat::default()
    }
    /// How far its tracks have run.
    pub fn travel(&self) -> f32 {
        self.s
    }
    pub fn turn(&self) -> Quat {
        Quat::from_euler(EulerRot::YXZ, self.yaw, self.pitch, self.roll)
    }
    fn fwd(&self) -> Vec3 {
        Vec3::new(self.yaw.sin(), 0.0, self.yaw.cos())
    }
    pub fn warp(&mut self, x: f32, z: f32, yaw: f32) {
        (self.p, self.yaw, self.v, self.y, self.here) =
            (Vec3::new(x, 0.0, z), yaw, 0.0, None, true);
    }
    /// Drive for `dt`: `gas` -1..1, `steer` -1..1 (left), `up` raises the blade. `push` keeps it out of
    /// trees and walls (returns how far it moves the cat).
    pub fn drive(
        &mut self,
        s: &mut Snow,
        gas: f32,
        steer: f32,
        up: f32,
        dt: f32,
        push: impl Fn(Vec2) -> Vec2,
    ) {
        let f = self.fwd();
        let r = Vec3::new(-f.z, 0.0, f.x);
        let load = clamp(self.pile / 60.0, 0.0, 1.0);
        let top = 4.6 * (1.0 - 0.45 * load);
        let rate = if gas != 0.0 { 1.1 } else { 2.2 };
        self.v += (clamp(gas * top, -1.6, top) - self.v) * (dt * rate).min(1.0);
        let turning = 0.35 + 0.5 * clamp(self.v.abs() / 3.0, 0.0, 1.0);
        self.yaw += steer * dt * turning * if self.v < -0.1 { -1.0 } else { 1.0 };
        let next = self.p + f * (self.v * dt);
        if next.x.abs() < 18.0 && next.z.abs() < 18.0 {
            (self.p.x, self.p.z) = (next.x, next.z);
        } else {
            self.v *= 0.5;
        }
        let out = push(Vec2::new(self.p.x, self.p.z));
        if out.length() > 0.004 {
            self.v *= 0.8;
        }
        (self.p.x, self.p.z) = (self.p.x + out.x, self.p.z + out.y);
        self.s += self.v * dt;
        self.lift += (up - self.lift) * (dt * 3.0).min(1.0);
        // sit on the snow under the four corners of the tracks
        let at = |a: f32, b: f32| {
            let q = self.p + f * a + r * b;
            s.f.surf(q.x, q.z)
        };
        let (a, b, c, d) = (at(L, W), at(L, -W), at(-L, W), at(-L, -W));
        let m = (a + b + c + d) * 0.25;
        let y = self.y.map_or(m, |y| lerp(y, m, 1.0 - (-dt * 7.0).exp()));
        self.y = Some(y);
        self.pitch = lerp(
            self.pitch,
            (c + d - a - b).atan2(4.0 * L),
            1.0 - (-dt * 5.0).exp(),
        );
        self.roll = lerp(
            self.roll,
            (b + d - a - c).atan2(4.0 * W),
            1.0 - (-dt * 5.0).exp(),
        );
        self.p.y = y;
        // the blade breaks through built snow
        let (bx, bz) = (self.p.x + f.x * 1.95, self.p.z + f.z * 1.95);
        let mut hit = false;
        if self.v > 0.2 && self.lift < 0.8 {
            // From the tracks up to the roof, whatever is piled up before the blade: what that
            // leaves hanging the cab knocks off.
            let y = self.p.y;
            // The blade feels every 0.4 m. The cab's front feels every 0.2 m, so that no thin rest
            // between two places comes in to the driver.
            let blade = (-3..=3).map(|i| (1.95, i as f32 * 0.4, 0.25, 0.45, 5));
            let front = (-6..=6).map(|i| (1.05, i as f32 * 0.2, 0.25, 0.2, 10));
            for (ahead, i, low, gap, count) in blade.chain(front) {
                let (x, z) = (self.p.x + f.x * ahead + r.x * i, self.p.z + f.z * ahead + r.z * i);
                for h in (0..count).map(|k| low + gap * k as f32) {
                    if s.w.sample(v3(x, y + h, z)) < 0.02 {
                        let seed = s.d.rng.f() * 90.0;
                        let kg = s.world_sub(
                            &Blob {
                                c: v3(x, y + h, z),
                                r: v3(0.34, 0.36, 0.24),
                                q: Quat::from_rotation_y(self.yaw).to_array(),
                                rough: 0.5,
                                facets: 0.2,
                                seed,
                            },
                            0.03,
                        );
                        if kg > 0.0 {
                            let vel =
                                v3(f.x * self.v * 1.3, 1.2 + self.v * 0.4, f.z * self.v * 1.3);
                            let n = v3(f.x * 0.7, 0.7, f.z * 0.7);
                            s.burst(v3(x, y + h, z), vel, kg, 0.26, 1.2 + self.v * 0.3, 330.0, n);
                        }
                        if kg > 0.2 {
                            hit = true;
                            self.v *= 0.93;
                        }
                    }
                }
            }
            if hit {
                s.world_fall(v3(bx, self.p.y + 1.0, bz), 2.4);
            }
        }
        if self.v.abs() > 0.05 {
            // tracks press, the blade cuts and rolls a wave ahead of itself
            for sd in [-1.0f32, 1.0] {
                for a in [-0.8, 0.0, 0.8] {
                    let q = self.p + f * a + r * (sd * W);
                    s.f.apply_contact(&foreplay_ground::GroundContact {
                        flat: 0.5,
                        ..foreplay_ground::GroundContact::paw([q.x, q.z], 0.0, 0.26, 60.0)
                    });
                }
            }
            if self.v > 0.1 && self.lift < 0.6 {
                let (bx, bz) = (self.p.x + f.x * 1.85, self.p.z + f.z * 1.85);
                let base = s.f.ground_h(bx, bz) + 0.10 + self.lift * 0.5;
                let kg = s.f.carve_quad(
                    bx,
                    bz,
                    self.yaw,
                    1.17,
                    (self.v * dt * 1.2).max(0.07),
                    base,
                    0.07,
                    0.05,
                );
                self.pile = lerp(self.pile, kg / dt.max(0.004) * 0.4, dt * 3.0);
                if kg > 0.0 {
                    let spray = clamp(0.10 + self.v * 0.05, 0.0, 0.38);
                    let hp = s.f.surf(bx + f.x * 0.35, bz + f.z * 0.35) - base;
                    let fa = 0.52 * (1.0 - 0.85 * clamp((hp - 0.30) / 0.45, 0.0, 1.0));
                    let ahead = kg * (1.0 - spray) * fa;
                    let side = kg * (1.0 - spray) * (1.0 - fa) * 0.5;
                    for i in -2..=2 {
                        let q = Vec3::new(bx, 0.0, bz) + f * 0.30 + r * (i as f32 * 0.44);
                        s.f.deposit(q.x, q.z, ahead / 5.0, 0.20, 0.15, 0.0, 260.0, 1.0, 1.0);
                    }
                    for sd in [-1.0f32, 1.0] {
                        let u = s.d.rng.s() * 0.25;
                        let k = 1.36 + s.d.rng.f() * 0.30;
                        let q = Vec3::new(bx, 0.0, bz) + f * u + r * (sd * k);
                        let (sx, sz, yaw) = (
                            0.13 + 0.1 * s.d.rng.f(),
                            0.15 + 0.1 * s.d.rng.f(),
                            s.d.rng.f() * 3.0,
                        );
                        s.f.deposit(q.x, q.z, side, sx, sz, yaw, 250.0, 1.0, 1.2);
                    }
                    let n = 5;
                    for i in 0..n {
                        let w = (i as f32 / (n - 1) as f32 - 0.5) * 2.3 + s.d.rng.s() * 0.15;
                        let q = Vec3::new(bx, 0.0, bz) + f * 0.3 + r * w;
                        let y = s.f.surf(q.x, q.z) + 0.06;
                        let p = Vec3::new(bx, y, bz) + f * 0.22 + r * w;
                        let vel = f * (self.v * 1.15)
                            + r * (w * 1.1)
                            + Vec3::Y * (0.7 + self.v * 0.38 + s.d.rng.f() * 0.7);
                        s.burst(
                            c3(p),
                            c3(vel),
                            kg * spray / n as f32,
                            0.11,
                            0.5 + self.v * 0.22,
                            230.0,
                            v3(0.0, 1.0, 0.0),
                        );
                    }
                    for sd in [-1.0f32, 1.0] {
                        if s.d.rng.f() < 0.5 {
                            let p = Vec3::new(bx, s.f.surf(bx, bz) + 0.3, bz) + r * (sd * 1.2);
                            let vel = r * (sd * 1.6) + f * (self.v * 0.5) + Vec3::Y;
                            s.grain(c3(p), c3(vel), 0.16, 0.0, 2.2, true);
                        }
                    }
                }
            } else {
                self.pile = lerp(self.pile, 0.0, dt * 3.0);
            }
        }
    }
    /// Loose snow is pushed aside by the machine.
    pub fn spheres(&self, s: &mut Snow) {
        let f = self.fwd();
        for (a, r, y) in [(1.1, 0.62, 0.7), (0.2, 0.75, 1.0), (-0.8, 0.7, 0.8)] {
            let c = self.p + f * a + Vec3::Y * y;
            s.d.spheres.push(Sphere {
                c: c3(c),
                r,
                v: c3(f * self.v),
            });
        }
    }
    /// How far a walker of radius `r` at `q` (x, z) is pushed out of the parked machine.
    pub fn push(&self, q: Vec2, r: f32) -> Vec2 {
        if !self.here || self.on {
            return Vec2::ZERO;
        }
        let f = self.fwd();
        let rt = Vec2::new(-f.z, f.x);
        let d = q - Vec2::new(self.p.x, self.p.z);
        let (a, b) = (d.dot(Vec2::new(f.x, f.z)), d.dot(rt));
        // the hull with its blade: a box 1.25 wide from 1.4 behind to 2.1 ahead
        let (hw, back, front) = (0.62 + r, -1.4 - r, 2.1 + r);
        if b.abs() >= hw || a <= back || a >= front {
            return Vec2::ZERO;
        }
        let out = [(hw - b.abs(), 0), (a - back, 1), (front - a, 2)];
        let (m, k) = out
            .iter()
            .fold((9.0, 0), |m, o| if o.0 < m.0 { *o } else { m });
        let fw = Vec2::new(f.x, f.z);
        match k {
            0 => rt * (m * b.signum()),
            1 => -fw * m,
            _ => fw * m,
        }
    }
}
