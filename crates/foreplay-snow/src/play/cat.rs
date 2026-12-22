//! A tracked snowcat with a hydraulic blade. Its tracks press the snow, the blade cuts the ground to a
//! set height and rolls a wave of snow ahead of itself, spilling some to the sides, and it breaks
//! through built snow. Every kilogram it moves is put back somewhere. A port of the browser snowcat.
use super::c3;
use super::shapes::{ball, cuboid, cylinder, tube};
use crate::debris::Sphere;
use crate::util::{clamp, lerp};
use crate::volume::{Blob, Mesh};
use crate::{Snow, v3};
use bevy_math::{EulerRot, Quat, Vec2, Vec3};
use std::f32::consts::{FRAC_PI_2, PI};

/// Half the track gauge and half the length the hull is set on.
const W: f32 = 0.54;
const L: f32 = 0.95;
/// Track loop: cleats per side, loop length.
const N: usize = 32;
const LOOP: f32 = 3.98;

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
    pub body: Mesh,
    /// the cab with its windows and lamps
    pub cabin: Mesh,
    pub blade: Mesh,
    cleat: Mesh,
}
impl Cat {
    pub fn new() -> Cat {
        Cat {
            body: Self::body_mesh(),
            cabin: Self::cab_mesh(),
            blade: Self::blade_mesh(),
            cleat: {
                let mut m = Mesh::default();
                cuboid(
                    &mut m,
                    Vec3::ZERO,
                    Quat::IDENTITY,
                    Vec3::new(0.46, 0.035, 0.10),
                    13.0,
                );
                m
            },
            ..Default::default()
        }
    }
    fn body_mesh() -> Mesh {
        let mut m = Mesh::default();
        let id = Quat::IDENTITY;
        let rx = Quat::from_rotation_x;
        let v = Vec3::new;
        cuboid(&mut m, v(0.0, 0.74, -0.05), id, v(1.25, 0.42, 2.7), 11.0); // hull
        cuboid(&mut m, v(0.0, 1.02, -0.90), id, v(1.30, 0.30, 1.0), 11.0); // engine deck
        for i in 0..6 {
            cuboid(
                &mut m,
                v(0.0, 1.185, -0.6 - i as f32 * 0.11),
                id,
                v(1.0, 0.02, 0.03),
                13.0,
            );
        }
        cuboid(
            &mut m,
            v(0.0, 1.55, 0.905),
            rx(-0.27),
            v(1.02, 0.52, 0.02),
            7.0,
        ); // windscreen
        for s in [-1.0f32, 1.0] {
            cuboid(
                &mut m,
                v(s * 0.618, 1.56, 0.22),
                id,
                v(0.02, 0.50, 0.78),
                7.0,
            );
            cylinder(
                &mut m,
                v(s * 0.44, 0.98, 1.02),
                rx(FRAC_PI_2),
                0.085,
                0.085,
                0.05,
                20,
                14.0,
            );
            cylinder(
                &mut m,
                v(s * 0.4, 2.02, 0.55),
                rx(FRAC_PI_2),
                0.05,
                0.05,
                0.06,
                14,
                14.0,
            );
            cylinder(
                &mut m,
                v(s * 0.45, 0.70, 1.30),
                rx(1.45),
                0.035,
                0.035,
                0.8,
                10,
                13.0,
            );
            // track frames and road wheels
            cuboid(&mut m, v(s * W, 0.25, 0.0), id, v(0.34, 0.30, 1.95), 13.0);
            for i in 0..5 {
                let wheel = Quat::from_rotation_z(FRAC_PI_2);
                cylinder(
                    &mut m,
                    v(s * W, 0.23, -0.8 + i as f32 * 0.4),
                    wheel,
                    0.15,
                    0.15,
                    0.44,
                    18,
                    13.0,
                );
            }
        }
        cylinder(&mut m, v(0.45, 1.42, -0.95), id, 0.05, 0.05, 0.5, 12, 13.0); // exhaust
        m
    }
    fn cab_mesh() -> Mesh {
        let mut m = Mesh::default();
        let (id, rx, v) = (Quat::IDENTITY, Quat::from_rotation_x, Vec3::new);
        cuboid(&mut m, v(0.0, 1.42, 0.28), id, v(1.22, 1.02, 1.25), 11.0);
        cuboid(
            &mut m,
            v(0.0, 1.55, 0.905),
            rx(-0.27),
            v(1.02, 0.52, 0.02),
            7.0,
        ); // windscreen
        for s in [-1.0f32, 1.0] {
            cuboid(
                &mut m,
                v(s * 0.618, 1.56, 0.22),
                id,
                v(0.02, 0.50, 0.78),
                7.0,
            );
            cylinder(
                &mut m,
                v(s * 0.4, 2.02, 0.55),
                rx(FRAC_PI_2),
                0.05,
                0.05,
                0.06,
                14,
                14.0,
            );
        }
        ball(&mut m, v(0.0, 2.02, 0.1), 0.07, 7, 14.0); // beacon
        m
    }
    /// The mouldboard: a curved plate, ribs behind it and a cutting edge.
    fn blade_mesh() -> Mesh {
        let mut m = Mesh::default();
        let turn = Quat::from_rotation_x(-0.15) * Quat::from_rotation_z(FRAC_PI_2);
        tube(
            &mut m,
            Vec3::new(0.0, 0.52, -0.42),
            turn,
            0.62,
            0.62,
            2.35,
            40,
            11.0,
            -0.72,
            1.35,
            true,
        );
        for s in [-1.0f32, 0.0, 1.0] {
            cuboid(
                &mut m,
                Vec3::new(s * 0.9, 0.36, 0.10),
                Quat::from_rotation_x(-0.2),
                Vec3::new(0.05, 0.56, 0.09),
                13.0,
            );
        }
        cuboid(
            &mut m,
            Vec3::new(0.0, 0.035, 0.19),
            Quat::IDENTITY,
            Vec3::new(2.35, 0.05, 0.04),
            13.0,
        );
        m
    }
    pub fn turn(&self) -> Quat {
        Quat::from_euler(EulerRot::YXZ, self.yaw, self.pitch, self.roll)
    }
    fn fwd(&self) -> Vec3 {
        Vec3::new(self.yaw.sin(), 0.0, self.yaw.cos())
    }
    /// Where the blade hangs.
    pub fn blade_at(&self) -> Vec3 {
        self.p + self.turn() * Vec3::new(0.0, 0.02 + self.lift * 0.5, 1.62)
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
            for i in -2..=2 {
                let (x, z) = (bx + r.x * i as f32 * 0.48, bz + r.z * i as f32 * 0.48);
                let y = s.f.surf(x, z);
                for h in [0.25, 0.7] {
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
                let y = s.f.surf(bx, bz) + 0.5;
                s.world_fall(v3(bx, y, bz), 1.9);
            }
        }
        if self.v.abs() > 0.05 {
            // tracks press, the blade cuts and rolls a wave ahead of itself
            for sd in [-1.0f32, 1.0] {
                for a in [-0.8, 0.0, 0.8] {
                    let q = self.p + f * a + r * (sd * W);
                    s.f.press(q.x, q.z, 0.26, 60.0, 0.5);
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
    /// The cleats running round both track loops, in the world.
    pub fn cleats(&self) -> Mesh {
        let q = self.turn();
        let mut m = Mesh::default();
        let (l, r) = (1.42, 0.20);
        let arc = PI * r;
        for sd in [-1.0f32, 1.0] {
            for i in 0..N {
                let u = (i as f32 / N as f32 * LOOP - self.s).rem_euclid(LOOP);
                let (y, z, th) = if u < l {
                    (0.02, l / 2.0 - u, 0.0)
                } else if u < l + arc {
                    let t = (u - l) / r;
                    (0.02 + r - t.cos() * r, -l / 2.0 - t.sin() * r, t)
                } else if u < 2.0 * l + arc {
                    (0.02 + 2.0 * r, -l / 2.0 + (u - l - arc), PI)
                } else {
                    let t = (u - 2.0 * l - arc) / r;
                    (0.02 + r + t.cos() * r, l / 2.0 + t.sin() * r, PI + t)
                };
                let o = self.p + q * Vec3::new(sd * W, y + 0.05, z * 1.35);
                let qq = q * Quat::from_rotation_x(th);
                let base = (m.v.len() / 8) as u32;
                for v in self.cleat.v.chunks_exact(8) {
                    let (p, n) = (
                        o + qq * Vec3::new(v[0], v[1], v[2]),
                        qq * Vec3::new(v[3], v[4], v[5]),
                    );
                    m.v.extend_from_slice(&[p.x, p.y, p.z, n.x, n.y, n.z, v[6], v[7]]);
                }
                m.i.extend(self.cleat.i.iter().map(|i| i + base));
            }
        }
        m
    }
}
