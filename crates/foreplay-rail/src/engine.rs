// SPDX-License-Identifier: MPL-2.0
//! The express locomotive: a four-cylinder compound on ten wheels in the manner of northern
//! France about 1900, drawn from published leading dimensions and photographs. The name and the
//! details are our own.
//!
//! The origin is the top of the rail under the front buffer beam; `u` in the notes is the
//! distance behind it, so `z = -u`.

use crate::bogie::{BogieSpec, Centre, WheelSpec, brake_block, wheelset};
use crate::cab;
use crate::letters::{on_side, write};
use crate::look::{Finish, Kind, finish, of};
use crate::model::*;
use crate::motion::Gear;
use bevy_math::{Affine3A, Quat, Vec2, Vec3};
use foreplay_crumple::shape::{Mesh, ease, path};
use std::f32::consts::{FRAC_PI_2, PI, TAU};

/// Chocolate, the engine's colour.
pub const BROWN: Finish = finish(Kind::Enamel, 0.082, 0.0240, 0.0092);
/// Its lining.
pub const LINE: Finish = finish(Kind::Enamel, 0.74, 0.35, 0.045);
/// Buffer beams.
pub const RED: Finish = finish(Kind::Enamel, 0.42, 0.022, 0.010);

/// Axis of the boiler.
pub const BOILER_Y: f32 = 2.52;
/// Outside of its cladding.
pub const BOILER_R: f32 = 0.765;
/// Top of the running plate.
pub const PLATE: f32 = 1.50;
/// Front bogie's middle and trailing axle, behind the beam.
pub const BOGIE: f32 = 2.30;
pub const TRAILER: f32 = 9.75;
/// Middle of the outside cylinders, behind the beam and from the middle of the track.
pub const CYLINDER: f32 = 4.12;
pub const CYL_X: f32 = 1.10;
/// Middle of the chimney and of the safety valves.
pub const CHIMNEY: f32 = 1.46;
pub const VALVES: f32 = 8.12;
/// End of the frames.
pub const LENGTH: f32 = 11.15;

/// Point from height and distance behind the beam.
pub(crate) fn at(x: f32, y: f32, u: f32) -> Vec3 {
    v(x, y, -u)
}

pub(crate) fn o(u: f32, y: f32) -> Vec2 {
    Vec2::new(-u, y)
}

/// Box from distances behind the beam.
pub(crate) fn block(x: [f32; 2], y: [f32; 2], u: [f32; 2], r: f32) -> Mesh {
    boxed(v(x[0], y[0], -u[1]), v(x[1], y[1], -u[0]), r)
}

/// A flat stripe on the outline of a side panel, facing `+x`.
pub(crate) fn stripe(line: &[Vec2], x: f32, wide: f32, ring: bool) -> Mesh {
    let p: Vec<Vec3> = line.iter().map(|q| v(x, q.y, q.x)).collect();
    let (a, b) = (wide * 0.5, 0.0007);
    Mesh::sweep(&p, &[Vec2::new(-a, -b), Vec2::new(a, -b), Vec2::new(a, b), Vec2::new(-a, b)], true, ring, |_| Vec3::X, |_| 1.0)
}

/// Section of the boiler's outside at `u`: right half circle in front, square shoulders over the
/// firebox. `t` runs from the top round to the bottom of one side.
fn section(u: f32, t: f32) -> Vec2 {
    let a = t * PI;
    let round = Vec2::new(a.sin(), a.cos()) * BOILER_R;
    let k = ease(6.32, 6.52, u);
    if k <= 0.0 {
        return round;
    }
    // square top with round corners, sides drawn in to pass between the frames
    let (c, s) = (a.cos(), a.sin());
    let n = 3.4;
    let sq = (s.abs().powf(n) + c.abs().powf(n)).powf(-1.0 / n);
    let mut q = Vec2::new(s, c) * sq * Vec2::new(0.80, 0.80);
    if q.y < 0.0 {
        q.y *= 1.35;
        q.x = q.x.min(0.80 - 0.20 * ease(0.0, -0.95, q.y));
    }
    round.lerp(q, k)
}

/// Skin of the boiler from `a` to `b`, `out` beyond the cladding.
fn skin(a: f32, b: f32, out: f32) -> Mesh {
    let nu = (((b - a) / 0.10).ceil() as usize).max(1);
    Mesh::grid(nu, 96, |s, w| {
        let u = a + (b - a) * s;
        let (t, side) = if w <= 0.5 { (w * 2.0, 1.0) } else { (2.0 - w * 2.0, -1.0) };
        let q = section(u, t);
        let q = q + q.normalize_or_zero() * out;
        at(q.x * side, BOILER_Y + q.y, u)
    })
}

/// Rivets round the boiler at `u`.
fn round_rivets(u: f32, r: f32, y: f32, n: u32, from: f32, to: f32) -> impl Iterator<Item = Affine3A> {
    (0..n).map(move |k| {
        let t = from + (to - from) * k as f32 / (n - 1).max(1) as f32;
        let d = v(t.sin(), t.cos(), 0.0);
        onto(at(0.0, y, u) + d * r, d)
    })
}

/// The locomotive.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EngineSpec {
    pub gear: Gear,
    pub name: &'static str,
    pub number: &'static str,
}

impl EngineSpec {
    #[must_use]
    pub const fn moire() -> Self {
        Self { gear: Gear::express(), name: "MOIRÉ", number: "1227" }
    }

    fn driver(&self) -> WheelSpec {
        WheelSpec { radius: self.gear.driver_radius, width: 0.140, flange: 0.028, tyre: 0.075, hub: 0.185, centre: Centre::Spokes { count: 20, wide: 0.068 }, axle: 0.095, journal: 0.0, paint: BROWN }
    }

    const fn trailer() -> WheelSpec {
        WheelSpec { radius: 0.71, width: 0.135, flange: 0.028, tyre: 0.065, hub: 0.145, centre: Centre::Spokes { count: 14, wide: 0.060 }, axle: 0.080, journal: 0.0, paint: BROWN }
    }

    const fn bogie() -> BogieSpec {
        let wheel = WheelSpec { radius: 0.48, width: 0.135, flange: 0.028, tyre: 0.060, hub: 0.120, centre: Centre::Spokes { count: 10, wide: 0.058 }, axle: 0.070, journal: 0.255, paint: BROWN };
        BogieSpec { wheelbase: 2.10, wheel, frame_x: 0.895, frame_top: 0.80, seat: 0.90, overhang: 0.36, paint: of::FRAME, brakes: false }
    }

    /// The whole engine at rest; bones in the order of [`Self::pose`].
    #[must_use]
    pub fn build(&self) -> Model {
        let mut m = Model::default();
        frames(&mut m);
        boiler(&mut m);
        mountings(&mut m);
        plating(&mut m, self);
        front(&mut m);
        cylinders(&mut m);
        plumbing(&mut m);
        cab::house(&mut m);
        cab::backhead(&mut m);
        // the bones
        m.new_bone("bogie");
        m.append(&Self::bogie().build(), "bogie ", Affine3A::IDENTITY);
        for (k, _) in self.gear.drivers.iter().enumerate() {
            m.new_bone(&format!("driver {k}"));
            self.driving_wheels(&mut m, k);
        }
        m.new_bone("trailer");
        wheelset(&mut m, &Self::trailer());
        for left in [true, false] {
            self.rods(&mut m, left);
        }
        m.bone = 0;
        m
    }

    /// The engine with what only shows when it is opened: tubes, firebox, pistons and valves.
    /// Bones as in [`Self::build`].
    #[must_use]
    pub fn opened(&self) -> Model {
        let mut m = self.build();
        steam_raising(&mut m);
        // where the pistons stand on their rods: in the middle of the stroke halfway round
        let rest = [0.0, PI * self.gear.driver_radius].map(|r| self.pose(r, 0.0));
        let middle = |k: u16| (rest[0][k as usize].translation.z + rest[1][k as usize].translation.z) * 0.5;
        let ring = |r: f32, z: f32| turned(v(0.0, 0.0, z), Vec3::Z, &[[0.0, r - 0.014], [0.0, r + 0.003], [0.012, r + 0.003], [0.012, r - 0.014]], 56);
        for side in ["left", "right"] {
            let s = if side == "left" { 1.0 } else { -1.0 };
            for (bone, name, r, u, x) in [("crosshead", "piston", 0.194f32, CYLINDER, CYL_X), ("inner crosshead", "inner piston", 0.255, INNER, 0.0)] {
                let Some(b) = m.bone_of(&format!("{bone} {side}")) else { continue };
                m.bone = b;
                let from = rest[0][b as usize].translation;
                // the inside pair sit where their own rods are
                let x = if x > 0.0 { s * x - from.x } else { m.rod_of(b) };
                let z = -u - middle(b);
                let disc = turned(v(x, 0.0, z - 0.055), Vec3::Z, &[[0.0, 0.0], [0.0, r * 0.45], [0.022, r - 0.012], [0.022, r], [0.088, r], [0.088, r - 0.012], [0.110, r * 0.45], [0.110, 0.0]], 64);
                m.put(&format!("{name} {side}"), disc, of::STEEL);
                for k in 0..3 {
                    m.put(&format!("{name} ring {side}"), ring(r, z - 0.031 + 0.022 * k as f32).moved(v(x, 0.0, 0.0)), of::BRASS);
                }
            }
            if let Some(b) = m.bone_of(&format!("valve spindle {side}")) {
                m.bone = b;
                let (x, z, r) = (m.rod_of(b), -CYLINDER - middle(b), 0.092);
                m.put(&format!("piston valve {side}"), turned(v(x, 0.0, z - 0.25), Vec3::Z, &[
                    [0.0, 0.0], [0.0, r], [0.022, r], [0.022, r - 0.008], [0.030, r - 0.008], [0.030, r], [0.095, r], [0.105, 0.040], [0.250, 0.034], [0.395, 0.040], [0.405, r], [0.470, r], [0.470, r - 0.008], [0.478, r - 0.008], [0.478, r], [0.500, r], [0.500, 0.0],
                ], 48), of::STEEL);
            }
        }
        m.bone = 0;
        m
    }

    /// Bones for an engine that has rolled this far, its bogie turned by `swivel`.
    #[must_use]
    pub fn pose(&self, rolled: f32, swivel: f32) -> Vec<Affine3A> {
        let turn = rolled / self.gear.driver_radius;
        let bogie = stand(at(0.0, 0.0, BOGIE), swivel);
        let mut out = vec![Affine3A::IDENTITY, bogie];
        out.extend(Self::bogie().pose(rolled)[1..].iter().map(|b| bogie * *b));
        out.extend(self.gear.drivers.iter().map(|u| shift(0.0, self.gear.driver_radius, -u) * Affine3A::from_rotation_x(turn)));
        out.push(shift(0.0, 0.71, -TRAILER) * Affine3A::from_rotation_x(rolled / 0.71));
        out.extend(self.gear.bones(true, turn));
        out.extend(self.gear.bones(false, turn));
        out
    }

    /// Wheels with crank bosses, pins and balance weights; the left pin points ahead.
    fn driving_wheels(&self, m: &mut Model, k: usize) {
        let w = self.driver();
        wheelset(m, &w);
        let g = &self.gear;
        let x = w.mid();
        let face = x + 0.088;
        let mut boss = plate_x(&link(Vec2::ZERO, 0.175, Vec2::new(g.throw, 0.0), 0.110, 0.095), &[], x - 0.02, face, 0.006);
        // crescent opposite the crank, let in between the spokes
        let (ri, spread) = (w.radius - w.tyre - 0.022, 0.62f32);
        let mut c: Vec<Vec2> = (0..=22).map(|i| Vec2::from_angle(PI - spread + 2.0 * spread * i as f32 / 22.0) * ri).collect();
        let (a, b) = (c[22], c[0]);
        c.extend((1..12).map(|i| { let t = i as f32 / 12.0; a.lerp(b, t) + Vec2::new(-0.10 * (PI * t).sin(), 0.0) }));
        boss.add(&plate_x(&c, &[], x - 0.045, x + 0.045, 0.005));
        let long = if k == 1 { 1.165 } else { 0.945 };
        let mut pin = turned(v(face - 0.01, 0.0, g.throw), Vec3::X, &[[0.0, 0.0], [0.0, 0.070], [0.012, 0.074], [0.020, 0.058], [long - face, 0.058], [long - face + 0.006, 0.050], [long - face + 0.006, 0.0]], 28);
        pin.add(&hex(v(long, 0.0, g.throw), Vec3::X, 0.075, 0.024));
        // fine line round the tyre's inner edge
        let mut line = vec![];
        for i in 0..96 {
            line.push(Vec2::from_angle(i as f32 / 96.0 * TAU) * (w.radius - w.tyre - 0.012));
        }
        let ring = stripe(&line, x + w.width * 0.40 * 0.86 + 0.012, 0.007, true);
        let quarter = Quat::from_rotation_x(FRAC_PI_2);
        for (name, mesh, f) in [("crank boss", boss, BROWN), ("crank pin", pin, of::STEEL)] {
            m.put(&format!("{name} left"), mesh.clone(), f);
            m.put(&format!("{name} right"), mesh.mirrored().turned(quarter), f);
        }
        m.pair("wheel line", ring, LINE);
        if k == 1 {
            // return crank, its pin a quarter turn behind
            let e = Vec2::new(0.0, g.eccentric);
            let mut r = plate_x(&link(Vec2::new(g.throw, 0.0), 0.070, e, 0.042, 0.030), &[], 1.166, 1.196, 0.004);
            r.add(&turned(v(1.190, e.y, e.x), Vec3::X, &[[0.0, 0.0], [0.0, 0.026], [0.062, 0.026], [0.066, 0.034], [0.076, 0.030], [0.076, 0.0]], 20));
            m.put("return crank left", r.clone(), of::STEEL);
            m.put("return crank right", r.mirrored().turned(quarter), of::STEEL);
        } else {
            // cranks of the inside pair, half a turn from the outside pins
            for (s, turned_by) in [(1.0f32, PI), (-1.0, PI + FRAC_PI_2)] {
                for e in [-1.0f32, 1.0] {
                    let c = s * 0.30 + e * 0.115;
                    m.put("crank web", plate_x(&link(Vec2::ZERO, 0.17, Vec2::new(g.throw, 0.0), 0.13, 0.13), &[], c - 0.045, c + 0.045, 0.01).turned(Quat::from_rotation_x(turned_by)), of::IRON);
                }
                m.put("inner pin", turned(v(s * 0.30 - 0.08, 0.0, g.throw), Vec3::X, &[[0.0, 0.0], [0.0, 0.085], [0.16, 0.085], [0.16, 0.0]], 24).turned(Quat::from_rotation_x(turned_by)), of::STEEL);
            }
        }
    }

    /// The eleven moving pieces of one side.
    fn rods(&self, m: &mut Model, left: bool) {
        let g = &self.gear;
        let tag = if left { "left" } else { "right" };
        let mut one = |name: &str, parts: Vec<(&str, Mesh, Finish)>| {
            m.new_bone(&format!("{name} {tag}"));
            for (n, mesh, f) in parts {
                m.put(&format!("{n} {tag}"), if left { mesh } else { mesh.mirrored() }, f);
            }
        };
        let base = g.drivers[1] - g.drivers[0];
        let bush = |z: f32, y: f32, r: f32, x0: f32, x1: f32| turned(v(x0 - 0.003, y, z), Vec3::X, &[[0.0, r * 0.62], [0.0, r], [x1 - x0 + 0.006, r], [x1 - x0 + 0.006, r * 0.62], [0.0, r * 0.62]], 28);
        let cup = |z: f32, y: f32, x: f32| turned(v(x, y, z), Vec3::Y, &[[0.0, 0.0], [0.0, 0.020], [0.012, 0.024], [0.040, 0.024], [0.046, 0.018], [0.050, 0.020], [0.058, 0.012], [0.060, 0.0]], 18);
        let [c, main] = [fluted(base, 0.105, 0.105, 0.050, 0.872, 0.932), fluted(g.main_rod, 0.130, 0.085, 0.056, 1.066, 1.134)];
        one("coupling rod", vec![("coupling rod", c, of::STEEL), ("bush", bush(0.0, 0.0, 0.078, 0.872, 0.932).with(&bush(base, 0.0, 0.078, 0.872, 0.932)), of::BRASS), ("oil cup", cup(0.0, 0.082, 0.902).with(&cup(base, 0.082, 0.902)), of::BRASS)]);
        // big end with strap, cotter and brasses
        let mut big = boxed(v(1.056, -0.142, -0.115), v(1.144, 0.142, 0.150), 0.010).cut(|p| 0.076 - p.y.hypot(p.z)).1;
        big.add(&boxed(v(1.050, -0.040, 0.175), v(1.150, 0.040, 0.205), 0.004));
        for y in [-0.105f32, 0.105] {
            big.add(&hex(v(1.144, y, 0.118), Vec3::X, 0.036, 0.018));
            big.add(&hex(v(1.144, y, -0.080), Vec3::X, 0.036, 0.018));
        }
        one("main rod", vec![("main rod", main, of::STEEL), ("big end", big, of::STEEL), ("bush", bush(0.0, 0.0, 0.092, 1.060, 1.140).with(&bush(g.main_rod, 0.0, 0.060, 1.066, 1.134)), of::BRASS), ("oil cup", cup(g.main_rod, 0.080, 1.10), of::BRASS)]);
        // crosshead between two bars, with its piston rod
        let mut head = plate_x(&filleted(&[Vec2::new(-0.15, -0.150), Vec2::new(0.15, -0.150), Vec2::new(0.15, -0.085), Vec2::new(0.20, -0.055), Vec2::new(0.20, 0.055), Vec2::new(0.15, 0.085), Vec2::new(0.15, 0.150), Vec2::new(-0.15, 0.150)], 0.02), &[oval(Vec2::ZERO, 0.045, 0.045, 24)], 1.040, 1.062, 0.003);
        head.add(&head.clone().moved(v(0.098, 0.0, 0.0)));
        head.add(&boxed(v(1.040, 0.086, -0.150), v(1.160, 0.152, 0.150), 0.008));
        head.add(&boxed(v(1.040, -0.152, -0.150), v(1.160, -0.086, 0.150), 0.008));
        head.add(&boxed(v(1.040, -0.060, 0.115), v(1.160, 0.060, 0.215), 0.012));
        head.add(&turned(v(1.030, 0.0, 0.0), Vec3::X, &[[0.0, 0.0], [0.0, 0.055], [0.142, 0.055], [0.146, 0.048], [0.146, 0.0]], 24));
        // the arm that works the valves
        head.add(&plate_x(&link(Vec2::new(0.02, -0.02), 0.055, g.arm, 0.032, 0.024), &[], 1.166, 1.190, 0.003));
        let rod_ = turned(v(1.10, 0.0, 0.19), Vec3::Z, &[[0.0, 0.0], [0.0, 0.046], [0.03, 0.046], [0.035, 0.034], [1.02, 0.034], [1.02, 0.0]], 24);
        one("crosshead", vec![("crosshead", head, of::STEEL), ("piston rod", rod_, of::STEEL), ("slipper", boxed(v(1.036, 0.150, -0.145), v(1.164, 0.166, 0.145), 0.003).with(&boxed(v(1.036, -0.166, -0.145), v(1.164, -0.150, 0.145), 0.003)), of::BRASS)]);
        let l = g.eccentric_rod();
        one("eccentric rod", vec![("eccentric rod", fluted(l, 0.050, 0.040, 0.022, 1.206, 1.236), of::STEEL), ("bush", bush(0.0, 0.0, 0.036, 1.206, 1.236).with(&bush(l, 0.0, 0.028, 1.206, 1.236)), of::BRASS)]);
        // slotted link, curved to the radius rod; +z runs from the pivot down to its foot
        let bend = |s: f32, off: f32| Vec2::new(s, (s * s) / (2.0 * g.radius_rod) + off);
        let mut c: Vec<Vec2> = (0..=16).map(|i| bend(-0.165 + 0.33 * i as f32 / 16.0, -0.046)).collect();
        c.extend((0..=16).rev().map(|i| bend(-0.165 + 0.33 * i as f32 / 16.0, 0.046)));
        let mut slot: Vec<Vec2> = (0..=16).map(|i| bend(-0.135 + 0.27 * i as f32 / 16.0, -0.021)).collect();
        slot.extend((0..=16).rev().map(|i| bend(-0.135 + 0.27 * i as f32 / 16.0, 0.021)));
        let mut lk = plate_x(&filleted(&c, 0.02), &[slot], 1.204, 1.246, 0.003);
        lk.add(&plate_x(&link(Vec2::new(0.155, 0.0), 0.036, Vec2::new(g.link_foot, 0.0), 0.032, 0.022), &[], 1.200, 1.250, 0.003));
        for x in [1.192f32, 1.246] {
            lk.add(&plate_x(&rect(Vec2::new(-0.075, -0.052), Vec2::new(0.075, 0.052), 0.02), &[], x, x + 0.012, 0.002));
        }
        lk.add(&turned(v(1.165, 0.0, 0.0), Vec3::X, &[[0.0, 0.0], [0.0, 0.026], [0.120, 0.026], [0.120, 0.0]], 18));
        lk.add(&turned(v(1.190, 0.0, g.link_foot), Vec3::X, &[[0.0, 0.0], [0.0, 0.020], [0.070, 0.020], [0.070, 0.0]], 16));
        one("expansion link", vec![("expansion link", lk, of::STEEL)]);
        let mut rr = plate_x(&link(Vec2::ZERO, 0.030, Vec2::new(g.radius_rod, 0.0), 0.030, 0.017), &[], 1.214, 1.236, 0.003);
        rr.add(&boxed(v(1.206, -0.020, -0.034), v(1.244, 0.020, 0.034), 0.004));
        rr.add(&turned(v(1.196, 0.0, g.radius_rod), Vec3::X, &[[0.0, 0.0], [0.0, 0.017], [0.056, 0.017], [0.056, 0.0]], 16));
        one("radius rod", vec![("radius rod", rr, of::STEEL)]);
        let ll = g.lever[1];
        let mut cl = plate_x(&filleted(&[Vec2::new(-0.03, -0.022), Vec2::new(ll * 0.45, -0.028), Vec2::new(ll + 0.024, -0.017), Vec2::new(ll + 0.024, 0.017), Vec2::new(ll * 0.45, 0.028), Vec2::new(-0.03, 0.022)], 0.02), &[], 1.194, 1.210, 0.003);
        for z in [0.0, g.lever[0], ll] {
            cl.add(&turned(v(1.186, 0.0, z), Vec3::X, &[[0.0, 0.0], [0.0, 0.024], [0.036, 0.024], [0.036, 0.0]], 16));
        }
        one("combination lever", vec![("combination lever", cl, of::STEEL)]);
        let mut sp = turned(v(1.10, 0.0, 0.0), Vec3::Z, &[[-0.03, 0.0], [-0.03, 0.026], [0.03, 0.026], [0.035, 0.018], [0.62, 0.018], [0.62, 0.0]], 18);
        sp.add(&boxed(v(1.085, -0.022, -0.026), v(1.200, 0.022, 0.026), 0.005));
        one("valve spindle", vec![("valve spindle", sp, of::STEEL)]);
        one("union link", vec![("union link", plate_x(&link(Vec2::ZERO, 0.028, Vec2::new(g.union, 0.0), 0.028, 0.014), &[], 1.192, 1.210, 0.003).with(&turned(v(1.184, 0.0, 0.0), Vec3::X, &[[0.0, 0.0], [0.0, 0.016], [0.034, 0.016], [0.034, 0.0]], 14)), of::STEEL)]);
        one("inner rod", vec![("inner rod", plate_x(&link(Vec2::ZERO, 0.135, Vec2::new(g.inner_rod, 0.0), 0.080, 0.052), &[], 0.262, 0.338, 0.006), of::STEEL)]);
        let mut ic = boxed(v(0.23, -0.12, -0.13), v(0.37, 0.12, 0.13), 0.01);
        ic.add(&rod(v(0.30, 0.0, 0.10), v(0.30, 0.0, 0.92), 0.036));
        one("inner crosshead", vec![("inner crosshead", ic, of::STEEL)]);
    }
}

/// A rod with eyes at 0 and `l`, its sides milled out between them.
fn fluted(l: f32, ra: f32, rb: f32, neck: f32, x0: f32, x1: f32) -> Mesh {
    let (a, b) = (Vec2::ZERO, Vec2::new(l, 0.0));
    let n = neck - 0.016;
    let hole = filleted(&[Vec2::new(ra * 1.5, -n), Vec2::new(l - rb * 1.7, -n), Vec2::new(l - rb * 1.7, n), Vec2::new(ra * 1.5, n)], n * 0.98);
    let mid = (x0 + x1) * 0.5;
    let mut m = plate_x(&link(a, ra, b, rb, neck), &[hole], x0, x1, 0.004);
    m.add(&boxed(v(mid - 0.007, -n - 0.004, ra * 1.4), v(mid + 0.007, n + 0.004, l - rb * 1.6), 0.001));
    m
}

/// Plate frames inside the wheels, stretchers, hanging gear.
fn frames(m: &mut Model) {
    let line = filleted(&[
        o(0.03, 0.78), o(0.45, 0.78), o(0.80, 1.06), o(3.55, 1.06), o(3.85, 0.62), o(4.45, 0.62), o(4.9, 0.78), o(5.0, 0.60), o(5.4, 0.60), o(5.5, 0.78), o(7.05, 0.78), o(7.15, 0.60), o(7.55, 0.60), o(7.65, 0.78), o(9.3, 0.70), o(9.55, 0.42),
        o(9.95, 0.42), o(10.15, 0.70), o(LENGTH, 0.80), o(LENGTH, 1.34), o(0.03, 1.40),
    ], 0.05);
    let holes = [
        filleted(&[o(3.45, 1.14), o(2.6, 1.14), o(2.6, 1.32), o(3.45, 1.32)].iter().rev().copied().collect::<Vec<_>>(), 0.05),
        filleted(&[o(6.9, 0.90), o(5.75, 0.90), o(5.75, 1.22), o(6.9, 1.22)].iter().rev().copied().collect::<Vec<_>>(), 0.07),
        filleted(&[o(9.0, 0.90), o(7.95, 0.90), o(7.95, 1.18), o(9.0, 1.18)].iter().rev().copied().collect::<Vec<_>>(), 0.07),
    ];
    m.pair("main frame", plate_x(&line, &holes, 0.600, 0.628, 0.002), of::FRAME);
    for u in [0.6f32, 1.7, 3.0, 4.6, 6.27, 8.4, 9.2, 10.4] {
        m.put("stretcher", block([-0.60, 0.60], [0.95, 1.32], [u - 0.012, u + 0.012], 0.003).with(&block([-0.60, 0.60], [1.30, 1.325], [u - 0.06, u + 0.06], 0.003)), of::FRAME);
    }
    // the inside cylinders under the smokebox
    m.put("inner cylinders", block([-0.59, 0.59], [0.86, 1.72], [0.85, 2.15], 0.04), of::FRAME);
    for s in [-1.0f32, 1.0] {
        m.put("inner cover", turned(at(s * 0.30, 1.12, 0.86), Vec3::Z, &[[0.0, 0.0], [0.0, 0.275], [0.03, 0.275], [0.04, 0.20], [0.075, 0.17], [0.085, 0.0]], 40), of::FRAME);
        m.many("cover nut", hex(Vec3::ZERO, Vec3::X, 0.036, 0.024), of::IRON, (0..12).map(|k| { let t = k as f32 / 12.0 * TAU; onto(at(s * 0.30 + 0.245 * t.sin(), 1.12 + 0.245 * t.cos(), 0.83), Vec3::Z) }));
    }
    // boxes and springs of the driving and trailing axles
    for (u, y) in [(5.20, 1.02), (7.35, 1.02), (TRAILER, 0.71)] {
        m.pair("inner box", block([0.50, 0.66], [y - 0.17, y + 0.17], [u - 0.16, u + 0.16], 0.015), of::FRAME);
        m.pair("frame horn", block([0.585, 0.645], [y - 0.24, y + 0.20], [u - 0.20, u - 0.165], 0.004).with(&block([0.585, 0.645], [y - 0.24, y + 0.20], [u + 0.165, u + 0.20], 0.004)), of::FRAME);
    }
    for (u, side) in [(5.20f32, 1.0f32), (7.35, -1.0)] {
        m.pair("engine brake", brake_block(1.02, 0.755, side, 0.42).moved(at(0.0, 1.02, u)), of::RUSTY);
        let z = u - side * (1.02 + 0.10);
        m.put("engine brake beam", block([-0.76, 0.76], [0.955, 1.0], [z - 0.014, z + 0.014], 0.004), of::FRAME);
    }
    // ashpan between the frames
    let pan = filleted(&[o(8.05, 0.62), o(8.9, 0.40), o(9.25, 0.40), o(9.25, 1.30), o(6.55, 1.30), o(6.55, 1.12), o(8.05, 1.12)], 0.02);
    m.put("ashpan", plate_x(&pan, &[], -0.55, 0.55, 0.004), finish(Kind::Rusty, 0.060, 0.034, 0.024));
}

/// Smokebox, barrel, firebox, their bands and lining.
fn boiler(m: &mut Model) {
    let y = BOILER_Y;
    // smokebox, a little fatter than the barrel, on a riveted saddle
    let r = 0.80;
    m.put("smokebox", turned(at(0.0, y, 2.36), Vec3::Z, &[[0.0, 0.70], [0.0, r], [1.80, r], [1.80, 0.70]], 120), BROWN);
    m.put("smokebox ring", turned(at(0.0, y, 0.60), Vec3::Z, &[[-0.03, r - 0.01], [-0.03, r + 0.016], [0.028, r + 0.016], [0.040, r + 0.004], [0.040, 0.72], [-0.03, 0.72]], 120), BROWN);
    for u in [0.70f32, 2.28] {
        m.many("rivet", rivet(0.0135), BROWN, round_rivets(u, r, y, 52, -2.35, 2.35));
    }
    m.many("rivet", rivet(0.0135), BROWN, [-1.0f32, 1.0].into_iter().flat_map(|s| along(at(0.0, 0.0, 0.80), at(0.0, 0.0, 2.20), 0.085).map(move |p| { let t = s * 2.05f32; let d = v(t.sin(), t.cos(), 0.0); onto(p + v(0.0, y, 0.0) + d * r, d) })));
    // door: dished plate, ring, hinge straps, wheel and handle
    let k = 26;
    let dish: Vec<[f32; 2]> = (0..=k).map(|i| { let q = i as f32 / k as f32; [0.030 + 0.150 * (1.0 - q * q).max(0.0).powf(0.72), 0.735 * q] }).rev().collect();
    let mut p = vec![[0.0, 0.0], [0.0, 0.735]];
    p.extend(dish);
    m.put("smokebox door", turned(at(0.0, y, 0.565), Vec3::Z, &p, 120), BROWN);
    m.many("door clamp", block([-0.015, 0.015], [0.690, 0.780], [-0.050, -0.032], 0.005).with(&hex(v(0.0, 0.742, 0.049), Vec3::Z, 0.026, 0.018)), BROWN, (0..14).map(|k| Affine3A::from_rotation_translation(Quat::from_rotation_z(k as f32 / 14.0 * TAU + 0.12), at(0.0, y, 0.565))));
    let bulge = |d: f32| 0.030 + 0.150 * (1.0 - (d / 0.735).powi(2)).max(0.0).powf(0.72);
    for h in [-0.30f32, 0.30] {
        let pts: Vec<Vec3> = (0..=16).map(|i| { let x = -0.76 + 0.68 * i as f32 / 16.0; at(x, y + h, 0.565 - bulge(x.hypot(h)) - 0.006) }).collect();
        m.put("door strap", Mesh::sweep(&pts, &[Vec2::new(-0.032, -0.007), Vec2::new(0.032, -0.007), Vec2::new(0.032, 0.007), Vec2::new(-0.032, 0.007)], true, false, |_| Vec3::Z, |t| 1.0 - 0.45 * t), BROWN);
        m.put("door hinge", rod(at(-0.785, y + h - 0.07, 0.535), at(-0.785, y + h + 0.07, 0.535), 0.022), of::STEEL);
        m.many("rivet", rivet(0.012), BROWN, pts.iter().skip(2).step_by(4).map(|p| onto(*p + v(0.0, 0.0, 0.007), Vec3::Z)));
    }
    let nose = at(0.0, y, 0.565 - 0.180);
    m.put("door dart", turned(nose, Vec3::Z, &[[-0.01, 0.0], [-0.01, 0.055], [0.016, 0.055], [0.020, 0.024], [0.100, 0.022], [0.104, 0.032], [0.125, 0.032], [0.130, 0.0]], 24), of::STEEL);
    let mut wheel = Mesh::sweep(&(0..40).map(|i| { let t = i as f32 / 40.0 * TAU; nose + v(0.145 * t.cos(), 0.145 * t.sin(), 0.062) }).collect::<Vec<_>>(), &oval(Vec2::ZERO, 0.013, 0.013, 10), true, true, |_| Vec3::Z, |_| 1.0);
    for i in 0..5 {
        let t = i as f32 / 5.0 * TAU + 0.3;
        wheel.add(&rod(nose + v(0.02 * t.cos(), 0.02 * t.sin(), 0.055), nose + v(0.142 * t.cos(), 0.142 * t.sin(), 0.062), 0.008));
    }
    wheel.add(&rod(nose + v(0.0, 0.0, 0.112), nose + v(0.085, -0.19, 0.118), 0.011));
    m.put("door wheel", wheel, of::STEEL);
    // saddle flaring down to the frames, riveted along its edges
    let flare = |h: f32| 0.62 + 0.30 * h.powi(2);
    for s in [-1.0f32, 1.0] {
        let g = Mesh::grid(12, 16, |a, b| { let h = a; at(s * flare(h), 1.505 + h * (y - 0.22 - 1.505), 0.66 + b * 1.60) });
        m.put("saddle", if s > 0.0 { g } else { g.flipped() }.thick(0.010), BROWN);
        for b in [0.70f32, 2.22] {
            m.many("rivet", rivet(0.0135), BROWN, (0..9).map(|k| { let h = 0.05 + k as f32 * 0.115; onto(at(s * flare(h), 1.505 + h * (y - 0.22 - 1.505), b), v(s, -0.5 * h, 0.0)) }));
        }
    }
    let mut front: Vec<Vec2> = (0..=12).map(|i| { let h = i as f32 / 12.0; Vec2::new(flare(h), 1.505 + h * 0.795) }).collect();
    front.extend((1..12).map(|i| { let t = 1.86 + (2.0 * PI - 3.72) * i as f32 / 12.0; Vec2::new(t.sin(), t.cos()) * 0.80 + Vec2::new(0.0, y) }));
    front.extend((0..=12).rev().map(|i| { let h = i as f32 / 12.0; Vec2::new(-flare(h), 1.505 + h * 0.795) }));
    m.many("saddle front", plate(&front, &[], 0.012, 0.0), BROWN, [at(0.0, 0.0, 0.672), at(0.0, 0.0, 2.262)].map(Affine3A::from_translation));
    m.many("rivet", rivet(0.0135), BROWN, [-1.0f32, 1.0].into_iter().flat_map(|s| (0..9).map(move |k| { let h = 0.05 + k as f32 * 0.115; onto(at(s * (flare(h) - 0.045), 1.505 + h * 0.795, 0.660), Vec3::Z) })));
    // barrel and firebox under their cladding, then the bands
    m.put("boiler", skin(2.34, 8.98, 0.0), BROWN);
    for u in [2.42f32, 3.36, 4.72, 5.60, 6.26, 6.62, 7.55, 8.50, 8.92] {
        m.put("boiler band", skin(u - 0.026, u + 0.026, 0.0035).thick(0.0033), BROWN);
        for e in [-0.034f32, 0.034] {
            m.put("band line", skin(u + e - 0.0045, u + e + 0.0045, 0.0012).thick(0.0010), LINE);
        }
    }
    // washout plugs along the firebox shoulders
    for s in [-1.0f32, 1.0] {
        m.many("washout plug", turned(Vec3::ZERO, Vec3::X, &[[0.0, 0.0], [0.0, 0.052], [0.008, 0.052], [0.012, 0.034], [0.030, 0.030], [0.030, 0.0]], 20), of::BRASS, (0..4).map(|k| onto(at(s * 0.795, y + 0.34, 6.9 + k as f32 * 0.55), v(s, 0.12, 0.0))));
    }
}

/// Chimney, dome, valves, whistle, lamp, rails for the hands.
fn mountings(m: &mut Model) {
    let y = BOILER_Y;
    let u = CHIMNEY;
    // the foot is cut to the smokebox's round
    let foot = Mesh::grid(14, 72, |a, b| {
        let t = b * TAU;
        let r = 0.255 + 0.155 * (1.0 - a).powf(2.4);
        let (x, z) = (r * t.sin(), r * t.cos());
        let low = (0.803f32.powi(2) - x * x).sqrt();
        v(x, y + low + (3.60 - y - low) * a.powf(1.25), -u + z)
    });
    m.put("chimney foot", foot, BROWN);
    m.put("chimney", turned_smooth(at(0.0, 3.58, u), Vec3::Y, &[[0.0, 0.254], [0.10, 0.246], [0.40, 0.258], [0.58, 0.276]], 24, 72), BROWN);
    m.put("chimney cap", turned(at(0.0, 4.14, u), Vec3::Y, &[[0.0, 0.272], [0.004, 0.296], [0.018, 0.304], [0.032, 0.298], [0.046, 0.312], [0.075, 0.345], [0.090, 0.350], [0.098, 0.342], [0.098, 0.3175], [0.060, 0.262], [-0.35, 0.235], [-0.35, 0.225]], 72), of::COPPER);
    m.many("rivet", rivet(0.013), BROWN, (0..16).map(|k| { let t = k as f32 / 16.0 * TAU; let (x, z) = (0.385 * t.sin(), 0.385 * t.cos()); let h = (0.803f32.powi(2) - x * x).sqrt() + 0.012; onto(v(x, y + h, -u + z), v(x, h, 0.0)) }));
    // dome
    let u = 4.20;
    let foot = Mesh::grid(12, 72, |a, b| {
        let t = b * TAU;
        let r = 0.375 + 0.10 * (1.0 - a).powf(2.2);
        let (x, z) = (r * t.sin(), r * t.cos());
        let low = (0.768f32.powi(2) - x * x).sqrt();
        v(x, y + low + (3.42 - y - low) * a.powf(1.2), -u + z)
    });
    m.put("dome foot", foot, BROWN);
    let mut p = vec![[0.0, 0.375], [0.16, 0.375]];
    p.extend((1..=20).map(|i| { let t = i as f32 / 20.0 * FRAC_PI_2; [0.16 + 0.345 * t.sin(), 0.375 * t.cos()] }));
    m.put("dome", turned(at(0.0, 3.415, u), Vec3::Y, &p, 80), BROWN);
    m.put("dome band", turned(at(0.0, 3.50, u), Vec3::Y, &[[0.0, 0.375], [0.0, 0.380], [0.034, 0.380], [0.034, 0.375]], 80), of::BRASS);
    m.put("dome eye", turned(at(0.0, 3.915, u), Vec3::Y, &[[0.0, 0.0], [0.0, 0.034], [0.02, 0.030], [0.028, 0.013], [0.05, 0.012], [0.065, 0.022], [0.082, 0.022], [0.095, 0.0]], 20), of::BRASS);
    // twin safety valves with their long levers, whistle by the cab
    let top = y + section(8.1, 0.0).y;
    m.put("valve seat", turned(at(0.0, top - 0.01, 8.12), Vec3::Y, &[[0.0, 0.0], [0.0, 0.21], [0.03, 0.21], [0.045, 0.19], [0.10, 0.18], [0.11, 0.0]], 40), of::BRASS);
    for z in [-0.10f32, 0.10] {
        m.put("safety valve", turned(at(0.0, top + 0.09, VALVES + z), Vec3::Y, &[[0.0, 0.0], [0.0, 0.062], [0.02, 0.062], [0.03, 0.050], [0.17, 0.046], [0.19, 0.060], [0.215, 0.060], [0.225, 0.040], [0.225, 0.0]], 32), of::BRASS);
        m.put("valve spring", coil_like(at(0.0, top + 0.315, 8.12 + z), 0.12, 0.030, 0.006), of::STEEL);
        m.put("valve top", turned(at(0.0, top + 0.43, 8.12 + z), Vec3::Y, &[[0.0, 0.0], [0.0, 0.040], [0.014, 0.040], [0.018, 0.012], [0.05, 0.012], [0.05, 0.0]], 20), of::BRASS);
    }
    m.put("whistle", turned(at(0.42, top - 0.03, 8.62), Vec3::Y, &[[0.0, 0.0], [0.0, 0.030], [0.05, 0.030], [0.06, 0.016], [0.16, 0.016], [0.17, 0.045], [0.20, 0.050], [0.215, 0.048], [0.218, 0.030], [0.245, 0.030], [0.246, 0.050], [0.40, 0.050], [0.425, 0.036], [0.432, 0.010], [0.46, 0.012], [0.47, 0.0]], 28), of::BRASS);
    // great lamp over the door, two smaller ones on the beam
    lamp(m, at(0.0, 3.42, 0.50), 0.155);
    m.put("lamp shelf", block([-0.15, 0.15], [3.235, 3.250], [0.40, 0.66], 0.004), of::FRAME);
    for x in [-1.12f32, 1.12] {
        lamp(m, at(x, 1.70, 0.12), 0.105);
    }
    // handrail along both sides and round over the door
    let (hx, hy) = (0.745, y + 0.42);
    let mut line = vec![at(hx, hy, 8.80), at(hx, hy, 0.75)];
    line.extend((1..12).map(|i| { let t = 1.06 - 2.12 * i as f32 / 12.0; at(0.855 * t.sin(), y + 0.855 * t.cos(), 0.535) }));
    line.extend([at(-hx, hy, 0.75), at(-hx, hy, 8.80)]);
    m.put("handrail", pipe(&line, 0.10, 0.0165), of::STEEL);
    let post = turned(Vec3::ZERO, Vec3::X, &[[-0.125, 0.0], [-0.125, 0.030], [-0.112, 0.030], [-0.104, 0.013], [-0.028, 0.010], [-0.020, 0.024], [0.0, 0.030], [0.020, 0.024], [0.030, 0.0]], 20);
    let posts = [1.0f32, 2.3, 3.5, 4.75, 6.0, 7.2, 8.4].iter().flat_map(|u| [-1.0f32, 1.0].map(|s| onto(at(s * hx, hy, *u), v(s * 0.87, 0.49, 0.0))));
    m.many("handrail post", post, of::STEEL, posts);
    // ladder up to the dome
    let foot = |z: f32| (at(1.16, PLATE, 6.27 + z), at(0.80, hy + 0.05, 6.27 + z));
    let mut l = rod(foot(-0.17).0, foot(-0.17).1, 0.015);
    l.add(&rod(foot(0.17).0, foot(0.17).1, 0.015));
    for k in 1..6 {
        let t = k as f32 / 6.0;
        l.add(&rod(foot(-0.17).0.lerp(foot(-0.17).1, t), foot(0.17).0.lerp(foot(0.17).1, t), 0.012));
    }
    m.pair("ladder", l, of::STEEL);
}

fn coil_like(p: Vec3, high: f32, r: f32, wire: f32) -> Mesh {
    crate::bogie::coil_spring(high, r, wire, 6.0).moved(p)
}

/// Oil lamp with a lens facing ahead.
pub fn lamp(m: &mut Model, p: Vec3, r: f32) {
    m.put("lamp case", turned(p + v(0.0, 0.0, -r * 1.1), Vec3::Z, &[[0.0, 0.0], [0.0, r * 0.80], [r * 0.15, r * 0.95], [r * 1.35, r * 0.95], [r * 1.40, r * 1.12], [r * 1.62, r * 1.12], [r * 1.68, r * 1.02], [r * 1.68, r * 0.90], [r * 0.9, r * 0.80], [r * 0.5, 0.0]], 48), of::NICKEL);
    m.put("lamp mirror", turned_smooth(p + v(0.0, 0.0, -r * 0.55), Vec3::Z, &[[0.85 * r, 0.86 * r], [0.30 * r, 0.55 * r], [0.0, 0.0]], 12, 40), of::MIRROR);
    let g = 14;
    let lens: Vec<[f32; 2]> = (0..=g).map(|i| { let q = i as f32 / g as f32; [r * (0.40 + 0.22 * (1.0 - q * q)), r * 0.90 * q] }).rev().collect();
    let mut q = vec![[r * 0.36, 0.0], [r * 0.36, r * 0.90]];
    q.extend(lens);
    m.put("lamp glass", turned(p, Vec3::Z, &q, 48), of::GLASS);
    m.put("lamp flame", turned_smooth(p + v(0.0, -r * 0.30, -r * 0.05), Vec3::Y, &[[0.0, 0.0], [0.12 * r, 0.13 * r], [0.35 * r, 0.09 * r], [0.60 * r, 0.0]], 10, 14), finish(Kind::Glow, 16.0, 9.0, 3.6));
    m.put("lamp chimney", turned(p + v(0.0, r * 0.85, -r * 0.30), Vec3::Y, &[[0.0, r * 0.40], [r * 0.30, r * 0.40], [r * 0.34, r * 0.48], [r * 0.50, r * 0.44], [r * 0.72, r * 0.18], [r * 0.80, 0.0]], 28), of::NICKEL);
    m.put("lamp foot", turned(p + v(0.0, -r * 1.25, -r * 0.30), Vec3::Y, &[[0.0, 0.0], [0.0, r * 0.62], [r * 0.10, r * 0.62], [r * 0.18, r * 0.36], [r * 0.45, r * 0.36], [r * 0.45, 0.0]], 28), of::NICKEL);
}

/// Running plate, splashers, valances, steps, sand and oil boxes.
fn plating(m: &mut Model, spec: &EngineSpec) {
    let (hi, lo) = (PLATE, PLATE - 0.012);
    m.pair("running plate", block([0.872, 1.400], [lo, hi], [0.02, 8.96], 0.003), of::FRAME);
    for (a, b) in [(0.02f32, 4.13f32), (6.19, 6.36), (8.42, 8.96)] {
        m.pair("inner plate", block([0.56, 0.875], [lo, hi], [a, b], 0.002), of::FRAME);
    }
    m.put("front plate", block([-0.57, 0.57], [lo, hi], [0.02, 0.86], 0.003), of::FRAME);
    // deep valance with its rolled edge and one long line
    let low = 1.315;
    m.pair("valance", block([1.386, 1.398], [low, hi], [0.02, 8.96], 0.003), BROWN);
    m.pair("valance edge", block([1.380, 1.412], [hi - 0.004, hi + 0.010], [0.0, 8.98], 0.004), BROWN);
    m.pair("valance line", stripe(&rect(o(8.90, low + 0.028), o(0.08, hi - 0.030), 0.03), 1.3985, 0.012, true), LINE);
    m.pair("plate bracket", (0..9).fold(Mesh::default(), |b, k| { let u = 0.9 + k as f32; b.with(&block([0.63, 1.385], [lo - 0.05, lo], [u - 0.006, u + 0.006], 0.001)) }), of::FRAME);
    // splashers over the driving wheels
    let c = spec.gear.drivers;
    for (k, u) in c.iter().enumerate() {
        let r = 1.115;
        let h = PLATE - 1.02;
        let a = (h / r).acos();
        let arc = |r: f32, n: usize| -> Vec<Vec2> { (0..=n).map(|i| { let t = -a + 2.0 * a * i as f32 / n as f32; Vec2::new(-u + r * t.sin(), 1.02 + r * t.cos()) }).collect() };
        let mut face = arc(r, 40);
        face.reverse();
        m.pair("splasher", plate_x(&face, &[], 0.985, 0.995, 0.0), BROWN);
        let top = Mesh::grid(40, 1, |s, w| { let t = -a + 2.0 * a * s; v(0.64 + w * 0.362, 1.02 + r * t.cos(), -u + r * t.sin()) });
        m.pair("splasher top", top.flipped().thick(0.004), BROWN);
        let bead: Vec<Vec3> = arc(r + 0.004, 40).iter().map(|q| v(0.996, q.y, q.x)).collect();
        m.pair("splasher bead", Mesh::sweep(&bead, &oval(Vec2::ZERO, 0.012, 0.010, 10), true, false, |_| Vec3::X, |_| 1.0), of::BRASS);
        let mut ring: Vec<Vec2> = (0..=36).map(|i| { let t = (-a + 2.0 * a * i as f32 / 36.0) * 0.945; Vec2::new(-u + (r - 0.055) * t.sin(), 1.02 + (r - 0.055) * t.cos()) }).collect();
        ring.push(o(u - 0.83, PLATE + 0.045));
        ring.push(o(u + 0.83, PLATE + 0.045));
        m.pair("splasher line", stripe(&ring, 0.9956, 0.011, true), LINE);
        let text = if k == 0 { spec.name } else { spec.number };
        for left in [true, false] {
            write(m, text, 0.165, 0.030, 0.012, of::BRASS, on_side(left, 0.995, PLATE + 0.275, -u));
        }
    }
    // steps below the plate ahead of the cylinders and at the cab
    for (u, w) in [(3.30f32, 0.18f32), (10.62, 0.19)] {
        let up = if u > 9.0 { 1.34 } else { lo };
        let mut s = plate_x(&filleted(&[o(u + w, up), o(u + w * 0.8, 0.48), o(u - w * 0.8, 0.48), o(u - w, up)], 0.03), &[], 1.225, 1.235, 0.001);
        for y in [0.50f32, 0.86, 1.18] {
            s.add(&block([1.10, 1.42], [y, y + 0.012], [u - w * 0.85, u + w * 0.85], 0.003));
            s.add(&block([1.412, 1.422], [y - 0.02, y + 0.012], [u - w * 0.85, u + w * 0.85], 0.002));
        }
        m.pair("steps", s, of::FRAME);
    }
    // sandboxes, toolbox and drip lubricators
    m.pair("sandbox", block([0.90, 1.24], [hi, hi + 0.42], [3.06, 3.50], 0.02).with(&turned(at(1.07, hi + 0.42, 3.28), Vec3::Y, &[[0.0, 0.0], [0.0, 0.085], [0.020, 0.085], [0.030, 0.050], [0.055, 0.030], [0.060, 0.0]], 28)), BROWN);
    m.pair("sandbox line", stripe(&rect(o(3.46, hi + 0.04), o(3.10, hi + 0.38), 0.03), 1.2405, 0.009, true), LINE);
    m.pair("sand pipe", pipe(&[at(1.05, hi, 3.42), at(1.05, 1.36, 3.42), at(0.80, 1.20, 3.75), at(0.76, 0.35, 3.98), at(0.755, 0.10, 4.12)], 0.12, 0.020), of::COPPER);
    for u in [2.75f32, 6.27, 8.62] {
        m.pair("lubricator", block([1.12, 1.24], [hi, hi + 0.14], [u - 0.11, u + 0.11], 0.012).with(&block([1.11, 1.25], [hi + 0.14, hi + 0.152], [u - 0.12, u + 0.12], 0.004)), of::BRASS);
        for k in 0..4 {
            let z = u - 0.075 + 0.05 * k as f32;
            m.pair("oil cup", turned(at(1.18, hi + 0.150, z), Vec3::Y, &[[0.0, 0.0], [0.0, 0.010], [0.012, 0.016], [0.028, 0.016], [0.034, 0.0]], 14), of::BRASS);
            m.pair("oil pipe", pipe(&[at(1.12, hi + 0.05, z), at(1.04, hi + 0.05, z), at(1.02, hi + 0.012 * k as f32, z - 0.10), at(1.02, hi + 0.012 * k as f32 + 0.008, z - 0.42)], 0.03, 0.0045), of::COPPER);
        }
    }
}

/// Buffer beam with buffers, hook, screw coupling and hoses.
fn front(m: &mut Model) {
    beam(m, at(0.0, 0.0, 0.0), true, RED);
    // guard irons ahead of the wheels
    m.pair("guard iron", pipe(&[at(0.74, 0.86, 0.20), at(0.74, 0.55, 0.42), at(0.745, 0.10, 0.46)], 0.1, 0.020), of::FRAME);
}

/// A buffer beam standing at `p`; `ahead` tells which way it faces.
pub fn beam(m: &mut Model, p: Vec3, ahead: bool, paint: Finish) {
    let turn = if ahead { 0.0 } else { PI };
    m.within(stand(p, turn), |m| {
        m.put("buffer beam", plate(&rect(Vec2::new(-1.41, 0.80), Vec2::new(1.41, 1.50), 0.02), &[], 0.034, 0.004).moved(v(0.0, 0.0, -0.034)), paint);
        if paint == RED {
            // cream line and a row of bolts
            let ring: Vec<Vec3> = rect(Vec2::new(-1.375, 0.835), Vec2::new(1.375, 1.465), 0.05).iter().map(|q| v(q.x, q.y, 0.0005)).collect();
            m.put("beam line", Mesh::sweep(&ring, &[Vec2::new(-0.007, -0.0008), Vec2::new(0.007, -0.0008), Vec2::new(0.007, 0.0008), Vec2::new(-0.007, 0.0008)], true, true, |_| Vec3::Z, |_| 1.0), LINE);
        }
        m.many("beam bolt", rivet(0.016), paint, (0..10).flat_map(|k| [0.885f32, 1.415].map(|y| onto(v(-1.26 + k as f32 * 0.28, y, 0.0), Vec3::Z))));
        for x in [-0.875f32, 0.875] {
            m.put("buffer base", plate(&rect(Vec2::new(x - 0.20, 0.88), Vec2::new(x + 0.20, 1.22), 0.04), &[], 0.026, 0.004), of::FRAME);
            m.many("buffer nut", hex(Vec3::ZERO, Vec3::X, 0.046, 0.026), of::IRON, [(-0.155f32, -0.125f32), (0.155, -0.125), (-0.155, 0.125), (0.155, 0.125)].map(|(a, b)| onto(v(x + a, 1.05 + b, 0.024), Vec3::Z)));
            m.put("buffer case", turned_smooth(v(x, 1.05, 0.02), Vec3::Z, &[[0.0, 0.165], [0.05, 0.135], [0.20, 0.115], [0.335, 0.108]], 14, 48).with(&turned(v(x, 1.05, 0.30), Vec3::Z, &[[0.0, 0.10], [0.0, 0.122], [0.055, 0.122], [0.060, 0.115], [0.060, 0.05]], 48)), of::FRAME);
            let head: Vec<[f32; 2]> = std::iter::once([0.0, 0.0]).chain([[0.0, 0.068], [0.150, 0.068], [0.175, 0.10], [0.196, 0.205], [0.208, 0.215], [0.216, 0.213]]).chain((1..=12).map(|i| { let q = 1.0 - i as f32 / 12.0; [0.216 + 0.020 * (1.0 - q * q), 0.213 * q] })).collect();
            m.put("buffer head", turned(v(x, 1.05, 0.355), Vec3::Z, &head, 64), of::STEEL);
        }
        // draw hook and the screw coupling hanging from it
        m.put("hook plate", plate(&oval(Vec2::new(0.0, 1.05), 0.15, 0.12, 40), &[], 0.022, 0.004), of::FRAME);
        let hook = path(&[v(0.0, 1.05, 0.0), v(0.0, 1.05, 0.16), v(0.0, 1.03, 0.25), v(0.0, 1.06, 0.33), v(0.0, 1.13, 0.325), v(0.0, 1.17, 0.275)], 0.02);
        m.put("draw hook", Mesh::sweep(&hook, &oval(Vec2::ZERO, 0.026, 0.036, 16), true, false, |_| Vec3::X, |t| 1.15 - 0.65 * ease(0.55, 1.0, t)), of::IRON);
        let mut c = Mesh::default();
        let loop_ = |z0: f32, y0: f32, y1: f32, w: f32| pipe(&[v(-w * 0.5, y0, z0), v(-w, y0 - 0.05, z0), v(-w, y1, z0), v(-w * 0.5, y1 - 0.04, z0), v(w * 0.5, y1 - 0.04, z0), v(w, y1, z0), v(w, y0 - 0.05, z0), v(w * 0.5, y0, z0), v(-w * 0.4, y0, z0)], 0.05, 0.016);
        c.add(&loop_(0.235, 1.045, 0.80, 0.065));
        c.add(&loop_(0.235, 0.66, 0.42, 0.065));
        c.add(&rod(v(-0.085, 0.77, 0.235), v(0.085, 0.77, 0.235), 0.026));
        c.add(&rod(v(-0.085, 0.64, 0.235), v(0.085, 0.64, 0.235), 0.026));
        c.add(&rod(v(0.0, 0.84, 0.235), v(0.0, 0.57, 0.235), 0.022));
        c.add(&rod(v(0.0, 0.705, 0.235), v(0.16, 0.66, 0.26), 0.010));
        c.add(&turned(v(0.155, 0.665, 0.26), v(1.0, -0.2, 0.0), &[[0.0, 0.0], [0.0, 0.03], [0.05, 0.03], [0.05, 0.0]], 16));
        m.put("screw coupling", c, of::IRON);
        // brake and heating hoses
        for (x, r, f) in [(-0.36f32, 0.024f32, finish(Kind::Leather, 0.016, 0.014, 0.013)), (0.36, 0.024, finish(Kind::Leather, 0.016, 0.014, 0.013)), (0.52, 0.034, finish(Kind::Canvas, 0.09, 0.075, 0.055))] {
            m.put("hose cock", rod(v(x, 0.98, -0.01), v(x, 0.98, 0.09), r * 1.1).with(&hex(v(x, 0.98, 0.05), Vec3::Z, r * 3.0, 0.03)).with(&rod(v(x - 0.06, 1.02, 0.075), v(x + 0.01, 0.99, 0.075), 0.007)), of::BRASS);
            m.put("hose", pipe(&[v(x, 0.98, 0.07), v(x, 0.96, 0.17), v(x * 0.97, 0.62, 0.20), v(x * 0.93, 0.50, 0.12), v(x * 0.90, 0.60, 0.05)], 0.09, r), f);
        }
    });
}

/// Outside high-pressure cylinders with chests, bars and the plate that carries them.
fn cylinders(m: &mut Model) {
    let (u, x, y) = (CYLINDER, CYL_X, 1.02);
    // blued steel cladding between brass-edged flanges
    m.pair("cylinder", turned(at(x, y, u + 0.33), Vec3::Z, &[[0.0, 0.20], [0.0, 0.248], [0.66, 0.248], [0.66, 0.20]], 64), BROWN);
    for z in [-0.30f32, 0.0, 0.30] {
        m.pair("cylinder band", turned(at(x, y, u - z + 0.012), Vec3::Z, &[[0.0, 0.246], [0.0, 0.2515], [0.024, 0.2515], [0.024, 0.246]], 64), of::BRASS);
    }
    for (z, s) in [(0.33f32, 1.0f32), (-0.33, -1.0)] {
        m.pair("cylinder flange", turned(at(x, y, u - z), Vec3::Z * s, &[[0.0, 0.0], [0.0, 0.262], [0.030, 0.262], [0.034, 0.256], [0.034, 0.0]], 64), BROWN);
        m.pair("cylinder cover", turned(at(x, y, u - z - s * 0.034), Vec3::Z * s, &[[0.0, 0.0], [0.0, 0.232], [0.022, 0.230], [0.034, 0.175], [0.062, 0.155], [0.080, 0.100], [0.084, 0.0]], 56), of::STEEL);
        let nuts: Vec<Affine3A> = [-1.0f32, 1.0].into_iter().flat_map(|k| (0..14).map(move |i| { let t = i as f32 / 14.0 * TAU; onto(at(k * x + 0.205 * t.sin(), y + 0.205 * t.cos(), u - z - s * 0.055), Vec3::Z * s) })).collect();
        m.many("cylinder nut", hex(Vec3::ZERO, Vec3::X, 0.036, 0.022), of::STEEL, nuts);
    }
    m.pair("rod gland", turned(at(x, y, u + 0.42), -Vec3::Z, &[[0.0, 0.0], [0.0, 0.080], [0.03, 0.080], [0.035, 0.058], [0.10, 0.056], [0.10, 0.036]], 28), of::BRASS);
    m.pair("tail rod", turned(at(x, y, u - 0.42), Vec3::Z, &[[0.0, 0.0], [0.0, 0.070], [0.02, 0.070], [0.026, 0.044], [0.40, 0.044], [0.42, 0.030], [0.42, 0.0]], 28), of::STEEL);
    // steam chest above, and the neck to the frames
    m.pair("steam chest", block([0.90, 1.30], [1.24, PLATE - 0.012], [u - 0.36, u + 0.36], 0.02), BROWN);
    m.pair("cylinder neck", block([0.62, 0.95], [0.84, PLATE - 0.013], [u - 0.26, u + 0.26], 0.02), of::FRAME);
    m.pair("chest cover", block([0.92, 1.30], [PLATE, PLATE + 0.20], [u - 0.34, u + 0.34], 0.03), BROWN);
    m.pair("chest line", stripe(&rect(o(u + 0.31, PLATE + 0.03), o(u - 0.31, PLATE + 0.17), 0.03), 1.3006, 0.009, true), LINE);
    m.pair("spindle gland", turned(at(x, 1.40, u + 0.36), -Vec3::Z, &[[0.0, 0.0], [0.0, 0.052], [0.02, 0.052], [0.024, 0.034], [0.07, 0.032], [0.07, 0.019]], 22), of::BRASS);
    // drain cocks and their pipes
    for z in [-0.26f32, 0.0, 0.26] {
        m.pair("drain cock", turned(at(x, y - 0.24, u - z), -Vec3::Y, &[[0.0, 0.0], [0.0, 0.026], [0.03, 0.026], [0.036, 0.015], [0.09, 0.015], [0.09, 0.0]], 16).with(&rod(at(x - 0.02, y - 0.30, u - z), at(x + 0.05, y - 0.30, u - z), 0.010)), of::BRASS);
        m.pair("drain pipe", pipe(&[at(x, y - 0.31, u - z), at(x, y - 0.40, u - z), at(x + 0.04 * z, y - 0.42, u - 0.62), at(x + 0.04 * z, y - 0.47, u - 0.74)], 0.05, 0.011), of::COPPER);
    }
    // slide bars and what holds them behind
    for (a, b) in [(1.187f32, 1.232f32), (0.808, 0.853)] {
        m.pair("slide bar", block([1.045, 1.155], [a, b], [4.52, 5.86], 0.004), of::STEEL);
    }
    let hang = filleted(&[Vec2::new(0.62, PLATE - 0.012), Vec2::new(0.62, 1.30), Vec2::new(1.02, 1.30), Vec2::new(1.02, 0.76), Vec2::new(1.18, 0.76), Vec2::new(1.18, 0.85), Vec2::new(1.17, 0.86), Vec2::new(1.17, 1.18), Vec2::new(1.18, 1.19), Vec2::new(1.18, 1.36), Vec2::new(1.38, 1.40), Vec2::new(1.38, PLATE - 0.012)], 0.02);
    let hole = rect(Vec2::new(1.035, 0.862), Vec2::new(1.160, 1.178), 0.01);
    m.pair("motion plate", plate(&hang, &[hole], 0.024, 0.003).moved(at(0.0, 0.0, 5.875)), of::FRAME);
    let mut trunnion = block([1.140, 1.164], [1.25, PLATE - 0.012], [5.58, 5.74], 0.004);
    trunnion.add(&block([1.290, 1.312], [1.25, PLATE - 0.012], [5.58, 5.74], 0.004));
    m.pair("link bearing", trunnion, of::IRON);
    // reversing shaft across the engine and the long rod from the cab
    m.put("reversing shaft", rod(at(-1.27, PLATE + 0.10, 5.98), at(1.27, PLATE + 0.10, 5.98), 0.030), of::STEEL);
    m.pair("reversing bearing", block([1.00, 1.06], [PLATE, PLATE + 0.16], [5.92, 6.04], 0.01), of::IRON);
}

/// Middle of the inside cylinders.
const INNER: f32 = 1.46;

/// Firebox, tubes and what is in the smokebox: only seen when the boiler is off.
fn steam_raising(m: &mut Model) {
    let y = BOILER_Y;
    let (front, back) = (2.36, 6.72);
    // tubes on a slanting lattice, steam room left free above them
    let pitch = 0.074f32;
    let spots: Vec<Vec2> = (-9i32..=9)
        .flat_map(|j| (-9i32..=9).map(move |i| Vec2::new((i as f32 + 0.5 * (j.rem_euclid(2)) as f32) * pitch, j as f32 * pitch * 0.866 - 0.05)))
        .filter(|p| p.length() < 0.63 && p.y < 0.26)
        .collect();
    let mut tubes = Mesh::default();
    let mut ends = turned(at(0.0, y, front + 0.012), Vec3::Z, &[[0.0, 0.0], [0.0, 0.725], [0.020, 0.725], [0.024, 0.715], [0.024, 0.0]], 96);
    for p in &spots {
        tubes.add(&Mesh::tube(&[at(p.x, y + p.y, back), at(p.x, y + p.y, front + 0.012)], 0.0255, 12));
        ends.add(&turned(at(p.x, y + p.y, front - 0.012), Vec3::Z, &[[0.0, 0.030], [0.012, 0.028], [0.012, 0.020], [0.0, 0.019], [0.0, 0.030]], 14));
    }
    m.put("boiler tubes", tubes, of::COPPER);
    m.put("tube plate", ends, of::STEEL);
    // copper box, stayed all over, with its grate and the arch of fire brick
    m.put("firebox", block([-0.56, 0.56], [1.66, 2.90], [back, 8.90], 0.11), of::COPPER);
    let mut stays: Vec<Affine3A> = vec![];
    for i in 0..19 {
        let u = back + 0.17 + i as f32 * 0.102;
        for j in 0..11 {
            let h = 1.76 + j as f32 * 0.102;
            stays.extend([-1.0f32, 1.0].map(|s| onto(at(s * 0.56, h, u), Vec3::X * s)));
        }
        stays.extend((-4..=4).map(|k| onto(at(k as f32 * 0.102, 2.90, u), Vec3::Y)));
    }
    m.many("rivet", rivet(0.012), of::COPPER, stays);
    let mut grate = Mesh::default();
    for k in 0..22 {
        let x = -0.525 + k as f32 * 0.050;
        grate.add(&block([x - 0.008, x + 0.008], [1.560, 1.635], [back + 0.06, 8.84], 0.0));
    }
    m.put("fire grate", grate, of::IRON);
    // steam from the dome, dry, down to the front
    m.put("main steam pipe", pipe(&[at(0.0, y + 0.62, 4.55), at(0.0, y + 0.46, 4.55), at(0.0, y + 0.46, 2.42)], 0.10, 0.072), of::COPPER);
    m.put("regulator valve", turned(at(0.0, y + 0.60, 4.55), Vec3::Y, &[[0.0, 0.0], [0.0, 0.105], [0.03, 0.105], [0.04, 0.080], [0.20, 0.072], [0.21, 0.100], [0.24, 0.100], [0.26, 0.050], [0.26, 0.0]], 32), of::BRASS);
    // used steam blows up the chimney and draws the fire
    m.put("blast pipe", turned(at(0.0, 1.80, CHIMNEY), Vec3::Y, &[[0.0, 0.0], [0.0, 0.19], [0.03, 0.19], [0.04, 0.125], [0.55, 0.095], [0.80, 0.075], [0.80, 0.060], [0.74, 0.062], [0.74, 0.0]], 40), of::IRON);
}

/// Steam pipes, air pump, reservoirs, injector feed, all that runs along the outside.
fn plumbing(m: &mut Model) {
    let y = BOILER_Y;
    // live steam down to the outside chests, the used steam forward to the inside pair
    let down = path(&[at(0.60, y + 0.10, 4.60), at(0.93, y - 0.12, 4.60), at(1.09, y - 0.30, 4.52), at(1.11, y - 0.52, 4.30), at(1.11, PLATE + 0.17, 4.22)], 0.03);
    m.pair("steam pipe", Mesh::tube(&down, 0.088, 28), BROWN);
    let used = path(&[at(1.09, PLATE + 0.10, 3.92), at(1.08, PLATE + 0.36, 3.84), at(1.02, PLATE + 0.50, 3.62), at(0.98, PLATE + 0.54, 3.0), at(0.93, PLATE + 0.54, 2.40), at(0.72, PLATE + 0.50, 2.02)], 0.03);
    m.pair("receiver pipe", Mesh::tube(&used, 0.098, 28), BROWN);
    for (p, d, r) in [(at(1.11, PLATE + 0.20, 4.22), Vec3::Y, 0.125f32), (at(1.09, PLATE + 0.20, 3.905), Vec3::Y, 0.135), (at(0.995, PLATE + 0.54, 3.30), Vec3::Z, 0.135)] {
        m.pair("pipe flange", turned(p, d, &[[0.0, 0.0], [0.0, r], [0.018, r], [0.022, r * 0.9], [0.040, r * 0.9], [0.044, r], [0.060, r], [0.060, 0.0]], 36), of::BRASS);
    }
    // air pump on the left, steam cylinder above, air below, with its governor and pipes
    let (px, pu) = (1.16, 2.18);
    m.put("air pump", turned(at(px, PLATE, pu), Vec3::Y, &[
        [0.0, 0.0], [0.0, 0.12], [0.03, 0.12], [0.03, 0.155], [0.055, 0.155], [0.055, 0.135], [0.36, 0.135], [0.36, 0.155], [0.385, 0.155], [0.39, 0.06], [0.47, 0.055], [0.475, 0.140], [0.50, 0.140], [0.50, 0.118], [0.78, 0.118], [0.78, 0.140], [0.805, 0.140], [0.815, 0.09], [0.87, 0.07], [0.90, 0.02], [0.92, 0.0],
    ], 48), of::FRAME);
    m.put("pump band", turned(at(px, PLATE + 0.53, pu), Vec3::Y, &[[0.0, 0.117], [0.0, 0.1225], [0.22, 0.1225], [0.22, 0.117]], 48), of::BRASS);
    m.many("pump fin", turned(Vec3::ZERO, Vec3::Y, &[[0.0, 0.134], [0.0, 0.156], [0.008, 0.156], [0.008, 0.134]], 48), of::FRAME, (0..11).map(|k| Affine3A::from_translation(at(px, PLATE + 0.075 + k as f32 * 0.025, pu))));
    m.put("pump steam pipe", pipe(&[at(px, PLATE + 0.66, pu + 0.12), at(px, PLATE + 0.66, pu + 0.24), at(0.90, PLATE + 0.95, pu + 0.30), at(0.86, y + 0.27, pu + 0.55), at(0.84, y + 0.27, 8.7)], 0.10, 0.017), of::COPPER);
    m.put("pump exhaust", pipe(&[at(px - 0.12, PLATE + 0.72, pu), at(px - 0.26, PLATE + 0.80, pu), at(px - 0.42, PLATE + 1.02, pu)], 0.06, 0.022), of::COPPER);
    m.put("pump air pipe", pipe(&[at(px, PLATE + 0.10, pu + 0.13), at(px, PLATE + 0.04, pu + 0.28), at(1.33, PLATE + 0.03, pu + 0.40), at(1.33, PLATE + 0.03, 8.9)], 0.05, 0.015), of::COPPER);
    // air tank across the frames behind the bogie would foul the cranks, so it lies on the right plate
    m.put("air tank", turned_smooth(at(-1.12, PLATE + 0.20, 2.66), Vec3::Z, &[[0.0, 0.0], [0.03, 0.12], [0.09, 0.165], [0.16, 0.17]], 12, 40).with(&turned(at(-1.12, PLATE + 0.20, 2.51), Vec3::Z, &[[0.0, 0.17], [1.28, 0.17]], 40)).with(&turned_smooth(at(-1.12, PLATE + 0.20, 1.24), Vec3::Z, &[[0.0, 0.17], [0.07, 0.165], [0.13, 0.12], [0.16, 0.0]], 12, 40)), BROWN);
    for u in [1.45f32, 2.30] {
        m.put("tank strap", turned(at(-1.12, PLATE + 0.20, u), Vec3::Z, &[[0.0, 0.168], [0.0, 0.176], [0.045, 0.176], [0.045, 0.168]], 40).with(&block([-1.27, -0.97], [PLATE, PLATE + 0.05], [u - 0.045, u], 0.004)), of::FRAME);
    }
    // feed pipes from the injectors, clack valves on the barrel
    m.pair("clack valve", turned(at(0.73, y - 0.18, 3.02), v(1.0, -0.15, 0.0), &[[0.0, 0.0], [0.0, 0.080], [0.03, 0.080], [0.035, 0.050], [0.11, 0.050], [0.115, 0.066], [0.15, 0.066], [0.17, 0.040], [0.17, 0.0]], 28), of::BRASS);
    m.pair("feed pipe", pipe(&[at(0.86, y - 0.22, 3.02), at(0.90, y - 0.42, 3.10), at(0.90, y - 0.56, 3.60), at(0.90, y - 0.62, 5.6), at(0.92, y - 0.38, 6.3), at(0.92, y - 0.38, 8.55), at(1.18, 1.34, 8.9), at(1.18, 1.00, 9.10)], 0.14, 0.024), of::COPPER);
    let inj = turned(at(1.20, 0.92, 8.86), -Vec3::Z, &[[0.0, 0.0], [0.0, 0.034], [0.03, 0.034], [0.035, 0.052], [0.07, 0.052], [0.075, 0.040], [0.17, 0.046], [0.18, 0.064], [0.22, 0.064], [0.23, 0.042], [0.36, 0.034], [0.37, 0.050], [0.41, 0.050], [0.41, 0.0]], 28);
    m.pair("injector", inj.with(&turned(at(1.20, 0.92, 9.06), Vec3::Y, &[[0.0, 0.0], [0.0, 0.036], [0.08, 0.036], [0.085, 0.050], [0.11, 0.050], [0.11, 0.0]], 24)), of::BRASS);
    m.pair("injector pipe", pipe(&[at(1.20, 0.92, 9.25), at(1.20, 0.92, 9.42), at(1.16, 0.74, 9.60), at(1.10, 0.74, 11.0)], 0.1, 0.030).with(&pipe(&[at(1.20, 0.90, 9.10), at(1.20, 0.60, 9.10), at(1.24, 0.42, 9.16)], 0.06, 0.020)), of::COPPER);
    // reversing rod, on the driver's side
    m.put("reversing rod", block([1.02, 1.045], [PLATE + 0.30, PLATE + 0.36], [6.02, 6.9], 0.004).map(|p| v(p.x, p.y + (-p.z - 6.02) * 0.02, p.z)).with(&pipe(&[at(1.03, PLATE + 0.345, 6.85), at(1.05, PLATE + 0.62, 9.3)], 0.01, 0.020)), of::STEEL);
    m.put("reversing arm", plate_x(&link(o(5.98, PLATE + 0.10), 0.048, o(6.05, PLATE + 0.33), 0.034, 0.024), &[], 1.018, 1.048, 0.003), of::STEEL);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_engine_is_sound_and_every_bone_has_its_place() {
        let e = EngineSpec::moire();
        let m = e.build();
        assert_eq!(m.bones.len(), e.pose(0.0, 0.0).len());
        assert_eq!(m.faults(), Vec::<String>::new());
        let (lo, hi) = m.bounds("");
        assert!(hi.x < 1.60 && hi.y < 4.30, "outside the loading gauge: {hi}");
        assert!(lo.x > -1.60, "{lo}");
    }

    #[test]
    fn nothing_that_turns_hits_the_plate_or_the_ballast() {
        let e = EngineSpec::moire();
        let m = e.build();
        for k in 0..48 {
            let pose = e.pose(k as f32 / 48.0 * TAU * 1.02, 0.0);
            for p in m.placed.iter().filter(|p| p.bone != 0) {
                let s = &m.shapes[p.shape as usize];
                let at = pose[p.bone as usize] * p.at;
                for q in &s.mesh.points {
                    let q = at.transform_point3(*q);
                    assert!(q.y > -0.04, "{} goes down to {}", s.name, q.y);
                    // the wheels rise under their splashers, everything else stays below the plate
                    if q.x.abs() > 0.88 {
                        assert!(q.y < PLATE - 0.001, "{} comes up through the running plate at {q}", s.name);
                    }
                }
            }
        }
    }
}
