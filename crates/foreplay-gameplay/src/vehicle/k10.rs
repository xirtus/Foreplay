// SPDX-License-Identifier: MPL-2.0
//! K10703 hardpoints, solid-axle geometry and spring forces.
//!
//! Adapted from the authored Causeway K10 rig in `fernbank_island/k10.rs`.
//! The sandbox supplies tire contacts and uses its existing vehicle integrator.
use bevy_math::{Mat4, Quat, Vec3};

pub const CG_HEIGHT: f32 = 0.96;
pub const TRACK: f32 = 1.742;
pub const WB: f32 = 2.9845;
pub const R: f32 = 0.4445;
pub const DROOP: f32 = 0.12;
const CG: Vec3 = Vec3::new(0., CG_HEIGHT, WB * 0.38);
fn side(i: usize) -> f32 {
    if i % 2 == 0 { -1. } else { 1. }
}
fn station(i: usize) -> f32 {
    if i < 2 { 0. } else { WB }
}
pub fn hub(i: usize) -> Vec3 {
    Vec3::new(side(i) * TRACK * 0.5, R, station(i))
}
fn shock(i: usize) -> (Vec3, Vec3) {
    let s = side(i);
    if i < 2 {
        (
            Vec3::new(s * 0.470, 0.409, 0.100),
            Vec3::new(s * 0.423, 0.940, 0.280),
        )
    } else {
        (
            Vec3::new(s * 0.572, 0.409, WB + s * 0.100),
            Vec3::new(s * 0.525, 0.947, WB + s * 0.280),
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Part {
    Body,
    Wheel(usize),
    Axle(usize),
    Upper(usize),
    Lower(usize),
    Shaft(usize),
    Drag,
    Leaf(usize),
    RearLeaf(usize),
    Shackle(usize),
}
pub fn classify(name: &str) -> Part {
    for (i, p) in ["FL.", "FR.", "RL.", "RR."].into_iter().enumerate() {
        if let Some(n) = name.strip_prefix(p) {
            let k = n.split('.').next().unwrap();
            if n == "cap" {
                return Part::Upper(i);
            }
            if k.starts_with("wheel_")
                || matches!(
                    k,
                    "tyre" | "sidewall" | "lip" | "wheel" | "hub" | "cap" | "vent" | "tread"
                )
            {
                return Part::Wheel(i);
            }
            if matches!(
                k,
                "disc" | "drum" | "U_leg" | "U_bridge" | "tab" | "clamp_plate" | "strike" | "low"
            ) {
                return Part::Axle(i / 2);
            }
            if matches!(k, "barrel" | "seal" | "band" | "reservoir") {
                return Part::Upper(i);
            }
            if k == "rod" {
                return Part::Lower(i);
            }
            if k.starts_with("leaf") {
                return Part::Leaf(i);
            }
            if k.starts_with("shackle") || k.starts_with("rear_eye") {
                return Part::Shackle(i);
            }
        }
    }
    if name.starts_with("F.")
        || name.starts_with("Knuckle")
        || name.starts_with("Caliper")
        || matches!(name, "Tie" | "L.steer" | "R.steer" | "Steering arm")
    {
        Part::Axle(0)
    } else if name.starts_with("R.")
        && !name.starts_with("R.rail")
        && matches!(name, "R.tube" | "R.diff" | "R.cover")
    {
        Part::Axle(1)
    } else if name == "Front prop" {
        Part::Shaft(0)
    } else if name == "Rear prop" {
        Part::Shaft(1)
    } else if name == "Drag" {
        Part::Drag
    } else {
        Part::Body
    }
}

fn half(i: usize) -> f32 {
    if i < 2 { 0.574 } else { 0.638 }
}
fn pad(i: usize) -> f32 {
    if i < 2 { 0.401 } else { 0.503 }
}
fn arc(h: f32, z: f32) -> f32 {
    (h * h + 0.118f32.powi(2) - (0.118 - z).powi(2))
        .max(0.)
        .sqrt()
        - h
}
fn beam_pose(i: usize, dz: &[f32; 4]) -> Mat4 {
    let avg = (dz[i] + dz[i + 1]) * 0.5;
    let tilt = (dz[i + 1] - dz[i]) / TRACK;
    let p = pad(i);
    let a = arc(half(i), avg - p * tilt);
    let b = arc(half(i), avg + p * tilt);
    let skew = (b - a) / (2. * p);
    let across = Vec3::new((1. - tilt * tilt - skew * skew).sqrt(), tilt, skew);
    let rot = Quat::from_xyzw(0., -across.z, across.y, 1. + across.x).normalize();
    let pivot = Vec3::new(0., R, station(i));
    Mat4::from_rotation_translation(rot, pivot + Vec3::new(0., avg, (a + b) * 0.5) - rot * pivot)
}
/// Convert a native K10 point (right, up, rear) into the sandbox vehicle frame.
pub fn native_to_local() -> Mat4 {
    Mat4::from_rotation_y(std::f32::consts::PI) * Mat4::from_translation(-CG)
}

#[derive(Clone, Debug)]
pub struct Suspension {
    length: [f32; 4],
    beam: [Mat4; 2],
}

impl Default for Suspension {
    fn default() -> Self {
        Self {
            length: std::array::from_fn(|i| {
                let (a, b) = shock(i);
                a.distance(b)
            }),
            beam: [Mat4::IDENTITY; 2],
        }
    }
}

impl Suspension {
    /// Native leaf, helper, damper, bump-stop and anti-roll forces at sampled wheel contacts.
    pub(super) fn solve(
        &mut self,
        dt: f32,
        mass: f32,
        comp: [f32; 4],
        contacts: [bool; 4],
    ) -> [f32; 4] {
        let dz = std::array::from_fn(|i| {
            if contacts[i] {
                (comp[i] - DROOP).clamp(-DROOP, 0.20)
            } else {
                -DROOP
            }
        });
        self.beam = [beam_pose(0, &dz), beam_pose(2, &dz)];
        std::array::from_fn(|i| {
            let front = i < 2;
            let z = dz[i];
            let (a, b) = shock(i);
            let low = self.beam[i / 2].transform_point3(a);
            let length = low.distance(b);
            let vel = ((self.length[i] - length) / dt).clamp(-4.0, 4.0);
            self.length[i] = length;
            if !contacts[i] {
                return 0.0;
            }
            let damping = match (front, vel > 0.0) {
                (true, true) => 2850.0,
                (true, false) => 4350.0,
                (false, true) => 2000.0,
                (false, false) => 3050.0,
            };
            let pair = dz[i ^ 1];
            let roll = (z - pair) * if front { 9700.0 } else { 3900.0 };
            let seat = (z + pair) * 0.5 + (z - pair) * pad(i) / TRACK;
            let stop = (seat - 0.100).max(0.0) * 185000.0;
            let spring = if front {
                46000.0 * z
            } else {
                34000.0 * z + 20000.0 * (seat - 0.075).max(0.0)
            };
            let preload = mass * crate::math::G * 0.5 * if front { 0.62 } else { 0.38 };
            (preload + spring + vel * damping * (b.y - low.y) / length + roll + stop).max(0.0)
        })
    }

    pub(super) fn hub_local(&self, i: usize) -> Vec3 {
        native_to_local().transform_point3(self.beam[i / 2].transform_point3(hub(i)))
    }

    pub fn part_transform(&self, part: Part) -> Mat4 {
        let frame = native_to_local();
        frame * self.native_part_transform(part) * frame.inverse()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn k10_axles_keep_the_authored_track_and_static_preload() {
        let mut rig = Suspension::default();
        let mass = 2220.0;
        let settled = rig.solve(1.0 / 120.0, mass, [DROOP; 4], [true; 4]);
        assert!((settled.iter().sum::<f32>() - mass * crate::math::G).abs() < 0.1);
        let articulate = [DROOP + 0.14, 0.0, DROOP + 0.04, DROOP];
        let loads = rig.solve(1.0 / 120.0, mass, articulate, [true, false, true, true]);
        assert_eq!(loads[1], 0.0);
        for i in [0, 2] {
            assert!((rig.hub_local(i).distance(rig.hub_local(i + 1)) - TRACK).abs() < 1e-5);
            assert_ne!(rig.part_transform(Part::Axle(i / 2)), Mat4::IDENTITY);
        }
    }
}

fn aim(a: Vec3, b: Vec3, dest: Vec3, stretch: bool) -> Mat4 {
    let axis = (b - a).normalize();
    let rot = Quat::from_rotation_arc(axis, (dest - a).normalize());
    let mut m = Mat4::IDENTITY;
    if stretch {
        let k = dest.distance(a) / b.distance(a) - 1.;
        m.x_axis += (axis * axis.x * k).extend(0.);
        m.y_axis += (axis * axis.y * k).extend(0.);
        m.z_axis += (axis * axis.z * k).extend(0.);
    }
    Mat4::from_translation(a) * Mat4::from_quat(rot) * m * Mat4::from_translation(-a)
}
pub fn shaft(i: usize) -> (Vec3, Vec3) {
    if i == 0 {
        (Vec3::new(0.224, 0.695, 1.120), Vec3::new(0.224, R, 0.124))
    } else {
        (Vec3::new(0., 0.729, 1.250), Vec3::new(0., R, WB - 0.120))
    }
}
pub const DRAG: (Vec3, Vec3) = (
    Vec3::new(-0.629, 0.703, -0.566),
    Vec3::new(-0.631, 0.594, -0.007),
);
impl Suspension {
    fn native_part_transform(&self, part: Part) -> Mat4 {
        match part {
            Part::Axle(i) => self.beam[i],
            Part::Upper(i) | Part::Lower(i) => {
                let (a, b) = shock(i);
                let dest = self.beam[i / 2].transform_point3(a);
                let m = aim(b, a, dest, false);
                if matches!(part, Part::Lower(_)) {
                    Mat4::from_translation(dest - m.transform_point3(a)) * m
                } else {
                    m
                }
            }
            Part::Shaft(i) => {
                let (a, b) = shaft(i);
                aim(a, b, self.beam[i].transform_point3(b), true)
            }
            Part::Drag => aim(DRAG.0, DRAG.1, self.beam[0].transform_point3(DRAG.1), true),
            Part::Leaf(i) | Part::RearLeaf(i) | Part::Shackle(i) => {
                let seat = Vec3::new(side(i) * pad(i), 0.541, station(i));
                let p = self.beam[i / 2].transform_point3(seat);
                let rear = seat + Vec3::new(0., 0.118, half(i));
                let pivot = rear + Vec3::new(0., 0.120, -0.057);
                let d = pivot - p;
                let s = pivot.distance(rear);
                let h = seat.distance(rear);
                let t = (d.length_squared() + h * h - s * s) / (2. * d.length());
                let new_rear = p
                    + d.normalize() * t
                    + Vec3::X.cross(d).normalize() * (h * h - t * t).max(0.).sqrt();
                if matches!(part, Part::Shackle(_)) {
                    aim(pivot, rear, new_rear, true)
                } else {
                    // Two effective chords, anchored at the hanger, seat and shackle.
                    let (end, dest) = if matches!(part, Part::RearLeaf(_)) {
                        (rear, new_rear)
                    } else {
                        let front = seat + Vec3::new(0., 0.118, -half(i));
                        (front, front)
                    };
                    Mat4::from_translation(p - seat) * aim(seat, end, dest - p + seat, true)
                }
            }
            _ => Mat4::IDENTITY,
        }
    }
}
