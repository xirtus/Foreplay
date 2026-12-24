// SPDX-License-Identifier: MPL-2.0
//! What a car weighs and how it carries that, added up from its parts: the numbers a driving model
//! needs. As drawn, or as it stands now, with a door open, a bonnet gone or the nose pushed in.

use super::{Body, Pattern, Wreck, hang};
use crate::kit::{Finish, Piece};
use crate::rig::{Fix, Role};
use bevy_math::{Mat3, Vec3};

/// How the weight of one part lies.
#[derive(Clone, Copy, Debug, Default)]
pub struct Load {
    /// Its centre of gravity, as drawn.
    pub middle: Vec3,
    /// Mean of `r * r^T` about that, square metres: times its mass, this is its share of the inertia.
    pub spread: Mat3,
    /// Where the middle hangs from, to follow it when the car is bent.
    pub(super) held: ([u32; 4], [f32; 4]),
}

/// Weight, centre of gravity and inertia of a car.
#[derive(Clone, Copy, Debug)]
pub struct Balance {
    /// Kilograms, without people, luggage or fuel unless the car was drawn with them.
    pub mass: f32,
    /// Centre of gravity, in the frame the car is drawn in: `x` left, `y` up from the road, `z` ahead.
    pub middle: Vec3,
    /// Moments and products of inertia about that point, kg m^2.
    pub inertia: Mat3,
    /// Of `mass`, what moves up and down with each wheel: front left, front right, rear left, rear right.
    pub unsprung: [f32; 4],
}

/// A tyre and its place.
#[derive(Clone, Copy, Debug, Default)]
pub struct Corner {
    /// Middle of the wheel.
    pub hub: Vec3,
    /// Outside radius, width and the radius of the rim it sits on, metres.
    pub tyre: f32,
    pub wide: f32,
    pub rim: f32,
}

impl Corner {
    /// Height of the sidewall as a share of the width: 0.60 for a "205/60".
    #[must_use]
    pub fn aspect(&self) -> f32 {
        (self.tyre - self.rim) / self.wide.max(1e-3)
    }
}

/// A bolt a suspension member turns on.
#[derive(Clone, Debug)]
pub struct Pivot {
    /// The nearest wheel: front left, front right, rear left, rear right.
    pub wheel: u8,
    /// Which parts it joins, numbers in [`Pattern::parts`]: the member first.
    pub member: u32,
    pub to: u32,
    pub at: Vec3,
}

/// The weight of a part taken as spread over its surface; a solid one keeps more of it inside, by
/// the same share for a ball as for a cube.
pub(super) fn load(p: &Piece) -> (Vec3, Mat3) {
    let (mut sum, mut mid, mut square) = (0.0f32, Vec3::ZERO, Mat3::ZERO);
    let from = p.mesh.points.first().copied().unwrap_or_default();
    let outer = |a: Vec3| Mat3::from_cols(a * a.x, a * a.y, a * a.z);
    for t in &p.mesh.tris {
        let [a, b, c] = t.map(|i| p.mesh.points[i as usize] - from);
        let area = 0.5 * (b - a).cross(c - a).length();
        sum += area;
        mid += area * (a + b + c) / 3.0;
        // exact for a triangle: by the middles of its sides
        square += (outer(0.5 * (a + b)) + outer(0.5 * (b + c)) + outer(0.5 * (c + a))) * (area / 3.0);
    }
    if sum <= 0.0 {
        return (from, Mat3::ZERO);
    }
    let mid = mid / sum;
    let solid = if matches!(p.role, Role::Lump(..)) && !matches!(p.finish, Finish::Tyre) { 0.6 } else { 1.0 };
    (from + mid, (square * (1.0 / sum) - outer(mid)) * solid)
}

pub(super) fn held(middle: Vec3, spread: Mat3, nodes: &[Vec3], b: &Body) -> Load {
    Load { middle, spread, held: hang(middle, nodes, b) }
}

/// Inertia of `mass` with this spread, moved `off` from the axis it is wanted about.
fn inertia(mass: f32, spread: Mat3, off: Vec3) -> Mat3 {
    let s = spread + Mat3::from_cols(off * off.x, off * off.y, off * off.z);
    (Mat3::from_diagonal(Vec3::splat(s.x_axis.x + s.y_axis.y + s.z_axis.z)) - s) * mass
}

/// How much of a part goes up and down with each wheel.
fn unsprung(name: &str, wheel: Option<u8>, l: &Load, hubs: &[Vec3; 4]) -> [f32; 4] {
    let mut out = [0.0; 4];
    if let Some(k) = wheel {
        out[k as usize] = 1.0;
        return out;
    }
    let has = |w: &[&str]| w.iter().any(|w| name.contains(w));
    let near = (0..4).min_by(|a, b| hubs[*a].distance_squared(l.middle).total_cmp(&hubs[*b].distance_squared(l.middle))).unwrap_or(0);
    let away = l.middle - hubs[near];
    // one solid axle from wheel to wheel, with the gears in it
    let mate = near ^ 1;
    if has(&["axle"]) && !has(&["crossmember", "shaft"]) && l.middle.x.abs() < 0.2 && away.with_x(0.0).length() < 0.15 {
        out[near] += 0.5;
        out[mate] += 0.5;
        return out;
    }
    if has(&["bumper", "lip", "tail", "window", "door", "grille", "spare", "mirror", "seat", "arm rest", "wiper", "lamp", "canopy", "pedal", "cable", "booster", "servo", "hand"]) {
        return out;
    }
    if away.length() < 0.30 && has(&["hub", "knuckle", "upright", "brake", "caliper", "calliper", "disc", "drum", "axle", "wheel", "tyre"]) {
        out[near] = 1.0;
    } else if away.length() < 0.75 && has(&["arm", "link", "strut", "spring", "damper", "shock", "shaft", "tie rod", "track rod", "torque rod", "fork"]) && !has(&["prop", "crossmember", "bridge", "subframe"]) {
        // one end on the car, the other on the wheel; a leaf lying across the car has both wheels
        if name.contains("spring") && l.middle.x.abs() < 0.1 {
            out[near] = 0.25;
            out[mate] = 0.25;
        } else {
            out[near] = 0.5;
        }
    }
    out
}

/// Bolts of the members between wheels and car.
pub(super) fn pivots(parts: &[super::Part], fixes: &[Fix], hubs: &[Vec3; 4]) -> Vec<Pivot> {
    let find = |n: &str| parts.iter().position(|p| p.name == n).map(|i| i as u32);
    let member = |n: &str| ["arm", "link", "strut", "damper", "shock", "leaf", "track rod", "tie rod", "torque rod", "torsion"].iter().any(|w| n.contains(w)) && !["bumper", "lip", "mirror", "rest", "wiper", "canopy", "mudguard"].iter().any(|w| n.contains(w));
    fixes.iter().filter_map(|f| {
        let Fix::Pin { a, b, at, .. } = f else { return None };
        let (m, to) = if member(a) { (a, b) } else if member(b) { (b, a) } else { return None };
        let wheel = (0..4).min_by(|a, b| hubs[*a].distance_squared(*at).total_cmp(&hubs[*b].distance_squared(*at)))?;
        (hubs[wheel].distance(*at) < 0.9).then_some(())?;
        Some(Pivot { wheel: wheel as u8, member: find(m)?, to: find(to)?, at: *at })
    }).collect()
}

/// The four tyres as they are drawn.
pub(super) fn corners(items: &[crate::rig::Item], parts: &[super::Part], hubs: &[Vec3; 4], tyre: (f32, f32)) -> [Corner; 4] {
    std::array::from_fn(|k| {
        let hub = hubs[k];
        let mut c = Corner { hub, tyre: tyre.0, wide: tyre.1, rim: 0.6 * tyre.0 };
        let own = parts.iter().zip(items).find(|(p, _)| p.wheel == Some(k as u8) && p.name.contains("tyre"));
        if let Some((_, i)) = own {
            let far = |p: &Vec3| (*p - hub).with_x(0.0).length();
            let r = i.mesh.points.iter().map(far).fold((f32::MAX, 0.0f32), |(l, h), r| (l.min(r), h.max(r)));
            // twin tyres are one part: only the outer one's width counts
            let x = i.mesh.points.iter().map(|p| p.x).fold((f32::MAX, f32::MIN), |(l, h), x| (l.min(x), h.max(x)));
            c = Corner { hub, tyre: r.1, wide: x.1 - x.0, rim: r.0 };
        }
        c
    })
}

impl Pattern {
    fn sum(&self, parts: impl Iterator<Item = (usize, Vec3)> + Clone) -> Balance {
        let mass: f32 = parts.clone().map(|(i, _)| self.parts[i].mass).sum();
        let middle = parts.clone().map(|(i, m)| self.parts[i].mass * m).sum::<Vec3>() / mass.max(1e-6);
        let (mut turn, mut wheels) = (Mat3::ZERO, [0.0; 4]);
        for (i, m) in parts {
            let p = &self.parts[i];
            turn += inertia(p.mass, p.load.spread, m - middle);
            let share = unsprung(&p.name, p.wheel, &p.load, &self.hubs);
            (0..4).for_each(|k| wheels[k] += p.mass * share[k]);
        }
        Balance { mass, middle, inertia: turn, unsprung: wheels }
    }

    /// Weight, centre of gravity and inertia of the car as it left the factory.
    #[must_use]
    pub fn balance(&self) -> Balance {
        self.sum(self.parts.iter().enumerate().map(|(i, p)| (i, p.load.middle)))
    }
}

impl Wreck {
    /// The same for the car as it stands: without what has flown off (an engine torn from its mounts
    /// still lies between the wings, and counts), and with what is bent or
    /// open where it is now. In the frame of the car as drawn, laid over its cabin.
    #[must_use]
    pub fn balance(&self) -> Balance {
        let (p, (at, q)) = (&self.pattern, self.pose());
        let back = q.inverse();
        let moved: Vec<Vec3> = p.parts.iter().map(|x| {
            let (n, w) = &x.load.held;
            x.load.middle + (0..4).map(|k| w[k] * (back * (self.at[n[k] as usize] - at) - p.nodes[n[k] as usize])).sum::<Vec3>()
        }).collect();
        p.sum((0..p.parts.len()).filter(|i| self.drawn(*i)).map(|i| (i, moved[i])))
    }
}
