//! The old mine of Trail Island: a tunnel through a hill, from the end of one valley to the end
//! of another, partly cut with picks and partly blasted, with timber, a track and lanterns. A
//! side tunnel leads to the chamber where the miners stopped.

use super::*;
use crate::mesh::{trs, Paint};
use std::collections::BinaryHeap;

/// The two mouths, each at the foot of its slope and looking at the other.
pub fn sites() -> [Site; 2] {
    let (a, b) = (Vec2::new(-319.0, 18.5), Vec2::new(-351.0, 103.0));
    let into = (b - a).normalize();
    [Site { foot: a, into }, Site { foot: b, into: -into }]
}

/// Metres between two lanterns.
const LANTERNS: f32 = 6.5;

/// The way from mouth to mouth, in and out of the hill, and the lamp of the chamber.
pub(super) fn spec(lay: &Layout, sites: &[Site; 2]) -> (CaveSpec, Vec<Lamp>) {
    let [a, b] = sites;
    let long = a.foot.distance(b.foot);
    let ground = |q: Vec2| crate::cliff::h_render(lay, q.x, q.y);
    // the mouths are dug in at the height of the valley before them
    let [ya, yb] = [a, b].map(|m| ground(m.at(-2.5, 0.0)) + 0.12);
    // the floor goes from one mouth to the other over a low crest, so that water runs out
    let p = |s: f32, side: f32, y: f32| {
        let q = a.at(s, side);
        let t = (s / long).clamp(0.0, 1.0);
        Vec3::new(q.x, ya + (yb - ya) * t + 2.4 * t * (1.0 - t) + y, q.y)
    };
    let out = |m: &Site| {
        let q = m.at(-5.0, 0.0);
        Vec3::new(q.x, ground(q) + 0.04, q.y)
    };
    let mut c = CaveSpec::blasted(33);
    c.blasted = 0.5;
    c.cell = if cfg!(debug_assertions) { 0.22 } else { 0.11 };
    c.fine = 0.2;
    c.works.drain = 0.10;
    c.routes.push(vec![
        Stop::new(out(a), 1.6, 3.0),
        Stop::new(p(0.0, 0.0, 0.0), 1.45, 2.8),
        Stop::new(p(11.0, 0.8, 0.0), 1.35, 2.6),
        Stop::new(p(24.0, 3.0, 0.0), 1.4, 2.65),
        Stop::new(p(38.0, 2.2, 0.0), 1.5, 2.8),
        Stop::new(p(52.0, -1.6, 0.0), 1.35, 2.6),
        Stop::new(p(66.0, -3.0, 0.0), 1.4, 2.7),
        Stop::new(p(long - 11.0, -1.0, 0.0), 1.35, 2.6),
        Stop::new(p(long, 0.0, 0.0), 1.45, 2.8),
        Stop::new(out(b), 1.6, 3.0),
    ]);
    // the side tunnel and its chamber, a little higher so that it stays dry
    c.routes.push(vec![
        Stop::new(p(38.0, 2.2, 0.0), 1.4, 2.6),
        Stop::new(p(42.0, 7.5, 0.1), 1.3, 2.5),
        Stop::new(p(45.0, 13.0, 0.2), 1.35, 2.6),
        Stop::new(p(47.0, 19.0, 0.3), 1.5, 2.8),
    ]);
    c.rooms.push(Room { at: p(47.5, 21.0, 0.3), size: Vec3::new(11.0, 4.6, 9.0), pool: None });
    let lamps = vec![Lamp { at: p(46.5, 21.5, 1.3), power: 9.0 }];
    (c, lamps)
}

/// A lantern under the end of a cap every few metres, on one side and then the other.
/// The lamps that are there already stand on boxes on the floor.
pub(super) fn lanterns(sets: &[TimberSet], g: &Grid, lamps: &mut Vec<Lamp>) {
    for l in lamps.iter_mut().filter(|_| !sets.is_empty()) {
        while l.at.y > g.origin.y && g.sample(l.at) > 0.02 {
            l.at.y -= 0.02;
        }
        l.at.y += BOX + 0.13;
    }
    for s in sets {
        let end = if lamps.len() % 2 == 0 { 0.17 } else { 0.83 };
        let at = s.cap[0].lerp(s.cap[1], end) - Vec3::Y * (s.cap_radius + 0.30);
        if lamps.iter().all(|l| l.at.distance(at) > LANTERNS) {
            lamps.push(Lamp { at, power: 4.0 });
        }
    }
}

/// Height of the box a lantern stands on.
const BOX: f32 = 0.42;

/// A powder box under a standing lantern: old timber of the cave, so that the lamps light it.
pub(super) fn stand(lamp: Vec3) -> Mesh {
    const TURN: f32 = 0.5;
    let middle = lamp - Vec3::Y * (0.125 + BOX * 0.5);
    let old = Paint { color: [1.0, 0.0, 0.1, 0.0], ..Paint::new(mat::CAVE, [1.0; 3]) };
    let mut m = Mesh::new();
    m.cuboid(trs(Vec3::ZERO, 0.0, 1.0), Vec3::new(0.30, BOX * 0.5, 0.20), &old);
    for y in [-0.12, 0.12] {
        m.cuboid(trs(Vec3::Y * y, 0.0, 1.0), Vec3::new(0.312, 0.025, 0.212), &old);
    }
    let turn = Mat3::from_rotation_y(-TURN);
    for v in &mut m.vertices {
        // the grain runs along the box
        let [x, y, z] = v.pos;
        v.uv = [0.5 + z, 0.5 + y];
        v.color[1] = (x + 0.4) / 16.0;
        v.color[3] = TURN / std::f32::consts::PI * 0.9;
        v.pos = (middle + turn * Vec3::from(v.pos)).to_array();
        v.normal = (turn * Vec3::from(v.normal)).to_array();
    }
    m
}

/// This lantern hangs from a cap; the others stand on boxes.
pub(super) fn hangs(sets: &[TimberSet], lamp: Vec3) -> bool {
    sets.iter().any(|s| s.cap[0].lerp(s.cap[1], 0.5).distance(lamp) < 1.6)
}

/// An oil lantern whose flame is at `at`, on a wire of `hang` metres.
pub(super) fn lantern(m: &mut Mesh, at: Vec3, hang: f32) {
    let iron = Paint::new(mat::IRON, [0.10, 0.085, 0.07]);
    let flame = Paint::new(mat::EMISSIVE, [7.5, 4.3, 1.7]);
    let glass = Paint::new(mat::EMISSIVE, [1.5, 0.85, 0.36]);
    let mut turn = |y: f32, r0: f32, r1: f32, h: f32, p: &Paint| m.cylinder(trs(at + Vec3::Y * y, 0.0, 1.0), r0, r1, h, 12, true, p);
    turn(-0.125, 0.062, 0.062, 0.045, &iron); // oil
    turn(-0.080, 0.040, 0.050, 0.020, &iron);
    turn(-0.060, 0.040, 0.046, 0.055, &glass);
    turn(-0.005, 0.046, 0.034, 0.065, &glass);
    turn(-0.045, 0.012, 0.004, 0.055, &flame);
    turn(0.060, 0.052, 0.045, 0.012, &iron);
    turn(0.072, 0.045, 0.014, 0.040, &iron); // chimney
    turn(0.112, 0.020, 0.020, 0.012, &iron);
    turn(0.120, 0.0025, 0.0025, hang - 0.12, &iron);
    for k in 0..4 {
        let a = std::f32::consts::FRAC_PI_2 * (k as f32 + 0.5);
        let side = Vec3::new(a.cos(), 0.0, a.sin()) * 0.054;
        m.cylinder(trs(at + side - Vec3::Y * 0.085, 0.0, 1.0), 0.0035, 0.0035, 0.155, 5, false, &iron);
    }
}

/// The easiest way on foot from before a mouth to the nearest road or trail.
pub fn way_in(lay: &Layout, site: &Site) -> Vec<Vec2> {
    const R: i32 = 90;
    const N: i32 = 2 * R + 1;
    let start = site.at(-5.0, 0.0);
    let place = |k: usize| start + Vec2::new((k as i32 % N - R) as f32, (k as i32 / N - R) as f32);
    let there = |q: Vec2| {
        let i = ((q - lay.masks.world(0, 0)) / crate::layout::CELL).round();
        let k = i.y as usize * lay.masks.nx + i.x as usize;
        q.distance(site.foot) > 14.0 && lay.masks.data.get(k).is_some_and(|m| m[0] > 0.4 || m[2] > 0.6)
    };
    let mut best = vec![(f32::MAX, usize::MAX); (N * N) as usize];
    let first = (R * N + R) as usize;
    best[first].0 = 0.0;
    // cheapest first: the heap is ordered by millimetres
    let mut open = BinaryHeap::from([(std::cmp::Reverse(0u64), first)]);
    while let Some((std::cmp::Reverse(cost), k)) = open.pop() {
        if cost > (best[k].0 * 1000.0) as u64 {
            continue;
        }
        let q = place(k);
        if there(q) {
            let mut way = vec![q];
            let mut k = k;
            while best[k].1 != usize::MAX {
                k = best[k].1;
                way.push(place(k));
            }
            return way;
        }
        let y = lay.h(q.x, q.y);
        for (dx, dz) in [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)] {
            let (i, j) = (k as i32 % N + dx, k as i32 / N + dz);
            if !(0..N).contains(&i) || !(0..N).contains(&j) {
                continue;
            }
            let to = (j * N + i) as usize;
            let (p, len) = (place(to), ((dx * dx + dz * dz) as f32).sqrt());
            let h = lay.h(p.x, p.y);
            // dry, and not over the mine's own cutting
            if h < 0.6 || (p - site.foot).dot(site.into) > -2.0 && p.distance(site.foot) < 9.0 {
                continue;
            }
            let steep = (h - y).abs() / len;
            let next = best[k].0 + len * (1.0 + (steep / 0.22).powi(2));
            if next < best[to].0 {
                best[to] = (next, k);
                open.push((std::cmp::Reverse((next * 1000.0) as u64), to));
            }
        }
    }
    Vec::new()
}
