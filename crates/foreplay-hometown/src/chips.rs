// SPDX-License-Identifier: MPL-2.0
//! Single bricks, slates and other small bits in flight.
//!
//! A falling house sheds thousands of them, and what they do to each other in the air is not worth
//! working out. Each one here meets the ground, limbs and solid parts by itself, so all of them run
//! at once on every core and the answer does not depend on how many there are. Once a bit lies
//! still it becomes solid for the next ones.

use crate::ground::Ground;
use crate::wreck::Limb;
use bevy_math::{IVec3, Mat3, Quat, Vec3};

/// Edge of a grid cell, metres.
const CELL: f32 = 0.5;
/// Most cells in the grid.
const MOST_CELLS: f32 = 1.0e6;
const FRICTION: f32 = 0.65;
const BOUNCE: f32 = 0.12;
/// Metres that a bit may be pressed into something before it is moved out, and how fast it is moved
/// at most, metres a second.
const SLOP: f32 = 0.002;
const OUT: f32 = 1.2;
/// Fastest turn, radians a second.
const SPIN: f32 = 45.0;
/// Contacts of one bit that are looked at.
const MOST: usize = 32;

/// A solid box that bits meet.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Solid {
    pub center: Vec3,
    pub axes: Mat3,
    pub half: Vec3,
    /// How the piece it belongs to moves, and about which point.
    pub v: Vec3,
    pub w: Vec3,
    pub mid: Vec3,
    /// Part, or `u32::MAX` for what is not part of the building.
    pub part: u32,
}

impl Solid {
    fn reach(&self) -> Vec3 {
        reach(&self.axes, self.half)
    }
}

fn reach(axes: &Mat3, half: Vec3) -> Vec3 {
    axes.x_axis.abs() * half.x + axes.y_axis.abs() * half.y + axes.z_axis.abs() * half.z
}

/// Which solids are near a place.
#[derive(Clone, Debug, Default)]
pub(crate) struct Grid {
    lo: Vec3,
    n: IVec3,
    cell: f32,
    solids: Vec<Solid>,
    /// The box around each solid.
    bounds: Vec<(Vec3, Vec3)>,
    spans: Vec<(IVec3, IVec3)>,
    start: Vec<u32>,
    cursor: Vec<u32>,
    items: Vec<u32>,
}

impl Grid {
    /// Sorts the solids into cells between `lo` and `hi`; what lies outside counts to the edge.
    pub fn fill(&mut self, lo: Vec3, hi: Vec3, solids: Vec<Solid>) {
        self.lo = lo;
        // larger cells for a tower, so that they stay few enough to clear in every step
        self.cell = CELL.max(((hi - lo).element_product() / MOST_CELLS).cbrt());
        self.n = ((hi - lo) / self.cell).ceil().as_ivec3().max(IVec3::ONE);
        let cells = (self.n.x * self.n.y * self.n.z) as usize;
        self.start.clear();
        self.start.resize(cells + 1, 0);
        self.bounds.clear();
        self.bounds.extend(solids.iter().map(|s| {
            let r = s.reach();
            (s.center - r, s.center + r)
        }));
        let lo = self.lo;
        let inv_cell = 1.0 / self.cell;
        let max_c = self.n - IVec3::ONE;
        let cell_of = |p: Vec3| ((p - lo) * inv_cell).floor().as_ivec3().clamp(IVec3::ZERO, max_c);
        self.spans.clear();
        self.spans.extend(self.bounds.iter().map(|b| (cell_of(b.0), cell_of(b.1))));
        let n = self.n;
        let each = |(a, b): (IVec3, IVec3), f: &mut dyn FnMut(usize)| {
            for z in a.z..=b.z {
                for y in a.y..=b.y {
                    for x in a.x..=b.x {
                        f((x + n.x * (y + n.y * z)) as usize);
                    }
                }
            }
        };
        for &s in &self.spans {
            each(s, &mut |c| self.start[c + 1] += 1);
        }
        for c in 0..cells {
            self.start[c + 1] += self.start[c];
        }
        self.items.clear();
        self.items.resize(self.start[cells] as usize, 0);
        self.cursor.clear();
        self.cursor.extend_from_slice(&self.start);
        for (i, &s) in self.spans.iter().enumerate() {
            each(s, &mut |c| {
                self.items[self.cursor[c] as usize] = i as u32;
                self.cursor[c] += 1;
            });
        }
        self.solids = solids;
    }

    fn cell(&self, p: Vec3) -> IVec3 {
        ((p - self.lo) / self.cell).floor().as_ivec3().clamp(IVec3::ZERO, self.n - IVec3::ONE)
    }

    /// Solids whose boxes touch the box between `lo` and `hi`, each once and in order.
    fn near(&self, lo: Vec3, hi: Vec3, out: &mut Vec<u32>) {
        out.clear();
        let (a, b) = (self.cell(lo), self.cell(hi));
        for z in a.z..=b.z {
            for y in a.y..=b.y {
                for x in a.x..=b.x {
                    let c = (x + self.n.x * (y + self.n.y * z)) as usize;
                    for &i in &self.items[self.start[c] as usize..self.start[c + 1] as usize] {
                        let b = &self.bounds[i as usize];
                        if b.0.cmple(hi).all() && b.1.cmpge(lo).all() {
                            out.push(i);
                        }
                    }
                }
            }
        }
        out.sort_unstable();
        out.dedup();
    }
}

/// A bit in flight.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Chip {
    pub center: Vec3,
    pub rotation: Quat,
    pub v: Vec3,
    pub w: Vec3,
}

/// The hardest knock of a step, newton seconds, on which part and which way.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Knock {
    pub on: u32,
    pub push: Vec3,
}

/// What all bits share in a step.
pub(crate) struct Around<'a> {
    pub grid: &'a Grid,
    pub ground: &'a Ground,
    pub limbs: &'a [(Limb, Vec3)],
    pub pull: Vec3,
    pub dt: f32,
    pub fastest: f32,
}

#[derive(Clone, Copy)]
struct Touch {
    /// From the bit's middle.
    arm: Vec3,
    /// Away from what it touches.
    n: Vec3,
    depth: f32,
    /// How what it touches moves there.
    v: Vec3,
    part: u32,
}

/// Where the line from `a` to `b` enters the box of half size `h` around 0: how far along, and
/// through which side. Nothing when it starts inside.
fn enters(a: Vec3, b: Vec3, h: Vec3) -> Option<(f32, usize, f32)> {
    let d = b - a;
    let (mut t0, mut t1, mut side) = (f32::MIN, f32::MAX, (0, 0.0));
    for k in 0..3 {
        if d[k].abs() < 1.0e-9 {
            if a[k].abs() > h[k] {
                return None;
            }
            continue;
        }
        let s = -d[k].signum();
        let (near, far) = ((s * h[k] - a[k]) / d[k], (-s * h[k] - a[k]) / d[k]);
        if near > t0 {
            (t0, side) = (near, (k, s));
        }
        t1 = t1.min(far);
    }
    ((0.0..=1.0).contains(&t0) && t0 <= t1).then_some((t0, side.0, side.1))
}

/// The part of the line from `a` to `b` that lies in the box of half size `h` around 0.
fn within(a: Vec3, b: Vec3, h: Vec3) -> Option<(f32, f32)> {
    let d = b - a;
    let (mut t0, mut t1) = (0.0f32, 1.0f32);
    for k in 0..3 {
        if d[k].abs() < 1.0e-9 {
            if a[k].abs() >= h[k] {
                return None;
            }
            continue;
        }
        let (p, q) = ((-h[k] - a[k]) / d[k], (h[k] - a[k]) / d[k]);
        (t0, t1) = (t0.max(p.min(q)), t1.min(p.max(q)));
    }
    (t0 < t1).then_some((t0, t1))
}

/// The four long edges of a box, as their middles and half their length.
fn long_edges(half: Vec3) -> ([Vec3; 4], Vec3) {
    let k = if half.x >= half.y.max(half.z) { 0 } else if half.y >= half.z { 1 } else { 2 };
    let (i, j) = ((k + 1) % 3, (k + 2) % 3);
    let at = |a: f32, b: f32| {
        let mut v = Vec3::ZERO;
        (v[i], v[j]) = (a * half[i], b * half[j]);
        v
    };
    let mut along = Vec3::ZERO;
    along[k] = half[k];
    ([at(-1.0, -1.0), at(1.0, -1.0), at(-1.0, 1.0), at(1.0, 1.0)], along)
}

const CORNERS: [Vec3; 8] = [
    Vec3::new(-1.0, -1.0, -1.0),
    Vec3::new(1.0, -1.0, -1.0),
    Vec3::new(-1.0, 1.0, -1.0),
    Vec3::new(1.0, 1.0, -1.0),
    Vec3::new(-1.0, -1.0, 1.0),
    Vec3::new(1.0, -1.0, 1.0),
    Vec3::new(-1.0, 1.0, 1.0),
    Vec3::new(1.0, 1.0, 1.0),
];

impl Chip {
    /// Moves on by one step.
    pub fn fly(&mut self, half: Vec3, mass: f32, a: &Around, near: &mut Vec<u32>) -> Option<Knock> {
        let dt = a.dt;
        self.v = ((self.v + a.pull * dt) * (1.0 - 0.05 * dt)).clamp_length_max(a.fastest);
        self.w = (self.w * (1.0 - 0.25 * dt)).clamp_length_max(SPIN);
        self.rotation = (Quat::from_scaled_axis(self.w * dt) * self.rotation).normalize();
        let axes = Mat3::from_quat(self.rotation);
        let inner = half.min_element();
        let from = self.center;
        let mut to = from + self.v * dt;
        let r = reach(&axes, half);
        a.grid.near(from.min(to) - r, from.max(to) + r, near);
        let mut touches = [Touch { arm: Vec3::ZERO, n: Vec3::Z, depth: 0.0, v: Vec3::ZERO, part: u32::MAX }; MOST];
        let mut count = 0;
        let mut touch = |t: Touch| {
            if count < MOST {
                touches[count] = t;
                count += 1;
            }
        };
        // thin boards must not be jumped over in one step
        let mut first: Option<(f32, usize, f32, u32)> = None;
        let leaps = from.distance_squared(to) > inner * inner;
        for &i in near.iter().filter(|_| leaps) {
            let s = &a.grid.solids[i as usize];
            let back = s.axes.transpose();
            if let Some((t, k, side)) = enters(back * (from - s.center), back * (to - s.center), s.half + Vec3::splat(inner))
                && first.is_none_or(|f| t < f.0)
            {
                first = Some((t, k, side, i));
            }
        }
        if let Some((t, k, side, i)) = first {
            let s = &a.grid.solids[i as usize];
            let n = s.axes.col(k) * side;
            to = from + (to - from) * t;
            let arm = -n * inner;
            touch(Touch { arm, n, depth: 0.0, v: s.v + s.w.cross(to + arm - s.mid), part: s.part });
        }
        let (chip_edges, chip_along) = long_edges(half);
        for &i in near.iter() {
            let s = &a.grid.solids[i as usize];
            let back = s.axes.transpose();
            let mid = back * (to - s.center);
            // boxes that a side of either keeps apart do not touch
            let across = back * axes;
            let wide = Mat3::from_cols(across.x_axis.abs(), across.y_axis.abs(), across.z_axis.abs());
            if mid.abs().cmpgt(s.half + wide * half).any() || (across.transpose() * mid).abs().cmpgt(half + wide.transpose() * s.half).any() {
                continue;
            }
            // where its long edges run through the solid
            for e in chip_edges {
                let (p, q) = (to + axes * (e - chip_along), to + axes * (e + chip_along));
                let Some((t0, t1)) = within(back * (p - s.center), back * (q - s.center), s.half) else { continue };
                for t in [t0, t1] {
                    let arm = p.lerp(q, t) - to;
                    let p = back * (to + arm - s.center);
                    let mut best = (f32::MAX, 0, 1.0f32, false);
                    for k in 0..3 {
                        let side = if mid[k] < 0.0 { -1.0 } else { 1.0 };
                        let (depth, clear) = (s.half[k] - side * p[k], mid[k].abs() > s.half[k]);
                        // out on the side where most of it still is
                        if (clear && !best.3) || (clear == best.3 && depth < best.0) {
                            best = (depth, k, side, clear);
                        }
                    }
                    let n = s.axes.col(best.1) * best.2;
                    touch(Touch { arm, n, depth: best.0, v: s.v + s.w.cross(to + arm - s.mid), part: s.part });
                }
            }
            // and where the solid's run through it
            let (edges, along) = long_edges(s.half);
            let own = axes.transpose();
            let there = own * (s.center - to);
            for e in edges {
                let (p, q) = (own * (s.center + s.axes * (e - along) - to), own * (s.center + s.axes * (e + along) - to));
                let Some((t0, t1)) = within(p, q, half) else { continue };
                for t in [t0, t1] {
                    let p = p.lerp(q, t);
                    // out through its thinnest side that faces the solid
                    let mut best = (f32::MAX, 0, 1.0f32);
                    for k in 0..3 {
                        let side = if there[k] < 0.0 { -1.0 } else { 1.0 };
                        let depth = half[k] - side * p[k];
                        if depth < best.0 {
                            best = (depth, k, side);
                        }
                    }
                    let arm = axes * p;
                    touch(Touch { arm, n: axes.col(best.1) * -best.2, depth: best.0, v: s.v + s.w.cross(to + arm - s.mid), part: s.part });
                }
            }
        }
        for (l, v) in a.limbs {
            let ab = l.b - l.a;
            let on = l.a + ab * ((to - l.a).dot(ab) / ab.length_squared().max(1e-6)).clamp(0.0, 1.0);
            let gap = to - on;
            let depth = l.radius + inner - gap.length();
            if depth > 0.0 {
                let n = gap.normalize_or(Vec3::Z);
                touch(Touch { arm: -n * inner, n, depth, v: *v, part: u32::MAX });
            }
        }
        // the wall of a pit, or a kerb
        let step = 0.3;
        if a.ground.height(to.x, to.y) - to.z > step {
            let low = a.ground.lowest_near(to.x, to.y);
            if low - to.z > step {
                to.z = low + inner;
                self.v = Vec3::ZERO;
            } else {
                (to.x, to.y) = (from.x, from.y);
                self.v = Vec3::new(-0.2 * self.v.x, -0.2 * self.v.y, self.v.z);
            }
        }
        for c in CORNERS {
            let arm = axes * (c * half);
            let p = to + arm;
            let depth = a.ground.height(p.x, p.y) - p.z;
            if depth > 0.0 && depth < step {
                touch(Touch { arm, n: Vec3::Z, depth, v: Vec3::ZERO, part: u32::MAX });
            }
        }
        let touches = &touches[..count];
        let mut hardest = None;
        if count > 0 {
            let light = 1.0 / mass;
            let sq = half * half * (mass / 3.0);
            let ease = Vec3::new(1.0 / (sq.y + sq.z), 1.0 / (sq.x + sq.z), 1.0 / (sq.x + sq.y));
            // how a blow turns it, worked out once for all its contacts
            let spin = Mat3::from_cols(axes.x_axis * ease.x, axes.y_axis * ease.y, axes.z_axis * ease.z) * axes.transpose();
            let turn = |t: Vec3| spin * t;
            let heavy = |arm: Vec3, n: Vec3| 1.0 / (light + turn(arm.cross(n)).cross(arm).dot(n));
            let mut held = [(0.0f32, Vec3::ZERO); MOST];
            let mut firm = [0.0f32; MOST];
            for (t, f) in touches.iter().zip(&mut firm) {
                *f = heavy(t.arm, t.n);
            }
            let aim = touches.iter().map(|t| (-(self.v + self.w.cross(t.arm) - t.v).dot(t.n) * BOUNCE - 0.1).max(0.0)).fold(0.0, f32::max);
            for _ in 0..4 {
                for ((t, h), firm) in touches.iter().zip(&mut held).zip(firm) {
                    let slide = self.v + self.w.cross(t.arm) - t.v;
                    let was = h.0;
                    h.0 = (was + (aim - slide.dot(t.n)) * firm).max(0.0);
                    let push = t.n * (h.0 - was);
                    self.v += push * light;
                    self.w += turn(t.arm.cross(push));
                    let slide = self.v + self.w.cross(t.arm) - t.v;
                    let along = slide - t.n * slide.dot(t.n);
                    let speed = along.length();
                    if speed > 1.0e-4 {
                        let way = along / speed;
                        let was = h.1;
                        h.1 = (was - way * (speed * heavy(t.arm, way))).clamp_length_max(h.0 * FRICTION);
                        let push = h.1 - was;
                        self.v += push * light;
                        self.w += turn(t.arm.cross(push));
                    }
                }
            }
            let mut out = Vec3::ZERO;
            for t in touches {
                out += t.n * (t.depth - SLOP - out.dot(t.n)).max(0.0);
            }
            to += (out * 0.5).clamp_length_max(OUT * dt);
            // crumbs of mortar and splinters keep it from rocking for ever
            if self.v.length_squared() < 0.16 && self.w.length_squared() < 4.0 {
                self.v *= 1.0 - 4.8 * dt;
                self.w *= 1.0 - 9.0 * dt;
            }
            self.v = self.v.clamp_length_max(a.fastest);
            self.w = self.w.clamp_length_max(SPIN);
            let k = (0..count).fold(0, |m, k| if held[k].0 > held[m].0 { k } else { m });
            hardest = Some(Knock { on: touches[k].part, push: -(touches[k].n * held[k].0 + held[k].1) });
        }
        self.center = to;
        hardest
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field() -> Ground {
        Ground { lo: bevy_math::Vec2::ZERO, hi: bevy_math::Vec2::ONE, seed: 1, shape: Some(|_, _| 0.0) }
    }

    fn run(chip: &mut Chip, half: Vec3, solids: Vec<Solid>, steps: usize) {
        let mut grid = Grid::default();
        grid.fill(Vec3::splat(-5.0), Vec3::splat(5.0), solids);
        let ground = field();
        let a = Around { grid: &grid, ground: &ground, limbs: &[], pull: Vec3::NEG_Z * 9.81, dt: 1.0 / 120.0, fastest: 30.0 };
        let mut near = Vec::new();
        for _ in 0..steps {
            chip.fly(half, 2.5, &a, &mut near);
        }
    }

    const BRICK: Vec3 = Vec3::new(0.1075, 0.05125, 0.0325);

    #[test]
    fn a_brick_comes_to_rest_on_the_ground() {
        let mut c = Chip { center: Vec3::new(0.0, 0.0, 3.0), rotation: Quat::from_rotation_x(0.6) * Quat::from_rotation_y(0.4), v: Vec3::X * 2.0, w: Vec3::new(3.0, -2.0, 1.0) };
        run(&mut c, BRICK, Vec::new(), 600);
        assert!(c.v.length() < 0.05 && c.w.length() < 0.1, "still moves: {c:?}");
        let low = reach(&Mat3::from_quat(c.rotation), BRICK).z;
        assert!((c.center.z - low).abs() < 0.01, "not on the ground: {c:?}");
    }

    #[test]
    fn a_fast_brick_does_not_pass_a_thin_board() {
        let board = Solid { center: Vec3::Z, axes: Mat3::IDENTITY, half: Vec3::new(1.0, 1.0, 0.006), v: Vec3::ZERO, w: Vec3::ZERO, mid: Vec3::ZERO, part: 0 };
        let mut c = Chip { center: Vec3::new(0.1, 0.1, 2.0), rotation: Quat::from_rotation_y(0.3), v: Vec3::NEG_Z * 28.0, w: Vec3::ZERO };
        run(&mut c, BRICK, vec![board], 400);
        assert!(c.center.z > 1.0 && c.center.z < 1.12, "{c:?}");
    }

    #[test]
    fn a_plank_lies_across_two_beams() {
        let beam = |x: f32| Solid { center: Vec3::new(x, 0.0, 1.0), axes: Mat3::IDENTITY, half: Vec3::new(0.03, 1.0, 0.05), v: Vec3::ZERO, w: Vec3::ZERO, mid: Vec3::ZERO, part: 0 };
        let mut c = Chip { center: Vec3::new(0.0, 0.0, 1.5), rotation: Quat::from_rotation_y(0.1), v: Vec3::ZERO, w: Vec3::ZERO };
        let half = Vec3::new(0.6, 0.08, 0.012);
        run(&mut c, half, vec![beam(-0.3), beam(0.3)], 600);
        assert!((c.center.z - 1.062).abs() < 0.01, "not on the beams: {c:?}");
        assert!(c.v.length() < 0.05 && c.w.length() < 0.1, "still moves: {c:?}");
    }
}
