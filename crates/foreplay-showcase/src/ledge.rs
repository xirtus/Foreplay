//! Ledges to climb on Trail Island: broken shelves of rock all over the escarpment and the smaller
//! rock walls. They are shapes of their own, so they stay sharp on the 1 m ground.
//!
//! The shelves grow up a wall from its foot, each within a jump of the one it grew from, so
//! wherever they reach there is a way up. No two hang over each other closer than a body needs.
//! Gameplay stands on the same shapes ([`Shelf::blocks`]).

use crate::cliff::{h_env, Cliff, Column, DX, GRANITE, ROWS_FACE, ROWS_TOP};
use crate::layout::{cliff_halfwidth, cliff_z, coast_s, Layout, RX, RZ};
use crate::mesh::{mat, Mesh, Paint};
use crate::noise::{fbm, smoothstep};
use bevy_math::{Vec2, Vec3};
use std::collections::HashMap;

/// Distance between the cuts of a shelf (m).
const CUT: f32 = 0.25;
/// Free height kept above a shelf (m).
const HEAD: f32 = 2.4;

/// Mouths of the mine (x, z), and how far shelves stay from them (m).
const MOUTHS: [Vec2; 2] = [Vec2::new(-319.0, 18.5), Vec2::new(-351.0, 103.0)];
const MOUTH_CLEAR: f32 = 10.0;

/// One cut through a shelf, seen from above.
#[derive(Clone, Copy, Debug)]
pub struct Cut {
    /// Where the shelf leaves the wall.
    pub back: Vec2,
    /// Where the free floor starts, clear of rock that bulges above it.
    pub free: Vec2,
    /// Its outer edge.
    pub rim: Vec2,
    /// Height of its floor.
    pub top: f32,
}

impl Cut {
    /// Deep enough to stand on or to hit your head on, not the thin end of a shelf.
    fn solid(&self) -> bool {
        self.back.distance_squared(self.rim) > 0.35 * 0.35
    }
}

/// A shelf of rock on a wall.
#[derive(Clone, Debug)]
pub struct Shelf {
    pub thick: f32,
    pub cuts: Vec<Cut>,
    /// On the escarpment, not on a smaller wall.
    pub cliff: bool,
    /// How far the wall below runs out for every metre down.
    lean: f32,
}

impl Shelf {
    /// Convex pieces to stand on and bump into: outline from above and height.
    pub fn blocks(&self) -> impl Iterator<Item = (Vec<Vec2>, f32)> + '_ {
        self.cuts.windows(2).map(|w| {
            let root = |c: &Cut| c.back - (c.rim - c.back).normalize_or_zero() * 0.6;
            (vec![root(&w[0]), root(&w[1]), w[1].rim, w[0].rim], (w[0].top + w[1].top) * 0.5)
        })
    }

    /// The way it faces.
    fn out(&self) -> Vec2 {
        self.cuts.iter().map(|c| c.rim - c.back).sum::<Vec2>().normalize_or(Vec2::Y)
    }

    /// Places with room for both feet.
    fn floors(&self) -> impl Iterator<Item = Vec3> + '_ {
        let on = self.cuts.iter().filter(|c| c.free.distance_squared(c.rim) > 0.45 * 0.45);
        on.map(|c| {
            let p = c.free.lerp(c.rim, 0.5);
            Vec3::new(p.x, c.top, p.y)
        })
    }

    /// Can a player get from here to `to` with a step, a jump or a pull up?
    pub fn reaches(&self, to: &Shelf) -> bool {
        self.floors().step_by(2).any(|a| {
            to.floors().any(|b| {
                let d = b - a;
                let flat = d.x.hypot(d.z);
                flat < if d.y > 1.0 { 1.6 } else { 2.2 } && d.y > -2.0 && d.y < 1.9
            })
        })
    }

    /// The best place to stand.
    pub fn stand(&self) -> Vec3 {
        let mid = self.cuts.len() as f32 * 0.5;
        let room = |i: usize, c: &Cut| c.free.distance(c.rim).min(0.7) - (i as f32 - mid).abs() * 0.02;
        let best = self.cuts.iter().enumerate().max_by(|a, b| room(a.0, a.1).total_cmp(&room(b.0, b.1)));
        let c = best.map(|(_, c)| *c).unwrap_or(self.cuts[0]);
        let p = c.free.lerp(c.rim, 0.45);
        Vec3::new(p.x, c.top, p.y)
    }
}

/// Repeatable numbers in 0..1.
struct Dice(u32);

impl Dice {
    fn roll(&mut self, lo: f32, hi: f32) -> f32 {
        self.0 = self.0.wrapping_mul(0x915f_77f5).wrapping_add(0x6d2b_79f5);
        let mut h = self.0 ^ (self.0 >> 15);
        h = h.wrapping_mul(0x2c1b_3c6d);
        h ^= h >> 13;
        lo + (hi - lo) * (h & 0xff_ffff) as f32 / 16_777_216.0
    }
}

/// How far the drawn escarpment stands out (z) at `y` in one column; `None` off its face or where
/// it is tucked under the ground.
fn face_z(c: &Column, y: f32) -> Option<f32> {
    let face = ROWS_TOP..ROWS_TOP + ROWS_FACE;
    let cross = |r: usize| {
        let (a, b) = (c.pts[r], c.pts[r + 1]);
        let on = (a.y - y) * (b.y - y) <= 0.0 && c.disp[r] > 0.0;
        on.then(|| a.x + (b.x - a.x) * ((y - a.y) / (b.y - a.y + 1e-9)).clamp(0.0, 1.0))
    };
    face.filter_map(cross).reduce(f32::max)
}

/// The drawn escarpment as something to touch: its face pushes, and its shelves and rounded lip
/// carry. The ground below it knows nothing of the rock that stands out of it.
#[derive(Debug, Default)]
pub struct Face {
    cols: Vec<Column>,
    /// `face_z` of each column every 0.25 m from `low`.
    out: Vec<Vec<f32>>,
    low: f32,
}

const STEP_Y: f32 = 0.25;

impl Face {
    pub fn new(cliff: &Cliff) -> Self {
        let cols = cliff.cols.clone();
        let low = cols.iter().map(|c| c.h_bot).fold(f32::MAX, f32::min) - 1.0;
        let high = cols.iter().map(|c| c.h_top).fold(f32::MIN, f32::max) + 3.0;
        let n = ((high - low).max(0.0) / STEP_Y) as usize + 1;
        let row = |c: &Column| (0..n).map(|k| face_z(c, low + k as f32 * STEP_Y).unwrap_or(f32::MIN)).collect();
        Self { out: cols.iter().map(row).collect(), cols, low }
    }

    fn near(&self, x: f32) -> Option<usize> {
        let i = self.cols.partition_point(|c| c.x < x - DX * 0.5);
        self.cols.get(i).filter(|c| (c.x - x).abs() <= DX * 0.5 + 1e-3).map(|_| i)
    }

    /// The rock's furthest z over a span of heights.
    fn reach(&self, x: f32, y0: f32, y1: f32) -> f32 {
        let Some(i) = self.near(x) else { return f32::MIN };
        let k = |y: f32| ((y - self.low) / STEP_Y).round().max(0.0) as usize;
        let row = &self.out[i];
        row[k(y0).min(row.len() - 1)..=k(y1).min(row.len() - 1)].iter().copied().fold(f32::MIN, f32::max)
    }

    /// Push along +z for a body of radius `r` with feet at `p`.
    pub fn push(&self, p: Vec3, r: f32) -> f32 {
        let Some(i) = self.near(p.x) else { return 0.0 };
        let c = &self.cols[i];
        if p.z < c.z_top - 1.0 || p.z > c.z_bot + 8.0 {
            return 0.0;
        }
        // from just above the feet, so that what carries does not push
        (self.reach(p.x, p.y + 0.2, p.y + 1.7) + r - p.z).max(0.0)
    }

    /// The highest rock to stand on at or below `lim`.
    pub fn floor(&self, x: f32, z: f32, lim: f32) -> Option<f32> {
        let c = &self.cols[self.near(x)?];
        if z < c.pts[0].x || z > c.pts[c.pts.len() - 1].x {
            return None;
        }
        let cross = |w: &[Vec2]| {
            let (a, b) = (w[0], w[1]);
            let run = b.x - a.x;
            let y = a.y + (b.y - a.y) * (z - a.x) / run;
            (run > 0.0 && z >= a.x && z <= b.x && (b.y - a.y).abs() < run && y <= lim).then_some(y)
        };
        c.pts.windows(2).filter_map(cross).reduce(f32::max)
    }
}

/// Shelves over the whole island.
pub fn grow(lay: &Layout) -> Vec<Shelf> {
    let mut g = Growth::default();
    escarpment(&lay.cliff, &mut g);
    let cliff = g.shelves.len();
    walls(lay, &mut g);
    eprintln!("[ledge] {cliff} shelves on the escarpment, {} on smaller walls", g.shelves.len() - cliff);
    g.shelves
}

/// One place on a wall: where its face is, which way it looks, and where a body is clear of it.
struct Spot {
    back: Vec2,
    out: Vec2,
    clear: f32,
    /// How far the wall runs out for every metre down.
    lean: f32,
}

/// Shelves so far, and where they are.
#[derive(Default)]
struct Growth {
    shelves: Vec<Shelf>,
    /// Rim and height of every cut, on a 3 m grid.
    cells: HashMap<(i32, i32), Vec<(Vec2, f32)>>,
}

impl Growth {
    fn cell(p: Vec2) -> (i32, i32) {
        ((p.x / 3.0).floor() as i32, (p.y / 3.0).floor() as i32)
    }

    /// Is there room for a body on this shelf, and still on those around it?
    fn fits(&self, s: &Shelf) -> bool {
        let out = s.out();
        s.cuts.iter().filter(|c| c.solid()).all(|c| {
            let (cx, cz) = Self::cell(c.rim);
            let cells = (cx - 1..=cx + 1).flat_map(|i| (cz - 1..=cz + 1).map(move |j| (i, j)));
            cells.filter_map(|k| self.cells.get(&k)).flatten().all(|(p, y)| {
                let d = c.rim - *p;
                let up = c.top - y;
                // on a wall that leans back, the upper one may start behind the lower one
                let behind = -d.dot(out) * up.signum();
                up.abs() > HEAD || d.perp_dot(out).abs() > 0.3 || d.length_squared() > 9.0 || (behind > 0.7 && up.abs() > 0.3)
            })
        })
    }

    fn add(&mut self, s: Shelf) -> usize {
        for c in s.cuts.iter().filter(|c| c.solid()) {
            self.cells.entry(Self::cell(c.rim)).or_default().push((c.rim, c.top));
        }
        self.shelves.push(s);
        self.shelves.len() - 1
    }

    /// Climb from shelf `seed` as far as the wall goes, then branch off until nothing more fits.
    /// `spot` finds the wall at a height near a place.
    fn climb(&mut self, seed: usize, cliff: bool, dice: &mut Dice, spot: &dyn Fn(Vec2, f32) -> Option<Spot>) {
        let mut buds = vec![(seed, if dice.roll(0.0, 1.0) < 0.5 { 1.0 } else { -1.0 }, 0)];
        while let Some((from, way, tries)) = buds.pop() {
            if tries == 24 {
                continue;
            }
            // on the same way first, with a turn now and then, and back over it where that is full
            let turn = dice.roll(0.0, 1.0) < if tries < 12 { 0.1 } else { 0.75 };
            let s = &self.shelves[from];
            let next = if turn { -way } else { way };
            let mut firm = s.cuts.iter().filter(|c| c.solid());
            let Some(end) = (if next > 0.0 { firm.next() } else { firm.last() }) else { continue };
            let (rise, gap) = match dice.roll(0.0, 1.0) {
                // a pull up, high enough to pass over the ledges it came by
                _ if turn => (dice.roll(1.5, 1.95), dice.roll(-0.6, 0.2)),
                // across a gap
                r if r < 0.15 => (dice.roll(-0.3, 0.3), dice.roll(0.0, 0.6)),
                _ => (dice.roll(0.4, 0.95), dice.roll(-0.6, 0.15)),
            };
            let out = s.out();
            let at = end.back + Vec2::new(-out.y, out.x) * next * (gap + 0.35);
            buds.push((from, way, tries + 1));
            let long = length(dice) * if cliff { 1.0 } else { 1.7 } * (1.0 - tries as f32 / 40.0);
            if let Some(s) = shelf(at, next, end.top + rise, long, cliff, dice, spot)
                .filter(|s| self.shelves[from].reaches(s) && self.fits(s))
            {
                let new = self.add(s);
                buds.push((new, next, 0));
            }
        }
    }
}

/// Mostly a few steps long, some of them long enough to walk.
fn length(dice: &mut Dice) -> f32 {
    if dice.roll(0.0, 1.0) < 0.35 {
        dice.roll(3.0, 7.0)
    } else {
        dice.roll(1.5, 3.0)
    }
}

/// A shelf that starts at `at` and runs `long` metres along the wall.
fn shelf(at: Vec2, way: f32, y: f32, long: f32, cliff: bool, dice: &mut Dice, spot: &dyn Fn(Vec2, f32) -> Option<Spot>) -> Option<Shelf> {
    let n = (long / CUT) as usize;
    let mut line: Vec<Spot> = Vec::with_capacity(n + 1);
    let mut p = at;
    let mut late = 0;
    // the wall may end before the shelf does
    while line.len() <= n {
        let Some(s) = spot(p, y) else { break };
        // it stops where the face jumps back or out, or starts behind that
        if line.last().is_some_and(|l| (s.back - l.back).dot(s.out).abs() > 0.7) {
            if line.len() >= 6 {
                break;
            }
            line.clear();
            late += 1;
            if late > 2 {
                return None;
            }
        }
        p = s.back + Vec2::new(-s.out.y, s.out.x) * CUT * way;
        line.push(s);
    }
    if line.len() < 6 {
        return None;
    }
    let wide = dice.roll(0.6, 0.85) + 0.07 * long.min(4.0);
    let dip = dice.roll(-0.07, 0.07);
    let last = (line.len() - 1) as f32;
    // the ends thin out into the wall, one sooner than the other
    let ends = (dice.roll(0.4, 1.1) / (last * CUT), dice.roll(0.4, 1.1) / (last * CUT));
    let ends = (ends.0.min(0.4), ends.1.min(0.4));
    let mut left = 0;
    let mut chip = 0.0;
    let mut cuts: Vec<Cut> = Vec::with_capacity(line.len());
    let mut most: f32 = 0.0;
    for (k, s) in line.iter().enumerate() {
        // the front broke along joints a few hands apart
        if left == 0 {
            left = dice.roll(2.0, 5.0) as i32;
            chip = dice.roll(-0.16, 0.16);
        }
        left -= 1;
        let t = k as f32 / last;
        let body = smoothstep(0.0, ends.0, t) * smoothstep(0.0, ends.1, 1.0 - t);
        // a body is wider than one cut
        let clear = line[k.saturating_sub(1)..(k + 2).min(line.len())].iter().map(|s| s.clear).fold(0.0, f32::max);
        let deep = (clear + wide + chip + 0.22 * fbm(s.back * 0.9, 3, 61)) * body;
        most = most.max(deep);
        let top = y + dip * (t - 0.5) * last * CUT + 0.05 * fbm(s.back * 0.9, 2, 62);
        cuts.push(Cut { back: s.back, free: s.back + s.out * clear.min(deep), rim: s.back + s.out * deep, top });
    }
    if way > 0.0 {
        // the rim lies on the same side of every shelf
        cuts.reverse();
    }
    let room = cuts.iter().filter(|c| c.free.distance(c.rim) > 0.5).count();
    (most < 2.1 && room >= 3).then(|| Shelf { thick: if cliff { dice.roll(0.18, 0.5) } else { dice.roll(0.1, 0.3) }, cuts, cliff, lean: line.iter().map(|s| s.lean).sum::<f32>() / line.len() as f32 })
}

fn escarpment(cliff: &Cliff, g: &mut Growth) {
    let face = Face::new(cliff);
    let spot = |p: Vec2, y: f32| {
        let c = &face.cols[face.near(p.x)?];
        let back = face.reach(p.x, y - 0.3, y);
        let on = back > f32::MIN && y > c.foot() + 0.2 && y < c.h_top + 0.1;
        on.then(|| Spot { back: Vec2::new(p.x, back), out: Vec2::Y, clear: (face.reach(p.x, y, y + HEAD) - back).max(0.0), lean: 0.0 })
    };
    // tried by a climber: of 20 throws this one lets most ways from the foot reach the lip, 12 of 14
    let mut dice = Dice(423);
    // far apart first, so that the first climbs have room to reach the lip
    for apart in [17.0, 5.0, 2.0] {
        for c in cliff.cols.iter().step_by((apart / DX) as usize).filter(|c| c.bare > 0.95) {
            let foot = shelf(Vec2::new(c.x, c.z_bot), 1.0, c.foot() + dice.roll(0.45, 1.25), 2.0, true, &mut dice, &spot);
            if let Some(s) = foot.filter(|s| g.fits(s)) {
                let seed = g.add(s);
                g.climb(seed, true, &mut dice, &spot);
            }
        }
    }
}

/// Shelves up the smaller rock walls of the grown land and the coast.
fn walls(lay: &Layout, g: &mut Growth) {
    let v2 = |p: Vec3| Vec2::new(p.x, p.z);
    let ground = |p: Vec2| h_env(lay, p.x, p.y);
    let slope = |p: Vec2| {
        let e = 0.8;
        Vec2::new(ground(p + Vec2::X * e) - ground(p - Vec2::X * e), ground(p + Vec2::Y * e) - ground(p - Vec2::Y * e)) / (2.0 * e)
    };
    let kept_free = |p: Vec2| {
        let m = lay.masks(p.x, p.y);
        coast_s(p.x, p.y) < 0.02
            || m.road.max(m.paved).max(m.dirt) > 0.1
            || (p.y - cliff_z(p.x)).abs() < cliff_halfwidth(p.x) + 8.0
            || p.distance(v2(lay.town.plaza)) < lay.town.radius + 12.0
            || p.distance(v2(lay.harbor.plaza)) < 70.0
            || p.distance(v2(lay.pool_center)) < lay.pool_radius + 12.0
            || p.distance(lay.cave.at(24.0, 0.0)) < 40.0
            || MOUTHS.iter().any(|q| p.distance(*q) < MOUTH_CLEAR)
    };
    // only where the ground is steep enough to show as bare rock (scene.wgsl): the point at height `y` straight up or down the wall
    let spot = |mut p: Vec2, y: f32| {
        for _ in 0..6 {
            let s = slope(p);
            p += (s / s.length_squared().max(0.3) * (y - ground(p))).clamp_length_max(1.0);
        }
        let s = slope(p);
        let on = (ground(p) - y).abs() < 0.2 && s.length() > 1.5 && !kept_free(p);
        on.then(|| Spot { back: p, out: -s.normalize(), clear: 0.0, lean: 1.0 / s.length() })
    };
    let mut z = -RZ * 1.15;
    while z < RZ * 1.15 {
        let mut x = -RX * 1.15;
        while x < RX * 1.15 {
            let seed = Vec2::new(x, z);
            x += 2.5;
            if slope(seed).length() < 1.9 || kept_free(seed) {
                continue;
            }
            // foot of the wall
            let mut p = seed;
            for _ in 0..40 {
                let s = slope(p);
                if s.length() < 0.7 {
                    break;
                }
                p -= s.normalize() * 0.4;
            }
            let mut dice = Dice((x * 7.0) as i32 as u32 ^ ((z * 13.0) as i32 as u32).rotate_left(11));
            let first = shelf(seed, 1.0, ground(p) + dice.roll(0.5, 0.8), 2.0, false, &mut dice, &spot);
            if let Some(s) = first.filter(|s| g.fits(s)) {
                let bud = g.add(s);
                g.climb(bud, false, &mut dice, &spot);
            }
        }
        z += 2.5;
    }
}

/// The shelves as broken rock that grows out of the wall below and ends in a sharp brow.
pub fn mesh(shelves: &[Shelf]) -> Mesh {
    let mut m = Mesh::new();
    for (n, s) in shelves.iter().enumerate() {
        let tone = Dice(n as u32).roll(0.92, 1.12);
        let paint = Paint::new(mat::ROCK, GRANITE.map(|c| c * tone)).aux(if s.cliff { 1.0 } else { 3.0 });
        let base = m.vertices.len() as u32;
        let out = s.out();
        let last = s.cuts.len() - 1;
        let mut rows = 0;
        for (i, c) in s.cuts.iter().enumerate() {
            let d = c.rim.distance(c.back);
            let k = (d / 0.6).min(1.0);
            let t = s.thick * (0.4 + 0.6 * k);
            // out from the wall, height, how rough, shade
            let mut ring = [
                (-0.6, 0.03, 0.0, 0.7),
                (d * 0.15, 0.03, 0.3, 0.75),
                (d * 0.6, 0.01, 0.3, 1.0),
                (d - 0.09, -0.01, 0.3, 1.0),
                (d - 0.02, -0.06, 0.5, 1.0),
                (d, -0.12 - 0.3 * t, 0.7, 1.0),
                (d - 0.05, -0.1 - 0.9 * t, 0.8, 0.95),
                (d * 0.78, -0.2 - t - 0.08 * d, 1.0, 0.85),
                (d * 0.5, -0.2 - t - 0.3 * d, 1.0, 0.75),
                (d * 0.2, -0.2 - t - 0.65 * d, 1.0, 0.75),
                (-0.6, -0.2 - t - 1.1 * d, 0.0, 0.7),
            ];
            if !s.cliff {
                // the head of a rib of rock that runs down the wall
                let deep = (1.0 + 0.6 * fbm(c.back * 0.8, 2, 55)) * k;
                ring[7] = (d * 0.9, -0.2 - t - 0.35 * deep, 1.0, 0.9);
                ring[8] = (d * 0.6, -0.2 - t - 0.9 * deep, 1.6, 0.9);
                ring[9] = (d * 0.35, -0.2 - t - 1.9 * deep, 1.8, 0.95);
                ring[10] = (-0.4, -0.2 - t - 3.2 * deep, 1.0, 1.0);
                ring[1..].iter_mut().for_each(|r| r.0 += (-r.1).max(0.0) * s.lean);
            }
            if i == 0 || i == last {
                // the ends run out inside the wall
                ring.iter_mut().for_each(|r| r.0 = r.0.min(-0.12 + (-r.1).max(0.0) * s.lean));
            }
            rows = ring.len() as u32;
            for (o, y, rough, ao) in ring {
                let p = c.back + out * o;
                let w = Vec2::new(p.x * out.y - p.y * out.x, c.top + y);
                let r = rough * k * (0.16 * fbm(w * 1.4, 2, 53) + 0.07 * fbm(w * 4.1, 2, 54));
                let v = if y > -0.05 { Vec3::new(p.x, c.top + y + 0.25 * r, p.y) } else { Vec3::new(p.x + out.x * r, c.top + y + 0.5 * r, p.y + out.y * r) };
                m.vertex(v, Vec3::Y, w, &Paint { ao, ..paint });
            }
        }
        for i in 0..last as u32 {
            for k in 0..rows - 1 {
                let (a, b) = (base + i * rows + k, base + (i + 1) * rows + k);
                m.quad_idx(a, a + 1, b + 1, b);
            }
        }
    }
    m.recompute_normals();
    m
}
