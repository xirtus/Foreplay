// SPDX-License-Identifier: MPL-2.0
//! The hollow as water, lava or picks left it, before any rock falls.

use bevy_math::{Vec2, Vec3};
use foreplay_quarry::grid::layers;
use foreplay_quarry::noise::{cell, fbm, noise, smooth};

use crate::spec::{CaveKind, CaveSpec, Pool, Room, Stop};

/// What the open space is at a point. Distances in metres, positive in the air.
#[derive(Clone, Copy, Debug)]
pub struct Here {
    /// To the walls and ceiling, floor left out.
    pub vault: f32,
    /// Height above the floor.
    pub floor: f32,
    /// To the edge of the space the walker needs, positive inside it.
    pub clear: f32,
    /// How deep in a drill hole the point is, in a mined tunnel. Negative outside.
    pub drill: f32,
    /// 1 where the rock broke along its drill holes, 0 where it broke as it liked.
    pub trim: f32,
    /// 1 where the tunnel was blasted, 0 where picks cut it.
    pub blast: f32,
}

/// Where a point lies along a route, seen from above.
#[derive(Clone, Copy, Debug)]
pub struct Along {
    /// Metres to the right of the middle.
    pub side: f32,
    /// Metres from the start of the route.
    pub run: f32,
    /// Height of the planned floor, and half the width of the passage.
    pub y: f32,
    pub half: f32,
}

/// Metres of tunnel that one blast opens.
const ROUND: f32 = 2.2;

struct Leg {
    a: Stop,
    b: Stop,
    /// Metres from the start of the route.
    run: f32,
    route: usize,
}

/// The cave's plan, ready to be asked about any point.
pub struct Space<'s> {
    spec: &'s CaveSpec,
    legs: Vec<Leg>,
    lo: Vec3,
    n: [usize; 3],
    /// Legs that matter in each brick of `BRICK` metres.
    near: Vec<Vec<u16>>,
    off: Vec3,
    /// The floor's rise at each point of a square mesh of `SPAN` metres.
    rise: Vec<f32>,
    wide: usize,
}

const BRICK: f32 = 2.0;
const SPAN: f32 = 0.06;
const FAR: f32 = -1.0e3;

/// Smooth maximum: both hollows open into each other with a rounded lip.
pub fn join(a: f32, b: f32, k: f32) -> f32 {
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.max(b) + h * h * k * 0.25
}

/// Air inside an ellipse or ellipsoid, close to a true distance near its skin.
fn egg(p: Vec3, r: Vec3) -> f32 {
    let k0 = (p / r).length();
    let k1 = (p / (r * r)).length();
    if k1 < 1e-6 {
        return r.min_element();
    }
    k0 * (1.0 - k0) / k1
}

/// The route drawn as a curve through its stops.
pub fn curve(stops: &[Stop]) -> Vec<Stop> {
    let g = |i: isize| stops[i.clamp(0, stops.len() as isize - 1) as usize];
    let mut out = vec![stops[0]];
    for i in 0..stops.len() as isize - 1 {
        let (p0, p1, p2, p3) = (g(i - 1), g(i), g(i + 1), g(i + 2));
        let n = ((p2.at - p1.at).length() / 0.5).ceil().max(1.0) as usize;
        for k in 1..=n {
            let t = k as f32 / n as f32;
            // Catmull-Rom for the place, straight blending for the size
            let (a, b, c, d) = (p0.at, p1.at, p2.at, p3.at);
            let at = 0.5
                * (2.0 * b
                    + (c - a) * t
                    + (2.0 * a - 5.0 * b + 4.0 * c - d) * t * t
                    + (3.0 * b - a - 3.0 * c + d) * t * t * t);
            let u = smooth(0.0, 1.0, t);
            out.push(Stop {
                at,
                half_width: p1.half_width + (p2.half_width - p1.half_width) * u,
                height: p1.height + (p2.height - p1.height) * u,
            });
        }
    }
    out
}

impl<'s> Space<'s> {
    pub fn new(spec: &'s CaveSpec, off: Vec3, lo: Vec3, hi: Vec3) -> Self {
        let mut legs = Vec::new();
        for (route, r) in spec.routes.iter().enumerate() {
            let mut run = 0.0;
            for w in curve(r).windows(2) {
                legs.push(Leg {
                    a: w[0],
                    b: w[1],
                    run,
                    route,
                });
                run += w[0].at.distance(w[1].at);
            }
        }
        let s = ((hi - lo) / BRICK).ceil();
        let n = [s.x, s.y, s.z].map(|v| v as usize + 1);
        let half = BRICK * 0.5;
        let reach = legs
            .iter()
            .map(|l| l.a.height.max(l.b.height))
            .fold(0.0f32, f32::max);
        let leg_info: Vec<(Vec3, Vec3, f32, f32)> = legs
            .iter()
            .map(|l| {
                let ab = l.b.at - l.a.at;
                let inv_len2 = 1.0 / ab.length_squared();
                let size = l.a.half_width.max(l.b.half_width) * 1.5;
                (l.a.at, ab, inv_len2, size)
            })
            .collect();
        let mut near: Vec<Vec<u16>> = vec![Vec::new(); n[0] * n[1] * n[2]];
        let nx = n[0];
        let ny = n[1];
        layers(&mut near, nx * ny, |iz, slice| {
            let mut dists = vec![0.0f32; leg_info.len()];
            let cz = lo.z + iz as f32 * BRICK + half;
            for iy in 0..ny {
                let cy = lo.y + iy as f32 * BRICK + half;
                let row = iy * nx;
                for ix in 0..nx {
                    let c = Vec3::new(lo.x + ix as f32 * BRICK + half, cy, cz);
                    let mut best = f32::INFINITY;
                    for (k, &(a, ab, inv_len2, size)) in leg_info.iter().enumerate() {
                        let t = ((c - a).dot(ab) * inv_len2).clamp(0.0, 1.0);
                        let d = c.distance(a + ab * t) - size;
                        dists[k] = d;
                        best = best.min(d);
                    }
                    let limit = best.max(0.0) + reach + BRICK * 2.0;
                    let bucket = &mut slice[row + ix];
                    for (k, &d) in dists.iter().enumerate() {
                        if d < limit {
                            bucket.push(k as u16);
                        }
                    }
                }
            }
        });
        let wide = ((hi.x - lo.x) / SPAN) as usize + 3;
        let deep = ((hi.z - lo.z) / SPAN) as usize + 3;
        let mut s = Self {
            spec,
            legs,
            lo,
            n,
            near,
            off,
            rise: Vec::new(),
            wide,
        };
        let mut rise = vec![0.0; wide * deep];
        layers(&mut rise, wide, |z, row| {
            for (x, v) in row.iter_mut().enumerate() {
                *v = s.uneven(lo + Vec3::new(x as f32, 0.0, z as f32) * SPAN);
            }
        });
        s.rise = rise;
        s
    }

    fn legs(&self, p: Vec3) -> impl Iterator<Item = &Leg> {
        let q = (p - self.lo) / BRICK;
        let i: [usize; 3] = std::array::from_fn(|a| (q[a].max(0.0) as usize).min(self.n[a] - 1));
        self.near[i[0] + self.n[0] * (i[1] + self.n[1] * i[2])]
            .iter()
            .map(|k| &self.legs[*k as usize])
    }

    /// Distance along the ground to the nearest route at about this height.
    pub fn route(&self, p: Vec3) -> f32 {
        self.legs(p)
            .map(|l| {
                let (d, _, y) = beside(l, p);
                d + ((p.y - y).abs() - 4.0).max(0.0)
            })
            .fold(f32::INFINITY, f32::min)
    }

    /// Air in the cross-section of a passage: `l` metres to the side, `u` above the floor.
    fn section(&self, p: Vec3, l: f32, u: f32, w: f32, h: f32) -> f32 {
        let q = p + self.off;
        match self.spec.kind {
            CaveKind::Karst => {
                // a tube along the beds, and the slot its stream cut later
                let up = h * 0.60;
                let tube = egg(
                    Vec3::new(l, u - up, 0.0),
                    Vec3::new(w * 1.45, h * 0.44, 1.0e3),
                );
                let sway = 0.35 * w * noise(Vec3::new(q.x * 0.22, q.y * 0.35, q.z * 0.22));
                let slot = (w * 0.80 - (l + sway).abs()).min(up - u);
                join(tube, slot, 0.6)
            }
            CaveKind::LavaTube => {
                let pipe = egg(
                    Vec3::new(l, u - h * 0.36, 0.0),
                    Vec3::new(w * 1.3, h * 0.64, 1.0e3),
                );
                // the river stood at two levels and left a bench at each
                let bench = |y: f32, out: f32| {
                    let r = Vec2::new((l.abs() - w * 1.3 + out * 0.2).abs(), u - y);
                    out - r.length()
                };
                pipe - 0.0f32.max(bench(h * 0.16, 0.42)) * 0.8
                    - 0.0f32.max(bench(h * 0.34, 0.22)) * 0.7
            }
            CaveKind::Slot => {
                // floods swing from side to side as they cut down
                let v = Vec3::new(q.x * 0.30, q.y * 0.26, q.z * 0.30);
                let swing = 1.15 * w * noise(v) + 0.42 * w * noise(v * 2.1 + Vec3::splat(9.0));
                let grow =
                    0.30 * noise(Vec3::new(q.x * 0.22, q.y * 0.40, q.z * 0.22) + Vec3::splat(40.0));
                let t = (u / h).clamp(0.0, 1.0);
                let half = w * (1.05 - 0.45 * t + grow);
                let away = smooth(0.0, 1.6, u);
                (half - (l + swing * away).abs()).min(h - u)
            }
            CaveKind::Hewn => {
                let spring = (h - w).max(h * 0.45);
                if u < spring {
                    w - l.abs()
                } else {
                    let r = Vec2::new(l / w, (u - spring) / (h - spring));
                    (1.0 - r.length()) * w.min(h - spring)
                }
            }
        }
    }

    pub fn at(&self, p: Vec3) -> Here {
        let q = p + self.off;
        let swell = self.swell(p);
        let mut vault = FAR;
        let mut clear = FAR;
        // floors of the hollows that meet here, weighted by how far in each we are
        let (mut fs, mut fw) = (0.0f32, 0.0f32);
        let mut tell = |d: f32, f: f32| {
            let w = libm::expf((d * 1.6).clamp(-60.0, 12.0));
            fs += f * w;
            fw += w;
        };
        let walker = self.spec.walker;
        let mut route = f32::INFINITY;
        let (mut drill, mut trim) = (FAR, 0.0f32);
        // the kind of cutting in the passage we are deepest in
        let mut cut = (f32::NEG_INFINITY, 0.0f32);
        for (n, _) in self.spec.routes.iter().enumerate() {
            let mut c = FAR;
            let mut side = f32::INFINITY;
            // the leg we are in: nearest sideways, on this storey
            let mut own: Option<(f32, &Leg, f32, f32, f32, f32, f32)> = None;
            for leg in self.legs(p).filter(|l| l.route == n) {
                let (l, t, y) = beside(leg, p);
                let w = leg.a.half_width + (leg.b.half_width - leg.a.half_width) * t;
                let h = leg.a.height + (leg.b.height - leg.a.height) * t;
                let u = p.y - y;
                let off = ((u - h * 0.5).abs() - h * 0.5).max(0.0);
                let m = l * l + off * off;
                if own.is_none_or(|o| m < o.0) {
                    own = Some((m, leg, l, t, u, w, h));
                }
                side = side.min(l + (off - 2.0).max(0.0));
                let v = u - swell;
                c = c.max((walker.half_width - l).min(walker.height - v).min(v));
            }
            if let Some((_, leg, l, t, u, w, h)) = own {
                let side = signed(leg, p, l);
                let mut d = self.section(p, side, u, w, h);
                // clay and stones lie deeper against some walls than others
                let heap = 0.8 + 1.1 * noise(Vec3::new(q.x * 0.45, 12.0, q.z * 0.45));
                let mut bank = smooth(w * 0.55, w * 1.6, l) * 0.42 * w.min(1.5) * heap.max(0.1);
                if self.spec.kind == CaveKind::Hewn {
                    let run = leg.run + t * leg.a.at.distance(leg.b.at);
                    let blast = self.blast(run);
                    if d > cut.0 {
                        cut = (d, blast);
                    }
                    let (o, hole) = drilled(q, side, u, w, h, run, d);
                    d += o * blast;
                    if d.abs() < 1.0 && blast > 0.5 {
                        let on = smooth(-0.12, 0.25, noise(q * 0.42 + Vec3::splat(71.0)));
                        if on > trim {
                            trim = on;
                        }
                        drill = drill.max(hole - 0.2 * (1.0 - on));
                    }
                    // muck that nobody shovelled out lies in heaps against the left wall
                    let much = smooth(0.05, 0.50, noise(Vec3::new(3.0, run * 0.42, 8.0)));
                    if side < 0.0 {
                        bank += 0.55 * blast * much * smooth(w * 0.52, w * 1.15, l);
                    } else if self.spec.works.drain > 0.0 {
                        bank *= 0.15;
                    }
                }
                let rope = if self.spec.kind == CaveKind::LavaTube && u.abs() < 1.0 {
                    ropes(q, leg.run + t)
                } else {
                    0.0
                };
                tell(d, u - bank - rope);
                vault = join(vault, d, 0.9);
            }
            clear = clear.max(c);
            route = route.min(side);
        }
        let calm = smooth(walker.half_width, walker.half_width + 1.2, route);
        for r in &self.spec.rooms {
            let (d, f) = room(r, p, q, calm);
            if self.spec.kind == CaveKind::Hewn && d > -2.0 {
                // a chamber was trimmed to its wall too
                trim = 1.0;
            }
            tell(d, f);
            vault = join(vault, d, 1.4);
        }
        let floor = fs / fw - swell;
        // a hole to the sky widens downward, where its rim has fallen in
        for s in &self.spec.shafts {
            let l = Vec2::new(p.x - s.at.x, p.z - s.at.z).length();
            let ragged = 0.35 * s.radius * fbm(q * (0.9 / s.radius.max(0.5)), 3, 0.5);
            let r = s.radius * (1.0 + 0.5 * smooth(6.0, 0.0, p.y - s.at.y));
            vault = join(vault, (r + ragged - l).min(p.y - s.at.y), 1.2);
        }
        Here {
            vault,
            floor,
            clear,
            drill,
            trim,
            blast: cut.1,
        }
    }

    /// Height of the floor over the plan's smooth one: broad rises and dips, mounds of clay,
    /// rills where water ran, and on lava the tilted plates of its crust. Pools stay level.
    pub fn swell(&self, p: Vec3) -> f32 {
        let deep = self.rise.len() / self.wide;
        let x = ((p.x - self.lo.x) / SPAN).clamp(0.0, (self.wide - 2) as f32);
        let z = ((p.z - self.lo.z) / SPAN).clamp(0.0, (deep - 2) as f32);
        let (i, j) = (x as usize, z as usize);
        let (s, t) = (x - i as f32, z - j as f32);
        let k = i + self.wide * j;
        let r = &self.rise;
        let a = r[k] + (r[k + 1] - r[k]) * s;
        let b = r[k + self.wide] + (r[k + self.wide + 1] - r[k + self.wide]) * s;
        a + (b - a) * t
    }

    fn uneven(&self, p: Vec3) -> f32 {
        let a = self.spec.swell;
        if a <= 0.0 {
            return 0.0;
        }
        let q = p + self.off;
        let n = |k: f32, o: f32| noise(Vec3::new(q.x * k, o, q.z * k));
        let mut y = 0.85 * n(0.30, 3.0) + 0.55 * n(0.72, 9.0) + 0.24 * n(1.7, 15.0);
        y += 0.75 * smooth(0.12, 0.62, n(0.46, 21.0));
        // a rill follows a wandering line and has soft banks
        let line = n(0.24, 27.0) + 0.22 * n(0.8, 33.0);
        y -= 0.50 * smooth(0.13, 0.02, line.abs());
        let mut y = a * y + 0.05 * a * n(4.2, 39.0);
        if self.spec.kind == CaveKind::LavaTube {
            y += 0.45 * a * plates(q * 0.85);
        }
        for r in &self.spec.rooms {
            if let Some(b) = r.pool {
                let c = Vec2::new(p.x - r.at.x, p.z - r.at.z) - b.offset;
                y *= smooth(1.02, 1.75, c.length() / b.radius);
            }
        }
        // no higher or lower than a person takes in a few steps
        let y = 1.35 * a * libm::tanhf(y / (1.35 * a));
        self.graded(p, y)
    }

    /// Miners level the ground under their rails and dig a drain beside them.
    fn graded(&self, p: Vec3, y: f32) -> f32 {
        let works = self.spec.works;
        if self.spec.kind != CaveKind::Hewn || (works.gauge <= 0.0 && works.drain <= 0.0) {
            return y;
        }
        let Some(a) = self.along(p.x, p.z) else {
            return y;
        };
        let mut y = y;
        if works.gauge > 0.0 {
            let k = smooth(works.gauge * 1.35, works.gauge * 0.8, a.side.abs());
            y += (self.grade(a.run) - y) * k;
        }
        let edge = (a.side - (a.half - 0.10)).abs();
        let wander = 0.05 * noise(Vec3::new(a.run * 1.3, 5.0, 2.0));
        y - works.drain * smooth(0.30, 0.10, edge + wander)
    }

    /// How much of the rock was blasted at this distance along a route.
    fn blast(&self, run: f32) -> f32 {
        let share = self.spec.blasted;
        if share <= 0.0 || share >= 1.0 {
            return share;
        }
        // stretches of some ten metres; the first ones already show both kinds
        let n = 0.5
            + 0.75 * noise(Vec3::new(run * 0.16, 17.0, self.off.x))
            + 0.12 * noise(Vec3::new(run * 0.9, 23.0, self.off.x));
        smooth(1.0 - share - 0.07, 1.0 - share + 0.07, n)
    }

    /// Rise of the track over the planned floor.
    pub fn grade(&self, run: f32) -> f32 {
        0.95 * self.spec.swell * noise(Vec3::new(run * 0.21, 4.0, self.off.z))
    }

    /// The nearest route as seen from above.
    pub fn along(&self, x: f32, z: f32) -> Option<Along> {
        let p = Vec3::new(x, 0.0, z);
        let mut best: Option<(f32, Along)> = None;
        for leg in &self.legs {
            let (l, t, y) = beside(leg, p);
            if best.is_none_or(|b| l < b.0) {
                let half = leg.a.half_width + (leg.b.half_width - leg.a.half_width) * t;
                best = Some((
                    l,
                    Along {
                        side: signed(leg, p, l),
                        run: leg.run + t * leg.a.at.distance(leg.b.at),
                        y,
                        half,
                    },
                ));
            }
        }
        best.map(|b| b.1)
    }

    /// Level of standing water over this point of the ground, if the point is over a pool.
    pub fn water(&self, x: f32, z: f32) -> Option<f32> {
        let mut best: Option<f32> = None;
        if self.spec.kind == CaveKind::Hewn && self.spec.works.drain > 0.0 {
            best = self
                .along(x, z)
                .filter(|a| (a.side - (a.half - 0.10)).abs() < 0.45)
                .map(|a| a.y - 0.62 * self.spec.works.drain);
        }
        for r in &self.spec.rooms {
            let p = Vec3::new(x, r.at.y, z);
            let calm = smooth(
                self.spec.walker.half_width,
                self.spec.walker.half_width + 1.2,
                self.route(p),
            );
            if let Some(b) = r.pool.and_then(|b| basin(&b, r, p, p + self.off, calm).1) {
                let y = r.at.y + b;
                best = Some(best.map_or(y, |o| o.max(y)));
            }
        }
        best
    }
}

/// Sideways distance to a leg, how far along it, and the height of its floor there.
fn beside(l: &Leg, p: Vec3) -> (f32, f32, f32) {
    let a = Vec2::new(l.a.at.x, l.a.at.z);
    let d = Vec2::new(l.b.at.x, l.b.at.z) - a;
    let q = Vec2::new(p.x, p.z) - a;
    let t = (q.dot(d) / d.length_squared().max(1e-8)).clamp(0.0, 1.0);
    (
        (q - d * t).length(),
        t,
        l.a.at.y + (l.b.at.y - l.a.at.y) * t,
    )
}

fn signed(l: &Leg, p: Vec3, d: f32) -> f32 {
    let e = l.b.at - l.a.at;
    let q = p - l.a.at;
    if e.x * q.z - e.z * q.x < 0.0 { -d } else { d }
}

/// The marks of drilling round by round: how far the holes fan out past the line `d`, and how
/// deep in one of them the point is.
fn drilled(q: Vec3, side: f32, u: f32, w: f32, h: f32, run: f32, d: f32) -> (f32, f32) {
    let run = run + 0.16 * noise(q * 0.6) + 0.05 * noise(q * 2.1);
    let k = (run / ROUND).floor();
    let f = run / ROUND - k;
    let round = k as i32;
    // each round starts tight and ends wide, with a step back to the next
    let out = 0.11 * f * smooth(1.0, 0.88, f) - 0.03 + 0.06 * (cell(round, 11) - 0.5);
    let spring = (h - w).max(h * 0.45);
    let girth = if u < spring {
        u
    } else {
        spring + libm::atan2f(u - spring, side.abs()) * 0.5 * (w + h - spring)
    };
    const APART: f32 = 0.52;
    let i = (girth / APART).floor();
    let salt = (i as i32 as u32).wrapping_mul(2).wrapping_add(u32::from(side > 0.0) + 40);
    // holes are never quite straight, or where they were marked
    let bend = 0.10 * (cell(round, salt ^ 0x33) - 0.5) * f;
    let mid = (i + 0.5 + 0.34 * (cell(round, salt) - 0.5)) * APART + bend;
    let used = cell(round, salt ^ 0x7A) < 0.8;
    let deep = d + out + 0.012;
    let hole = if used && u > 0.25 {
        0.036 - Vec2::new(girth - mid, deep).length()
    } else {
        -1.0
    };
    (out, hole)
}

/// The wrinkled skin of a lava river that slowed down, in arcs that point downstream.
fn ropes(q: Vec3, _run: f32) -> f32 {
    let w = 0.8 * fbm(Vec3::new(q.x * 0.5, 0.0, q.z * 0.5), 3, 0.5);
    let on = smooth(-0.15, 0.35, noise(Vec3::new(q.x * 0.33, 8.0, q.z * 0.33)));
    let s = libm::sinf((q.z * 0.8 + q.x * 0.35 + w * 1.7) * 19.0);
    on * 0.035 * (1.0 - s.abs()) + 0.10 * w * on
}

/// The crust of cooled lava broke into plates: each sits at its own height and tilt, with a
/// crack between them. About -0.6..0.5.
fn plates(q: Vec3) -> f32 {
    let (fx, fz) = (q.x.floor() as i32, q.z.floor() as i32);
    let (mut best, mut next) = ((9.0f32, 0.0f32), 9.0f32);
    for k in 0..9 {
        let (x, z) = (fx + k % 3 - 1, fz + k / 3 - 1);
        let salt = (z as u32).wrapping_mul(104_729) ^ 0x9e37;
        let at = Vec2::new(x as f32 + cell(x, salt), z as f32 + cell(x, salt ^ 0x51ed));
        let d = Vec2::new(q.x, q.z) - at;
        let l = d.length();
        if l < best.0 {
            next = best.0;
            let tilt = Vec2::new(cell(x, salt ^ 7) - 0.5, cell(x, salt ^ 99) - 0.5);
            best = (l, d.dot(tilt) * 1.1 + 0.8 * (cell(x, salt ^ 1234) - 0.5));
        } else {
            next = next.min(l);
        }
    }
    let gap = next - best.0;
    best.1 * smooth(0.0, 0.10, gap) - 0.40 * smooth(0.09, 0.01, gap)
}

/// Air and height above the floor in a room.
fn room(r: &Room, p: Vec3, q: Vec3, calm: f32) -> (f32, f32) {
    let half = Vec3::new(r.size.x * 0.5, r.size.y * 0.74, r.size.z * 0.5);
    let c = p - r.at;
    // walls bulge in and out, or the room reads as an egg
    let v = Vec3::new(q.x, q.y * 0.6, q.z) * (2.2 / half.min_element().max(2.0));
    let bulge = 0.20 * half.min_element() * fbm(v, 3, 0.5);
    let d = egg(c - Vec3::Y * r.size.y * 0.26, half) + bulge;
    let e = Vec2::new(c.x / half.x, c.z / half.z).length();
    let heap = 0.8 + 1.1 * noise(Vec3::new(q.x * 0.45, 12.0, q.z * 0.45));
    let bank = 0.13 * r.size.y * heap.max(0.1) * smooth(0.50, 1.05, e) * calm;
    let dip = r.pool.map_or(0.0, |b| basin(&b, r, p, q, calm).0);
    (d, c.y - bank - dip)
}

/// Height of a pool's bed and terraces against the room's floor, and the water on it.
fn basin(b: &Pool, r: &Room, p: Vec3, q: Vec3, calm: f32) -> (f32, Option<f32>) {
    let c = Vec2::new(p.x - r.at.x, p.z - r.at.z) - b.offset;
    let v = Vec3::new(q.x, 0.0, q.z);
    // rims bow outward between the points where they hang on
    let lobes = 0.30 * noise(v * 0.55) + 0.16 * noise(v * 1.4).abs() + 0.03 * noise(v * 5.0);
    let t = (1.0 - c.length() / b.radius + lobes) - 1.2 * (1.0 - calm);
    if t <= 0.0 {
        return (0.0, None);
    }
    let bank = 0.42;
    if b.terraces == 0 {
        let level = -0.12;
        let y = -b.depth * smooth(0.0, 0.9, t);
        return (y, (y < level + 0.4).then_some(level));
    }
    let n = b.terraces as f32;
    let rise = (b.depth * 0.45 / n).min(0.28);
    if t < bank {
        let s = t / bank * n;
        let k = s.floor();
        let f = s - k;
        // a shallow pan, a rim, and the drop to the next pan
        let pan = -(0.55 * rise + 0.03) * smooth(0.0, 0.25, f) * smooth(0.86, 0.70, f);
        let drop = -rise * smooth(0.93, 1.0, f);
        (-k * rise + pan + drop, Some(-k * rise - 0.018))
    } else {
        let y = -n * rise - (b.depth - n * rise) * smooth(bank, 1.0, t);
        (y, Some(-n * rise - 0.018 + 0.0))
    }
}
