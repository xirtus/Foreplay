// SPDX-License-Identifier: MPL-2.0

//! The deer and elk of the ravine, and those who live beside them or off them:
//! hares and squirrels, a bear, two wolves, a coyote, a fox, a mountain lion, a
//! lynx, a bobcat and two raccoons, two condors over them all, an eagle and
//! vultures, an owl and crows, salmon in the creek, and hummingbirds and
//! monarchs at the flowers.
//!
//! Eris lives their lives: when each one is hungry, thirsty, tired or afraid,
//! and where it goes for it. Fauna grows their bodies and moves them. This
//! file finds the meadows, the drinking places and the way between them on
//! Rainline's own ground, and carries out what Eris decided step by step.

use super::blossoms::Blossoms;
use super::flock::Flock;
use super::ground::river_surface;
use super::salmon_run::Run;
use super::sores::{Does, Sores};
use super::{Mesh, Vertex, World};
use bevy_math::{Quat, Vec2, Vec3};
use foreplay_eris::living::land::{Land, PlaceKind, Spot};
use foreplay_eris::living::life::{Act, HOUR, Id, Species};
use foreplay_eris::living::stalk::{Bite, Held, Hunt, Kill, Move, Sight, Stalk};
use foreplay_eris::living::story::What;
use foreplay_eris::living::world::World as Life;
use foreplay_fauna::wing::Flight;
use foreplay_fauna::{Body, Head, Intent, Part, Plan, Walker};
use foreplay_fauna::{condor, salmon};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::f32::consts::{PI, TAU};

pub(super) const COAT: u32 = 77;
pub(super) const EYE: u32 = 78;
/// A day in the ravine is an hour at the screen.
const HASTE: f32 = 24.0;
/// They see somebody from here.
const SEES: f32 = 27.0;
/// A hunter on its way is not suffered closer than this.
const HUNTED: f32 = 9.0;
/// Seconds between two pulls at one that has not gone down. A guess.
const PULLS: f32 = 1.2;
/// How far from its middle a cat's meal lies, in heights of its hips.
const MOUTH: f32 = 1.15;
/// A cat that has not found its moment after so long rushes all the same, seconds.
const AT_LAST: f32 = 240.0;
/// So long it takes the other one to start when it is rushed, seconds. A guess.
const STARTLED: f32 = 0.25;
/// Blood and torn skin are seen from here, metres.
const BLOOD: f32 = 35.0;
/// How far ahead of its middle a drinking deer has its lips.
const REACH: f32 = 0.9;

/// What the animals of one kind have in common.
#[derive(Clone, Copy)]
struct Kind {
    species: Species,
    plan: fn(u64) -> Plan,
    /// The size of its smallest detail in metres.
    cell: f32,
    /// How close somebody may come, and how fast it goes.
    shy: f32,
    walk: f32,
    run: f32,
    /// Locks of fur that stand off its skin.
    locks: usize,
}

const fn kind(
    species: Species,
    plan: fn(u64) -> Plan,
    cell: f32,
    [shy, walk, run]: [f32; 3],
    locks: usize,
) -> Kind {
    Kind {
        species,
        plan,
        cell,
        shy,
        walk,
        run,
        locks,
    }
}

const DEER: [f32; 3] = [12.0, 1.15, 8.0];
const DOE: Kind = kind(Species::Deer, Plan::deer, 0.007, DEER, 0);
const BUCK: Kind = kind(Species::Deer, Plan::buck, 0.007, DEER, 0);
const BEAR: Kind = kind(
    Species::Bear,
    |seed| Plan::bear(seed).with_jaws(),
    0.009,
    [7.0, 1.0, 6.5],
    66_000,
);
const WOLF: Kind = kind(
    Species::Wolf,
    |seed| Plan::wolf(seed).with_jaws(),
    0.007,
    [15.0, 1.3, 9.5],
    58_000,
);
// The cats open their mouths.
const LYNX: Kind = kind(
    Species::Lynx,
    |seed| Plan::lynx(seed).with_jaws().with_toes(),
    0.007,
    [17.0, 0.79, 8.0],
    54_000,
);
const RACCOON: Kind = kind(
    Species::Raccoon,
    Plan::raccoon,
    0.0045,
    [7.0, 0.55, 3.6],
    24_000,
);

// In the ravine an animal runs about half as fast as the fastest of its kind in
// the open (Garland 1983, J. Zool. 199: elk 72 km/h, coyote 65, red fox 72,
// snowshoe hare 50, red squirrel 15). The mountain lion's 14 m/s is what collars
// on two wild ones gave as they fled hounds through wooded hills, by a line drawn
// from walks and runs of up to 2 m/s; over the ground the fastest of those four
// flights was 5.5 m/s for a minute (Bryce, Wilmers and Williams 2017, PeerJ 5,
// e3701). The lion's and the lynx's walks were filmed (Day and Jayne 2007, J. Exp.
// Biol. 210: 0.75 and 0.79 m/s), and the bobcat has the lynx's. The runs of those
// two, the other walks and all the distances are guesses.
const ELK: Kind = kind(Species::Elk, Plan::elk, 0.010, [14.0, 1.3, 10.0], 40_000);
const ELK_COW: Kind = kind(
    Species::Elk,
    Plan::elk_cow,
    0.010,
    [14.0, 1.25, 10.0],
    40_000,
);
const HARE: Kind = kind(
    Species::Rabbit,
    |seed| Plan::hare(seed, 0.0),
    0.0022,
    [5.0, 0.6, 7.0],
    16_000,
);
const SQUIRREL: Kind = kind(
    Species::Squirrel,
    Plan::squirrel,
    0.0011,
    [4.5, 0.5, 4.0],
    12_000,
);
const COYOTE: Kind = kind(
    Species::Coyote,
    |seed| Plan::coyote(seed).with_jaws(),
    0.005,
    [16.0, 1.2, 9.0],
    52_000,
);
const FOX: Kind = kind(
    Species::Fox,
    |seed| Plan::fox(seed).with_jaws(),
    0.0042,
    [13.0, 0.95, 9.0],
    46_000,
);
const PUMA: Kind = kind(
    Species::Puma,
    |seed| Plan::puma(seed).with_jaws().with_toes(),
    0.007,
    [18.0, 0.75, 7.0],
    56_000,
);
const BOBCAT: Kind = kind(
    Species::Bobcat,
    |seed| Plan::bobcat(seed).with_jaws().with_toes(),
    0.005,
    [16.0, 0.79, 7.5],
    48_000,
);

/// Everybody who lives here, each with the seed of its body.
const ALL: [(Kind, u64); 20] = [
    (DOE, 3),
    (DOE, 11),
    (BUCK, 5),
    (DOE, 27),
    (BEAR, 4),
    (WOLF, 2),
    (WOLF, 9),
    (LYNX, 6),
    (RACCOON, 1),
    (RACCOON, 8),
    (ELK, 2),
    (ELK_COW, 7),
    (HARE, 3),
    (HARE, 8),
    (SQUIRREL, 3),
    (SQUIRREL, 6),
    (COYOTE, 3),
    (FOX, 4),
    (PUMA, 3),
    (BOBCAT, 5),
];

/// How far out the condors circle.
const CIRCLE: [f32; 2] = [23.0, 31.0];

const WEST: f32 = -45.0;
const NORTH: f32 = -58.0;
const WIDE: usize = 90;
const LONG: usize = 116;
/// Heights are kept every half metre, ways every metre.
const FINE: usize = 2;

/// Where hooves can go.
pub(super) struct Ground {
    height: Vec<f32>,
    /// The top of the creek, or nothing.
    water: Vec<f32>,
    /// What a step onto this square metre costs, or none if it is shut.
    cost: Vec<Option<f32>>,
    /// How much stands within a few metres.
    cover: Vec<f32>,
    /// How high ferns and sedges grow on every square metre.
    herbs: Vec<f32>,
}

fn middle(cell: usize) -> Vec2 {
    Vec2::new(
        WEST + (cell % WIDE) as f32 + 0.5,
        NORTH + (cell / WIDE) as f32 + 0.5,
    )
}

pub(super) fn cell(p: Vec2) -> Option<usize> {
    let (x, z) = ((p.x - WEST).floor(), (p.y - NORTH).floor());
    (x >= 0.0 && z >= 0.0 && x < WIDE as f32 && z < LONG as f32)
        .then(|| z as usize * WIDE + x as usize)
}

/// The cells round one, with how far each is.
fn beside(at: usize) -> impl Iterator<Item = (usize, f32)> {
    let (x, z) = ((at % WIDE) as i32, (at / WIDE) as i32);
    (-1..=1)
        .flat_map(|dz| (-1..=1).map(move |dx| (dx, dz)))
        .filter_map(move |(dx, dz): (i32, i32)| {
            let (nx, nz) = (x + dx, z + dz);
            let inside = nx >= 0 && nz >= 0 && nx < WIDE as i32 && nz < LONG as i32;
            (inside && (dx, dz) != (0, 0)).then(|| {
                let far = if dx != 0 && dz != 0 { 1.414 } else { 1.0 };
                (nz as usize * WIDE + nx as usize, far)
            })
        })
}

/// Lays the triangles of a mesh over the fine grid, and calls `put` with each
/// grid point under one and the height there.
fn lay(mesh: &Mesh, which: impl Fn(&Vertex) -> bool, mut put: impl FnMut(usize, f32)) {
    let across = WIDE * FINE + 1;
    let last = Vec2::new((WIDE * FINE) as f32, (LONG * FINE) as f32);
    for t in mesh.indices.chunks_exact(3) {
        let v = [0, 1, 2].map(|k| &mesh.vertices[t[k] as usize]);
        if !v.iter().all(|v| which(v)) {
            continue;
        }
        let p = v.map(|v| Vec3::from(v.position));
        let on = |p: Vec3| Vec2::new((p.x - WEST) * FINE as f32, (p.z - NORTH) * FINE as f32);
        let [a, b, c] = p.map(on);
        let area = (b - a).perp_dot(c - a);
        if area.abs() < 1e-6 {
            continue;
        }
        let low = a.min(b).min(c).ceil().max(Vec2::ZERO);
        let high = a.max(b).max(c).floor().min(last);
        for z in low.y as i32..=high.y as i32 {
            for x in low.x as i32..=high.x as i32 {
                let q = Vec2::new(x as f32, z as f32);
                let u = (q - a).perp_dot(c - a) / area;
                let w = (b - a).perp_dot(q - a) / area;
                if u >= -0.001 && w >= -0.001 && u + w <= 1.001 {
                    let y = p[0].y + (p[1].y - p[0].y) * u + (p[2].y - p[0].y) * w;
                    put(z as usize * across + x as usize, y);
                }
            }
        }
    }
}

impl Ground {
    fn survey(world: &World) -> Self {
        let across = WIDE * FINE + 1;
        let down = LONG * FINE + 1;
        let mut height = vec![0.0; across * down];
        let workers = std::thread::available_parallelism().map_or(4, usize::from);
        std::thread::scope(|scope| {
            for (n, rows) in height
                .chunks_mut(across * down.div_ceil(workers))
                .enumerate()
            {
                scope.spawn(move || {
                    for (i, h) in rows.iter_mut().enumerate() {
                        let i = i + n * across * down.div_ceil(workers);
                        *h = super::road::ground_height(
                            WEST + (i % across) as f32 / FINE as f32,
                            NORTH + (i / across) as f32 / FINE as f32,
                        );
                    }
                });
            }
        });
        // Hooves stand on the ground that is drawn, which is coarser than the
        // measure it was cut from. The bridge, high above it, stays out.
        let mut found = vec![f32::NEG_INFINITY; height.len()];
        lay(
            &world.solid,
            |v| matches!(v.surface, 0 | 5 | 31 | 32 | 60 | 68..=70),
            |i, y| {
                if (y - height[i]).abs() < 0.6 {
                    found[i] = found[i].max(y);
                }
            },
        );
        for (h, f) in height.iter_mut().zip(found) {
            if f.is_finite() {
                *h = f;
            }
        }
        // The creek as it is drawn, without the falls.
        let mut water = vec![f32::NEG_INFINITY; height.len()];
        lay(
            &world.water,
            // Deep enough to be seen, and to drink from.
            |v| v.surface == super::water::SURFACE && v.uv[0] > 0.09,
            |i, y| {
                let z = NORTH + (i / across) as f32 / FINE as f32;
                if (y - river_surface(z)).abs() < 0.5 {
                    water[i] = water[i].max(y);
                }
            },
        );
        let mut ground = Self {
            height,
            water,
            cost: vec![Some(1.0); WIDE * LONG],
            cover: vec![0.0; WIDE * LONG],
            herbs: vec![0.0; WIDE * LONG],
        };
        // How high things stand on every square metre.
        let mut stands = vec![0.0f32; WIDE * LONG];
        let mesh = &world.solid;
        for t in mesh.indices.chunks_exact(3) {
            let v = [0, 1, 2].map(|k| &mesh.vertices[t[k] as usize]);
            if matches!(v[0].surface, 4 | 13 | 16..=18 | 20) {
                let p = Vec3::from(v[0].position);
                let at = Vec2::new(p.x, p.z);
                let up = p.y - ground.at(at);
                if let Some(c) = cell(at).filter(|_| (0.05..1.4).contains(&up)) {
                    ground.herbs[c] = ground.herbs[c].max(up);
                }
            }
            if matches!(
                v[0].surface,
                0 | 4 | 5 | 13 | 16..=18 | 20 | 22 | 24 | 26 | 29 | 31 | 32 | 38 | 39 | 60 | 68..=70
            ) {
                continue;
            }
            let p = v.map(|v| Vec3::from(v.position));
            let long = (p[1] - p[0]).length().max((p[2] - p[0]).length());
            let n = (long / 0.4).ceil().clamp(1.0, 60.0) as usize;
            for i in 0..=n {
                for j in 0..=n - i {
                    let q = p[0]
                        + (p[1] - p[0]) * (i as f32 / n as f32)
                        + (p[2] - p[0]) * (j as f32 / n as f32);
                    let Some(c) = cell(Vec2::new(q.x, q.z)) else {
                        continue;
                    };
                    let up = q.y - ground.at(Vec2::new(q.x, q.z));
                    if up < 2.2 {
                        stands[c] = stands[c].max(up);
                    }
                }
            }
        }
        if let Some(c) = cell(Vec2::new(world.hero.root.x, world.hero.root.z)) {
            stands[c] = 2.0;
        }
        for c in 0..WIDE * LONG {
            let p = middle(c);
            let steep = ground.slope(p);
            let deep = ground.water(p) - ground.at(p);
            let edge = c % WIDE < 2 || c % WIDE > WIDE - 3 || c / WIDE < 2 || c / WIDE > LONG - 3;
            ground.cost[c] = if stands[c] > 0.42 || steep > 0.85 || deep > 0.42 || edge {
                None
            } else {
                Some(
                    1.0 + 4.0 * steep * steep
                        + if stands[c] > 0.07 { 3.0 } else { 0.0 }
                        + if deep > 0.0 { 3.0 } else { 0.0 },
                )
            };
        }
        for c in 0..WIDE * LONG {
            let (x, z) = (c % WIDE, c / WIDE);
            let mut n = 0.0;
            for dz in z.saturating_sub(4)..(z + 5).min(LONG) {
                for dx in x.saturating_sub(4)..(x + 5).min(WIDE) {
                    n += f32::from(u8::from(stands[dz * WIDE + dx] > 0.9));
                }
            }
            ground.cover[c] = n;
        }
        // Nobody squeezes past a trunk.
        let open = ground.cost.clone();
        for (c, cost) in ground.cost.iter_mut().enumerate() {
            if let Some(cost) = cost {
                *cost += beside(c).filter(|&(n, _)| open[n].is_none()).count() as f32 * 0.6;
            }
        }
        ground
    }

    pub(super) fn at(&self, p: Vec2) -> f32 {
        let across = WIDE * FINE + 1;
        let x = ((p.x - WEST) * FINE as f32).clamp(0.0, (WIDE * FINE) as f32 - 0.001);
        let z = ((p.y - NORTH) * FINE as f32).clamp(0.0, (LONG * FINE) as f32 - 0.001);
        let (i, j) = (x as usize, z as usize);
        let (u, v) = (x.fract(), z.fract());
        let h = |i, j| self.height[j * across + i];
        (h(i, j) * (1.0 - u) + h(i + 1, j) * u) * (1.0 - v)
            + (h(i, j + 1) * (1.0 - u) + h(i + 1, j + 1) * u) * v
    }

    /// How high the water stands here, or minus infinity where it is dry.
    pub(super) fn water(&self, p: Vec2) -> f32 {
        let x = ((p.x - WEST) * FINE as f32).clamp(0.0, (WIDE * FINE) as f32 - 0.001);
        let z = ((p.y - NORTH) * FINE as f32).clamp(0.0, (LONG * FINE) as f32 - 0.001);
        // Up to the very edge, which lies between the points of the grid.
        let (across, first) = (WIDE * FINE + 1, z as usize * (WIDE * FINE + 1) + x as usize);
        let top = [first, first + 1, first + across, first + across + 1]
            .map(|i| self.water[i])
            .into_iter()
            .fold(f32::NEG_INFINITY, f32::max);
        if top > self.at(p) + 0.05 {
            top
        } else {
            f32::NEG_INFINITY
        }
    }

    /// Whether one can lie down here without getting wet.
    pub(super) fn dry(&self, p: Vec2) -> bool {
        (0..8).all(|k| {
            let q = p + Vec2::from_angle(k as f32 * TAU / 8.0) * 1.3;
            !self.water(q).is_finite()
        }) && !self.water(p).is_finite()
    }

    /// Whether somebody can set a foot there, if only just.
    fn walks(&self, p: Vec2) -> bool {
        cell(p).is_some_and(|c| self.cost[c].is_some()) && !self.water(p).is_finite()
    }

    pub(super) fn slope(&self, p: Vec2) -> f32 {
        let d = |v: Vec2| (self.at(p + v) - self.at(p - v)) / (2.0 * v.length());
        Vec2::new(d(Vec2::X * 0.6), d(Vec2::Y * 0.6)).length()
    }

    /// The nearest open ground.
    fn open(&self, p: Vec2, fits: impl Fn(usize) -> bool) -> Option<Vec2> {
        (0..WIDE * LONG)
            .filter(|&c| self.cost[c].is_some() && fits(c))
            .map(middle)
            .min_by(|a, b| a.distance_squared(p).total_cmp(&b.distance_squared(p)))
    }

    /// The nearest open ground that `fits`, by where it is.
    pub(super) fn open_at(&self, p: Vec2, fits: impl Fn(Vec2) -> bool) -> Option<Vec2> {
        self.open(p, |c| fits(middle(c)))
    }

    /// Whether nothing stands so far around it.
    fn roomy(&self, p: Vec2, far: f32) -> bool {
        let around = |k: u8| p + Vec2::from_angle(k as f32 * TAU / 8.0) * far;
        (0..8).all(|k| self.straight(p, around(k)))
    }

    /// Whether the straight line is as good as the way round.
    pub(super) fn straight(&self, a: Vec2, b: Vec2) -> bool {
        let n = (a.distance(b) / 0.4).ceil().max(1.0) as usize;
        (0..=n).all(|i| {
            cell(a.lerp(b, i as f32 / n as f32))
                .and_then(|c| self.cost[c])
                .is_some_and(|c| c < 3.4)
        })
    }

    /// The way from here to there, keeping clear of `shy`. Empty if there is none.
    fn way(&self, from: Vec2, to: Vec2, shy: Option<Vec2>) -> Vec<Vec2> {
        let (Some(start), Some(goal)) = (
            self.open(from, |_| true).and_then(cell),
            self.open(to, |_| true).and_then(cell),
        ) else {
            return Vec::new();
        };
        let mut best = vec![(f32::MAX, usize::MAX); WIDE * LONG];
        best[start].0 = 0.0;
        let mut open = BinaryHeap::from([(Reverse(0u32), start)]);
        while let Some((_, c)) = open.pop() {
            if c == goal {
                break;
            }
            for (n, far) in beside(c) {
                let Some(cost) = self.cost[n] else { continue };
                let p = middle(n);
                let fear = shy.map_or(0.0, |s| 14.0 * (1.0 - s.distance(p) / 16.0).max(0.0));
                let all = best[c].0 + far * (cost + fear);
                if all < best[n].0 {
                    best[n] = (all, c);
                    let guess = all + p.distance(middle(goal));
                    open.push((Reverse((guess * 100.0) as u32), n));
                }
            }
        }
        if best[goal].0 == f32::MAX {
            return Vec::new();
        }
        let mut cells = vec![to];
        let mut c = goal;
        while c != start {
            cells.push(middle(c));
            c = best[c].1;
        }
        // Cut the corners that need no keeping, a few metres at a time.
        cells.reverse();
        let mut way = Vec::new();
        let mut at = from;
        let mut i = 0;
        while i < cells.len() {
            let mut k = i;
            while k + 1 < cells.len()
                && at.distance(cells[k + 1]) < 7.0
                && self.straight(at, cells[k + 1])
            {
                k += 1;
            }
            at = cells[k];
            way.push(at);
            i = k + 1;
        }
        way
    }

    /// Everything that can be walked to from the largest open piece of land.
    fn joined(&self) -> Vec<bool> {
        let mut piece = vec![0usize; WIDE * LONG];
        let mut most = (0, 0);
        for c in 0..WIDE * LONG {
            if piece[c] != 0 || self.cost[c].is_none() {
                continue;
            }
            let (name, mut todo, mut size) = (c + 1, vec![c], 0);
            piece[c] = name;
            while let Some(c) = todo.pop() {
                size += 1;
                for (n, _) in beside(c) {
                    if piece[n] == 0 && self.cost[n].is_some() {
                        piece[n] = name;
                        todo.push(n);
                    }
                }
            }
            most = most.max((size, name));
        }
        piece.iter().map(|&p| p == most.1).collect()
    }

    /// Dry ground at the edge of water shallow enough to reach into, and where
    /// the water is.
    fn bank(&self, c: usize) -> Option<Vec2> {
        let p = middle(c);
        if self.water(p) > self.at(p) || self.slope(p) > 0.5 {
            return None;
        }
        (0..16)
            .map(|k| Vec2::from_angle(k as f32 * TAU / 16.0))
            .filter(|&way| {
                let q = p + way * REACH;
                let drop = self.at(p) - self.water(q);
                self.water(q) > self.at(q) + 0.02 && drop < 0.42
            })
            .max_by(|&a, &b| {
                let deep = |w: Vec2| self.water(p + w * 1.4) - self.at(p + w * 1.4);
                deep(a).total_cmp(&deep(b))
            })
    }

    /// Finds the places Eris needs: grass, cover, a high spot and water.
    fn places(&self) -> Vec<(PlaceKind, Vec2)> {
        let joined = self.joined();
        let mut found: Vec<(PlaceKind, Vec2)> = Vec::new();
        for (kind, apart) in [
            (PlaceKind::Waterhole, 0.0),
            (PlaceKind::Waterhole, 22.0),
            (PlaceKind::Meadow, 12.0),
            (PlaceKind::Meadow, 20.0),
            (PlaceKind::Woods, 13.0),
            (PlaceKind::Woods, 16.0),
            (PlaceKind::Ridge, 13.0),
        ] {
            let score = |c: usize| {
                let p = middle(c);
                let near = found
                    .iter()
                    .map(|f| f.1.distance(p))
                    .fold(f32::MAX, f32::min);
                if near < apart || !joined[c] {
                    return f32::MIN;
                }
                // Mostly where people walk, so that they are met.
                let far = (p - Vec2::new(-4.0, 4.0)).length();
                let flat = -30.0 * self.slope(p);
                let open = |r: i32| {
                    (-r..=r)
                        .flat_map(|x| (-r..=r).map(move |z| Vec2::new(x as f32, z as f32)))
                        .filter(|&d| cell(p + d).is_some_and(|c| self.cost[c].is_some()))
                        .count() as f32
                };
                let dry = if self.water(p) > self.at(p) {
                    60.0
                } else {
                    0.0
                };
                match kind {
                    PlaceKind::Waterhole => match self.bank(c) {
                        Some(_) => open(2) - 0.6 * far + flat * 0.3,
                        None => f32::MIN,
                    },
                    PlaceKind::Meadow => open(3) - 0.5 * far + flat - dry - self.cover[c],
                    PlaceKind::Woods => {
                        0.5 * open(3) - 0.35 * far + flat - dry + self.cover[c].min(12.0) * 2.0
                    }
                    _ => 0.5 * open(3) + 2.0 * self.at(p) + flat - dry - 0.3 * far,
                }
            };
            let best = (0..WIDE * LONG)
                .filter(|&c| self.cost[c].is_some())
                .map(|c| (score(c), c))
                .max_by(|a, b| a.0.total_cmp(&b.0));
            if let Some((s, c)) = best
                && s > f32::MIN
            {
                found.push((kind, middle(c)));
            }
        }
        found
    }
}

/// What an animal does where it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Doing {
    Going,
    Fleeing,
    /// After another one, as fast as it can.
    Chasing,
    /// Creeping up on one that does not know it yet.
    Stalking,
    /// Its head down for something to eat.
    Grazing,
    Drinking,
    Resting,
    Standing,
    /// Paws and teeth on its prey.
    Holding,
    /// In the hold of another one, and kicking.
    Held,
    Dead,
}

/// One of the herd by its place, or a bird of the flock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Hunter {
    Beast(usize),
    Bird,
}

/// What a cat has got hold of.
#[derive(Clone, Copy, Debug)]
struct Catch {
    prey: usize,
    kill: Kill,
    /// On which side of it the cat is.
    side: f32,
    /// Seconds since it took hold, and since the other one went down.
    since: f32,
    down: f32,
    /// How often it has pulled at one that stays on its feet.
    pulls: f32,
    /// How many pieces it has torn off.
    had: u32,
    /// The other one will go down: it bolts and whirls with the cat on it, and then
    /// its feet give way.
    goes: bool,
    /// Seconds since it took it by the nape, to drag it to cover.
    hauls: Option<f32>,
}

impl Catch {
    /// Whether it drags it by now. First it takes a good hold.
    fn tows(&self) -> bool {
        self.hauls.is_some_and(|t| t > 1.2)
    }

    /// It stops now and then for a better grip, and to rest. How often is a guess.
    fn rests(&self) -> bool {
        self.hauls.is_some_and(|t| t <= 1.2 || t % 7.0 < 1.2)
    }
}

struct Beast {
    kind: Kind,
    plan: Plan,
    /// Hip height against a deer's, and how far ahead of its middle its lips
    /// come down.
    size: f32,
    reach: f32,
    /// Who is after it.
    hunter: Option<Hunter>,
    /// Whom it stalks, how that goes, and for how long.
    hunt: Option<(usize, Hunt, f32)>,
    /// Where it leaps to, until its forefeet come down there, and on which side of
    /// the other one: 1 its left, -1 its right.
    leaps: Option<(Vec3, f32)>,
    /// What it has caught and still holds or eats.
    catch: Option<Catch>,
    /// Seconds before it takes another order.
    busy: f32,
    id: Id,
    walker: Walker,
    rest: Vec<Vec3>,
    /// What Eris last sent it to do, and where.
    order: (Act, u32),
    way: Vec<Vec2>,
    face: Option<f32>,
    doing: Doing,
    /// Seconds it has been at this, and since something frightened it.
    since: f32,
    calm: f32,
    /// Until when it keeps doing the same small thing, and which.
    beat: (f32, bool),
    dice: u32,
}

impl Beast {
    fn roll(&mut self) -> f32 {
        self.dice = self
            .dice
            .wrapping_mul(1_664_525)
            .wrapping_add(1_013_904_223);
        (self.dice >> 8) as f32 / 16_777_216.0
    }

    /// Neither dead nor after somebody.
    fn free(&self) -> bool {
        !matches!(self.doing, Doing::Dead | Doing::Held)
            && self.hunt.is_none()
            && self.catch.is_none()
    }

    /// Whether it has its head up and could see what is at `p`. All but what lies
    /// right behind it: a guess.
    fn looks(&self, p: Vec2) -> bool {
        let feeds = matches!(self.doing, Doing::Grazing | Doing::Drinking);
        let down = self.doing == Doing::Resting || feeds && self.beat.1 && self.way.is_empty();
        let yaw = self.walker.yaw;
        let ahead = Vec2::new(yaw.sin(), yaw.cos());
        !down && ahead.dot((p - self.at()).normalize_or_zero()) > -0.8
    }

    /// Dies where it is.
    fn fall(&mut self) {
        (self.doing, self.since) = (Doing::Dead, 0.0);
        self.way.clear();
        self.face = None;
    }

    /// What it drags away, if it does.
    fn tows(&self) -> Option<Catch> {
        self.catch
            .filter(|c| c.tows() && self.doing == Doing::Holding)
    }

    /// Knocked over by somebody who comes from there, and dead.
    fn felled(&mut self, from: Vec2) {
        if self.walker.upper().is_none() {
            let from = Vec3::new(from.x, self.walker.at.y, from.y);
            // Hard enough for any of them: a guess.
            self.walker
                .struck(from, 1.2 * (9.81 * self.plan.hip).sqrt());
        }
        self.fall();
    }

    fn at(&self) -> Vec2 {
        Vec2::new(self.walker.at.x, self.walker.at.z)
    }

    /// How it goes over the ground, metres a second.
    fn goes(&self) -> Vec2 {
        self.walker.speed * Vec2::new(self.walker.yaw.sin(), self.walker.yaw.cos())
    }

    /// Where it will be in `t` seconds if it runs on at up to `most`.
    fn soon(&self, t: f32, most: f32) -> Vec2 {
        // It gets up to speed as a frightened one does in `Walker`.
        let short = (most - self.walker.speed).max(0.0);
        let gains = (short / 7.5).min(t);
        let mut far = most * t - short * gains + 0.5 * 7.5 * gains * gains;
        let mut at = self.at();
        for &next in &self.way {
            let step = at.distance(next);
            if step > far {
                return at.lerp(next, far / step);
            }
            (at, far) = (next, far - step);
        }
        at
    }
}

/// How far apart its fangs are, in metres: 45 mm for a mountain lion, and the others by
/// their weight.
fn jaw(plan: &Plan) -> f32 {
    0.045 * (plan.mass / 60.0).cbrt()
}

/// Turns by as much as it takes, no faster than `most`.
fn turn(yaw: f32, to: f32, most: f32) -> f32 {
    let off = (to - yaw + PI).rem_euclid(TAU) - PI;
    (off * 3.0).clamp(-most, most)
}

fn heading(way: Vec2) -> f32 {
    way.x.atan2(way.y)
}

pub(super) struct Wildlife {
    ground: Ground,
    life: Life,
    herd: Vec<Beast>,
    /// Two condors on the air that rises here, and the middle of their circles.
    condors: [Flight; 2],
    aloft: Vec3,
    wings: Vec<Vec3>,
    /// The flowers, and the hummingbirds at them.
    pub(super) blossoms: Blossoms,
    pub(super) flock: Flock,
    pub(super) run: Run,
    /// Their skins, each with its place among the bones already in it. None until
    /// they have grown: see [`Self::arrive`].
    pub(super) meshes: Vec<Pelt>,
    /// Where somebody was bitten.
    pub(super) sores: Sores,
    last_player: Option<Vec2>,
    pace: f32,
    /// How much of Eris's book has been looked at.
    read: usize,
}

impl Wildlife {
    /// Everybody, without skins yet.
    pub(super) fn new(world: &World) -> Result<Self, String> {
        let mut ground = Ground::survey(world);
        let places = ground.places();
        if places.len() < 7 {
            return Err(format!(
                "the ravine has only {} places for animals",
                places.len()
            ));
        }
        let spots: Vec<Spot> = places
            .iter()
            .map(|&(kind, pos)| Spot {
                kind,
                name: match kind {
                    PlaceKind::Waterhole => "the creek",
                    PlaceKind::Meadow => "the clearing",
                    PlaceKind::Woods => "the timber",
                    _ => "the high ground",
                },
                pos,
                size: 4.0,
            })
            .collect();
        let mut life = Life::empty(Land::country("the ravine", &spots), 0x5EED);
        // Nobody lives here who cannot be seen.
        life.rules.closed = true;
        life.advance(6 * HOUR + 1200);
        let hip = Plan::deer(3).hip;
        let mut herd = Vec::new();
        for (i, (kind, seed)) in ALL.into_iter().enumerate() {
            // Does at the creek and in the clearing, the others where they sleep.
            let home = match kind.species {
                Species::Deer => 2 + (i / 3) as u32,
                Species::Wolf => 6,
                Species::Bear | Species::Fox => 5,
                Species::Elk => 3,
                Species::Rabbit => 2 + (i % 2) as u32,
                Species::Squirrel => 4 + (i % 2) as u32,
                Species::Coyote | Species::Puma => 6,
                _ => 4,
            };
            let id = life.animal(kind.species, 0, home);
            // Not all of them are hungry at once.
            let b = &mut life.beings[id as usize];
            b.hunger = 0.35 + 0.1 * (i % 4) as f32;
            b.thirst = 0.94 - 0.2 * (i % 4) as f32;
            if kind.species == Species::Bear {
                b.hunger = 0.75;
            }
            let at = ground
                .open(life.position(id), |c| {
                    herd.iter()
                        .all(|d: &Beast| d.at().distance(middle(c)) > 1.9)
                })
                .ok_or("no open ground for the animals")?;
            let plan = (kind.plan)(seed);
            let size = plan.hip / hip;
            herd.push(Beast {
                kind,
                size,
                reach: REACH * size,
                hunter: None,
                hunt: None,
                leaps: None,
                catch: None,
                busy: 0.0,
                id,
                walker: Walker::new(&plan, Vec3::new(at.x, 0.0, at.y), i as f32 * 1.9),
                plan,
                rest: Vec::new(),
                order: (Act::Idle, home),
                way: Vec::new(),
                face: None,
                doing: Doing::Standing,
                since: 0.0,
                calm: 60.0,
                beat: (0.0, true),
                dice: 977 * (i as u32 + 1),
            });
        }
        // Flowers in the sun beside the clearings, where nobody lies or grazes.
        let mut driven = vec![false; WIDE * LONG];
        let trail = world.mud.iter().flat_map(|m| &m.0.vertices);
        let paved = |v: &&Vertex| matches!(v.surface, 5 | 31 | 32 | 60 | 68..=70);
        for v in world.solid.vertices.iter().filter(paved).chain(trail) {
            if let Some(c) = cell(Vec2::new(v.position[0], v.position[2])) {
                driven[c] = true;
            }
        }
        let mut beds: Vec<Vec2> = Vec::new();
        for (k, (_, pos)) in places
            .iter()
            .filter(|p| p.0 != PlaceKind::Woods)
            .enumerate()
        {
            let wish = *pos + Vec2::from_angle(k as f32 * 2.4) * 5.0;
            let free = |c: usize| {
                let p = middle(c);
                let clear = places.iter().all(|q| q.1.distance(p) > 3.4)
                    && beds.iter().all(|b| b.distance(p) > 6.0)
                    && herd.iter().all(|d: &Beast| d.at().distance(p) > 2.0);
                let grown = (0..8).all(|k| {
                    let q = p + Vec2::from_angle(k as f32 * TAU / 8.0) * 1.5;
                    cell(q).is_some_and(|c| !driven[c])
                });
                clear
                    && grown
                    && !driven[c]
                    && ground.dry(p)
                    && ground.slope(p) < 0.4
                    && ground.cover[c] < 3.0
            };
            beds.extend(ground.open(wish, free));
            if beds.len() == 3 {
                break;
            }
        }
        let blossoms = Blossoms::new(&beds, |p| ground.at(p));
        // And they are walked round.
        for bed in &beds {
            if let Some(c) = cell(*bed) {
                ground.cost[c] = None;
            }
        }
        let bounds = [
            Vec2::new(WEST, NORTH),
            Vec2::new(WEST + WIDE as f32, NORTH + LONG as f32),
        ];
        // Clear of the highest tree.
        let mid = Vec3::new(-4.0, 0.0, 4.0);
        let top = world
            .solid
            .vertices
            .iter()
            .map(|v| Vec3::from(v.position))
            .filter(|p| (p.with_y(0.0) - mid).length() < CIRCLE[1] + 8.0)
            .fold(ground.at(Vec2::new(mid.x, mid.z)), |y, p| y.max(p.y));
        let aloft = mid.with_y(top + 12.0);
        let flock = Flock::new(world, &ground, bounds, aloft, &mut life);
        let run = Run::new(&ground, bounds, |p| {
            (-flock.hidden(p + super::graphics::SUN * 45.0, p)).exp()
        });
        let condors = [0, 1].map(|i| {
            let side = [1.0, -1.0][i] * CIRCLE[i];
            let at = aloft + Vec3::new(side, 5.0 * i as f32, 0.0);
            condor::flight(at, [PI, 0.0][i], 40.0 * i as f32)
        });
        Ok(Self {
            condors,
            aloft,
            wings: Vec::new(),
            blossoms,
            flock,
            run,
            ground,
            life,
            herd,
            meshes: Vec::new(),
            sores: Sores::default(),
            last_player: None,
            pace: 0.0,
            read: 0,
        })
    }

    /// Grows all the bodies, the herd's and one of each other kind, which takes a
    /// while: do it on a thread of its own.
    pub(super) fn grow() -> Result<Vec<Body>, String> {
        let next = std::sync::atomic::AtomicUsize::new(0);
        let done = std::sync::Mutex::new(Vec::new());
        // One core stays free for whoever plays meanwhile.
        let workers = std::thread::available_parallelism().map_or(3, |n| n.get().max(2) - 1);
        std::thread::scope(|s| {
            for _ in 0..workers.min(ALL.len()) {
                s.spawn(|| {
                    while let Some((kind, seed)) =
                        ALL.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
                    {
                        let mut body = (kind.plan)(*seed).grow(kind.cell);
                        if kind.locks > 0 {
                            body = body.furred(kind.locks);
                        }
                        if let Ok(mut done) = done.lock() {
                            done.push(((kind.species as usize, *seed), body));
                        }
                    }
                });
            }
        });
        let mut done = done.into_inner().map_err(|_| "an animal did not grow")?;
        let herd = ALL.iter().map(|(kind, seed)| {
            let of = (kind.species as usize, *seed);
            let i = done.iter().position(|d| d.0 == of);
            i.map(|i| done.swap_remove(i).1)
                .ok_or_else(|| "an animal did not grow".into())
        });
        herd.chain(std::iter::once(Ok(condor::grow())))
            .chain(Blossoms::grow().map(Ok))
            .chain(Flock::grow().into_iter().map(Ok))
            .chain(std::iter::once_with(|| Ok(salmon::grow())))
            .collect()
    }

    /// Gives everybody the body that has grown for them.
    pub(super) fn arrive(&mut self, bodies: &[Body]) {
        let long = |b: &Body| {
            let front = b.vertices.iter().map(|v| v.pos.z);
            front.fold(0.0, f32::max)
        };
        let mut bones = 0;
        self.meshes.clear();
        let deer = bodies.first().map_or(1.0, long);
        for (d, body) in self.herd.iter_mut().zip(bodies) {
            d.rest.clone_from(&body.rest);
            d.reach = REACH * long(body) / deer;
            let mut pelt = skinned(body, bones);
            // The long hairs of a fox and a coyote shade each other. Flat light
            // on them would bleach their red and grey in the sun.
            if matches!(d.kind.species, Species::Fox | Species::Coyote) {
                for v in pelt.mesh.vertices.iter_mut().filter(|v| v.surface == COAT) {
                    v.color = v.color.map(|c| 0.62 * c);
                }
            }
            self.meshes.push(pelt);
            bones += body.rest.len() as u32;
        }
        if let Some(body) = bodies.get(self.herd.len()) {
            self.wings.clone_from(&body.rest);
            for _ in 0..self.condors.len() {
                self.meshes.push(skinned(body, bones));
                bones += body.rest.len() as u32;
            }
        }
        if let [_, bird, monarch, birds @ .., fish] = &bodies[self.herd.len().min(bodies.len())..] {
            let small = self.blossoms.bodies([bird, monarch]);
            let birds = self.flock.bodies(birds);
            for body in small.chain(birds).chain(self.run.bodies(fish)) {
                self.meshes.push(skinned(body, bones));
                bones += body.rest.len() as u32;
            }
        }
    }

    /// Bones of everybody.
    pub(super) fn bones(&self) -> usize {
        self.herd.iter().map(|d| d.rest.len()).sum::<usize>()
            + self.condors.len() * self.wings.len()
            + self.blossoms.bones()
            + self.flock.bones()
            + self.run.bones()
    }

    /// Every bone as a turn and a shift from where it is at rest. After them, for
    /// each animal that walks: its middle, how far it is down, which way it faces and its size,
    /// and its four feet.
    pub(super) fn poses(&self) -> Vec<([f32; 4], [f32; 4])> {
        let touches = self.herd.iter().flat_map(|d| {
            let w = &d.walker;
            let [a, b, c, e] = w.hooves().map(|h| h.extend(0.0).to_array());
            [
                (
                    w.at.extend(w.down()).to_array(),
                    [w.yaw.sin(), w.yaw.cos(), d.size, 0.0],
                ),
                (a, b),
                (c, e),
            ]
        });
        self.herd
            .iter()
            .flat_map(|d| {
                let pose = d.walker.pose();
                // Those who died lying down roll over onto their side.
                let over = if d.doing == Doing::Dead && d.walker.upper().is_none() {
                    ((d.since - 0.8) / 1.4).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let axis = Vec3::new(d.walker.yaw.sin(), 0.0, d.walker.yaw.cos());
                let roll = Quat::from_axis_angle(axis, 1.3 * over * over * (3.0 - 2.0 * over));
                let round = d.walker.at + Vec3::Y * 0.2 * d.size;
                let set = pose
                    .joints
                    .iter()
                    .zip(&d.rest)
                    .map(|(&(turn, start), &rest)| {
                        let turn = (roll * turn).normalize();
                        let start = round + roll * (start - round);
                        (
                            turn.to_array(),
                            (start - turn * rest).extend(0.0).to_array(),
                        )
                    });
                set.collect::<Vec<_>>()
            })
            .chain(self.condors.iter().flat_map(|bird| {
                let joints = bird.pose().joints;
                let set = joints
                    .into_iter()
                    .zip(&self.wings)
                    .map(|((turn, start), &rest)| {
                        (
                            turn.to_array(),
                            (start - turn * rest).extend(0.0).to_array(),
                        )
                    });
                set.collect::<Vec<_>>()
            }))
            .chain(self.blossoms.poses())
            .chain(self.flock.poses())
            .chain(self.run.poses())
            .chain(touches)
            .collect()
    }

    /// The two in the air.
    pub(super) fn condors(&self) -> &[Flight; 2] {
        &self.condors
    }

    /// Where each of the herd is, and what it does.
    pub(super) fn herd(&self) -> impl Iterator<Item = (Vec3, f32, Doing, Species)> {
        self.herd
            .iter()
            .map(|d| (d.walker.at, d.walker.yaw, d.doing, d.kind.species))
    }

    /// Lives on by `dt` seconds, with somebody's eyes at `player`.
    pub(super) fn frame(&mut self, dt: f32, player: Option<Vec3>) {
        let mut left = dt.min(0.25);
        self.life.frame(left * HASTE);
        let here = player.map(|p| Vec2::new(p.x, p.z));
        if let (Some(a), Some(b)) = (self.last_player, here)
            && dt > 0.0
        {
            let speed = (a.distance(b) / dt).min(12.0);
            self.pace += (speed - self.pace) * (1.0 - (-4.0 * dt).exp());
        }
        self.last_player = here;
        self.escapes();
        self.deaths();
        self.newcomers(here);
        self.fears(here);
        self.stalks(left);
        self.chases(left);
        for i in 0..self.herd.len() {
            self.obey(i, here);
        }
        // Whoever is up and about near them, and how close they may come.
        let scares: Vec<(Vec3, f32)> = player
            .map(|p| (p, super::flock::PERSON))
            .into_iter()
            .chain(
                self.herd
                    .iter()
                    .filter(|d| d.doing != Doing::Dead)
                    .map(|d| (d.walker.at, 1.2 + d.size)),
            )
            .collect();
        let meat: Vec<(Id, Vec2)> = self
            .herd
            .iter()
            .filter(|d| d.doing == Doing::Dead)
            .map(|d| (d.id, d.at()))
            .collect();
        while left > 1e-4 {
            let step = left.min(1.0 / 60.0);
            left -= step;
            self.catches(step);
            self.keeps_apart();
            // Whoever is dragged comes after the one that drags it.
            let towed = |d: &Beast| d.tows().map(|c| c.prey);
            let last: Vec<usize> = self.herd.iter().filter_map(towed).collect();
            let first = (0..self.herd.len()).filter(|i| !last.contains(i));
            for i in first.chain(last.iter().copied()) {
                self.step(i, step, player);
                self.comes_along(i);
            }
            self.blossoms.step(step, player);
            self.flock
                .step(step, &mut self.life, &self.ground, &scares, &meat);
            self.run.step(step, &self.ground, &scares);
            for (i, bird) in self.condors.iter_mut().enumerate() {
                let up = Vec3::Y * 5.0 * i as f32;
                bird.step(step, self.aloft + up, CIRCLE[i]);
            }
            self.wounds(step, player);
        }
    }

    /// How much stands between two points, land, trees and animals, for pictures.
    pub(super) fn hides(&self, eye: Vec3, at: Vec3) -> f32 {
        let way = at - eye;
        let near = |d: &&Beast| {
            let mid = d.walker.at + Vec3::Y * 0.7 * d.plan.hip;
            let t = (mid - eye).dot(way) / way.length_squared();
            t < 0.85 && mid.distance(eye + way * t.max(0.0)) < 1.1 * d.plan.hip
        };
        // The land too, down to the feet.
        let land = (1..18).filter(|&n| {
            let p = eye.lerp(at - Vec3::Y * 0.06 * way.length(), n as f32 / 20.0);
            let heap = crate::mud_trail::support_height(Vec2::new(p.x, p.z));
            crate::road::ground_height(p.x, p.z).max(heap.unwrap_or(f32::MIN)) > p.y
        });
        let land = 3.0 * land.count() as f32;
        land + self.flock.hidden(eye, at)
            + self.blossoms.hides(eye, at)
            + 9.0 * self.herd.iter().filter(near).count() as f32
    }

    /// Where the one at `k` has its teeth, and how much of itself, of its prey, of land and
    /// plants stands between them and an eye. For pictures.
    pub(super) fn teeth(&self, k: usize, eye: Vec3) -> (Vec3, f32) {
        let h = &self.herd[k];
        let at = h.walker.bite_at();
        let prey = h.catch.map(|c| &self.herd[c.prey]);
        let bodies: Vec<_> = std::iter::once(h)
            .chain(prey)
            .map(|d| d.walker.trunk_of())
            .collect();
        let long = eye.distance(at);
        let steps = (long / 0.05).ceil() as usize;
        let much = (0..steps)
            .map(|n| eye.lerp(at, n as f32 / steps as f32))
            .filter(|p| p.distance(at) > 0.12);
        let much = much.map(|p| {
            let within = bodies.iter().filter(|t| {
                let line = t.ends[1] - t.ends[0];
                let on =
                    ((p - t.ends[0]).dot(line) / line.length_squared().max(1e-6)).clamp(0.0, 1.0);
                p.distance(t.ends[0] + line * on) < 1.1 * t.thick
            });
            let land = crate::road::ground_height(p.x, p.z) > p.y - 0.03;
            within.count() as f32 + if land { 2.0 } else { 0.0 }
        });
        // Belly and throat are where its back is not.
        let back = prey.map_or(-1.0, |d| {
            d.walker.trunk_of().back.dot((eye - at).normalize_or_zero())
        });
        let hides = 0.25 * much.sum::<f32>() + 9.0 * (back + 0.2).max(0.0);
        (
            at,
            hides + 2.0 * self.flock.hidden(eye, at) + self.blossoms.hides(eye, at),
        )
    }

    /// So many hours on in Eris's book, for pictures.
    pub(super) fn later(&mut self, hours: f32) {
        self.life.advance((hours * HOUR as f32) as _);
        self.read = self.life.book.events.len();
    }

    /// How near the hunter is to the one of that kind that it will get.
    pub(super) fn chased(&self, prey: Species) -> Option<f32> {
        let hunted = |d: &&Beast| d.kind.species == prey && d.hunter.is_some();
        let d = self.herd.iter().find(hunted)?;
        let at = match d.hunter? {
            Hunter::Beast(k) => self.herd[k].walker.at,
            Hunter::Bird => self.flock.hunter_of(d.id)?,
        };
        Some(at.distance(d.walker.at))
    }

    /// The cat of that kind that hunts and the one it hunts, what it does, and how
    /// far through its leap it is.
    pub(super) fn stalker(&self, hunter: Species) -> Option<([usize; 2], Move, Option<f32>)> {
        self.herd.iter().enumerate().find_map(|(k, h)| {
            let (i, hunt, _) = h.hunt.filter(|_| h.kind.species == hunter)?;
            Some(([k, i], hunt.now, h.walker.leaping()))
        })
    }

    /// The cat of that kind that has caught somebody, and whom; since when, since when
    /// that one is down, and whether it eats by now. For pictures.
    pub(super) fn catch(&self, hunter: Species) -> Option<([usize; 2], [f32; 2], bool)> {
        self.herd.iter().enumerate().find_map(|(k, h)| {
            let c = h.catch.filter(|_| h.kind.species == hunter)?;
            let eats = h.doing == Doing::Grazing && h.way.is_empty();
            Some(([k, c.prey], [c.since, c.down], eats))
        })
    }

    /// The trunks and necks that plants have to go round, nearest to `eye` first: two ends and
    /// half how thick it is.
    pub(super) fn bodies(&self, eye: Vec3) -> Vec<(Vec3, Vec3, f32)> {
        let mut near: Vec<_> = self.herd.iter().filter(|h| h.plan.hip > 0.15).collect();
        near.sort_by(|a, b| {
            a.walker
                .at
                .distance(eye)
                .total_cmp(&b.walker.at.distance(eye))
        });
        let near = near
            .into_iter()
            .take(4)
            .filter(|h| h.walker.at.distance(eye) < 40.0);
        near.flat_map(|h| {
            let trunk = h.walker.trunk_of();
            let [hips, neck] = trunk.ends;
            // The head is as far on again as the neck is long, wherever that hangs.
            let throat = h.walker.on(Part::Throat, 0.0);
            [(hips, neck, trunk.thick), (neck, throat, 0.6 * trunk.thick)]
        })
        .collect()
    }

    /// Whether the cat of that kind drags its prey away. For pictures.
    pub(super) fn drags(&self, hunter: Species) -> bool {
        let of = |h: &&Beast| h.kind.species == hunter;
        let mut catches = self.herd.iter().filter(of).filter_map(|h| h.catch);
        catches.any(|c| c.hauls.is_some())
    }

    /// This hunter gets the nearest of that kind, for pictures and tests. Whether it
    /// does is up to Eris otherwise.
    pub(super) fn hunt(&mut self, hunter: Species, prey: Species) -> bool {
        let of = |s: Species| {
            move |d: &&Beast| d.kind.species == s && !matches!(d.doing, Doing::Dead | Doing::Held)
        };
        let beast = self.herd.iter().find(of(hunter)).map(|h| (h.id, h.at()));
        let bird = || self.flock.who(hunter);
        let Some((id, at)) = beast.or_else(bird) else {
            return false;
        };
        let near = |a: &&Beast, b: &&Beast| a.at().distance(at).total_cmp(&b.at().distance(at));
        let Some(deer) = self.herd.iter().filter(of(prey)).min_by(near) else {
            return false;
        };
        let (deer, place) = (deer.id, self.life.beings[deer.id as usize].at);
        let killed = self
            .life
            .note(What::Killed, id, Some(deer), Some(place), 0, 0);
        self.life.die(deer, Some(id), killed);
        true
    }

    /// Whoever has died in Eris's book falls here too: at once, or once the one that
    /// killed it has caught up with it.
    fn deaths(&mut self) {
        for i in 0..self.herd.len() {
            let d = &self.herd[i];
            if d.doing == Doing::Dead || d.hunter.is_some() || self.life.beings[d.id as usize].alive
            {
                continue;
            }
            let killer = self
                .life
                .carcasses
                .iter()
                .find(|c| c.of == d.id)
                .map(|c| self.life.book.events[c.event as usize])
                .filter(|e| e.what == What::Killed)
                .map(|e| e.who);
            let (id, at) = (d.id, d.at());
            if let Some(who) = killer
                && self.flock.after(who, id, at, &self.ground)
            {
                self.herd[i].hunter = Some(Hunter::Bird);
                self.bolt(i, at + Vec2::Y);
                continue;
            }
            let killer = killer.and_then(|who| self.herd.iter().position(|h| h.id == who));
            match killer {
                // First what it is at, and it lets go of one it would not have got.
                Some(k) if matches!(self.herd[k].doing, Doing::Chasing | Doing::Holding) => {}
                Some(k) if self.herd[k].hunt.is_some_and(|(_, h, _)| h.wins()) => {}
                Some(k) if self.herd[k].hunter.is_none() && self.herd[k].doing != Doing::Dead => {
                    if let Some((other, ..)) = self.herd[k].hunt.take() {
                        self.herd[other].hunter = None;
                    }
                    if self.stalk(k, i, true) {
                        continue;
                    }
                    let h = &mut self.herd[k];
                    (h.doing, h.since, h.face) = (Doing::Chasing, 0.0, None);
                    let from = h.at();
                    self.herd[i].hunter = Some(Hunter::Beast(k));
                    self.bolt(i, from);
                }
                _ => self.herd[i].fall(),
            }
        }
    }

    /// The hunts that fail are played out too, where the hunter stalks.
    fn escapes(&mut self) {
        let from = std::mem::replace(&mut self.read, self.life.book.events.len());
        let escaped: Vec<(Id, Id)> = self.life.book.events[from..]
            .iter()
            .filter(|e| e.what == What::Escaped)
            .filter_map(|e| Some((e.who, e.other?)))
            .collect();
        for (prey, hunter) in escaped {
            let who = |id| self.herd.iter().position(|d| d.id == id && d.free());
            if let (Some(i), Some(k)) = (who(prey), who(hunter))
                && self.herd[i].hunter.is_none()
                && self.herd[k].hunter.is_none()
            {
                self.stalk(k, i, false);
            }
        }
    }

    /// The one at `k` goes after the one at `i`, if it is of a kind that stalks.
    fn stalk(&mut self, k: usize, i: usize, won: bool) -> bool {
        let prey = self.herd[i].kind.species;
        let h = &mut self.herd[k];
        let Some(stalk) = Stalk::of(h.kind.species, prey) else {
            return false;
        };
        let dice = h.roll();
        h.hunt = Some((i, Hunt::new(stalk, won, dice), 0.0));
        (h.doing, h.since, h.face) = (Doing::Stalking, 0.0, None);
        h.way.clear();
        self.herd[i].hunter = Some(Hunter::Beast(k));
        true
    }

    /// Cats creep up on others, by what Eris's [`Hunt`] tells them.
    fn stalks(&mut self, dt: f32) {
        for k in 0..self.herd.len() {
            let Some((i, mut hunt, mut long)) = self.herd[k].hunt else {
                continue;
            };
            let (h, d) = (&self.herd[k], &self.herd[i]);
            // Somebody scared it off: it comes back once it has got away.
            if h.doing == Doing::Fleeing && !h.way.is_empty() {
                continue;
            }
            let (at, prey) = (h.at(), d.at());
            let gap = prey.distance(at);
            let runs = d.doing == Doing::Fleeing;
            let sight = Sight {
                gap,
                // So near nothing stands between them, only steep ground or water.
                clear: gap < 0.6 * hunt.stalk.rush || self.ground.straight(at, prey),
                looks: d.looks(at),
                runs,
            };
            long += dt;
            let mut now = hunt.step(dt, h.walker.speed * dt, &sight);
            if hunt.wins() && long > AT_LAST {
                (hunt.now, now) = (Move::Rush, Move::Rush);
            }
            let quick = now == Move::Rush;
            let h = &mut self.herd[k];
            h.hunt = Some((i, hunt, long));
            let doing = if quick {
                Doing::Chasing
            } else {
                Doing::Stalking
            };
            if h.doing != doing {
                (h.doing, h.since) = (doing, 0.0);
            }
            // One that is leapt upon at once never gets up.
            let started = !quick || h.since > STARTLED && !(hunt.wins() && h.leaps.is_some());
            if hunt.known(gap) && !runs && started && now != Move::Quit {
                self.bolt(i, at);
            }
            if now == Move::Quit {
                self.lets_go(k, i);
            } else if !quick {
                self.after(k, prey, dt);
            }
        }
    }

    /// The one at `k` has given up on the one at `i`, and looks after it.
    fn lets_go(&mut self, k: usize, i: usize) {
        let to = self.herd[i].at() - self.herd[k].at();
        let h = &mut self.herd[k];
        (h.hunt, h.leaps) = (None, None);
        h.way.clear();
        (h.doing, h.since, h.busy) = (Doing::Standing, 0.0, 12.0);
        h.face = Some(heading(to));
        self.herd[i].hunter = None;
    }

    /// How fast this one runs at most. One that will be caught is slower than it
    /// should be, and one that was crept up on is off its feet for a moment.
    fn runs(&self, i: usize) -> f32 {
        let run = self.herd[i].kind.run;
        match self.herd[i].hunter {
            None => run,
            Some(Hunter::Bird) => 0.7 * run,
            Some(Hunter::Beast(k)) => match self.herd[k].hunt {
                None => 0.7 * run,
                Some((_, hunt, _)) if hunt.wins() && hunt.now == Move::Rush => {
                    (0.7 * run).min(0.5 * self.herd[k].kind.run)
                }
                Some(_) => run,
            },
        }
    }

    /// A cat that rushes leaps as soon as it can reach the other one: where that
    /// will be, if it gets it, or where it is, and so too short. None if it runs
    /// still, else where its forefeet have just come down, if they have.
    fn leap(&mut self, k: usize, i: usize) -> Option<Option<Vec2>> {
        let (_, hunt, _) = self.herd[k].hunt?;
        if let Some((to, _)) = self.herd[k].leaps {
            let h = &mut self.herd[k];
            let down = h.walker.strikes() || h.walker.leaping().is_none();
            if down && !hunt.wins() {
                h.leaps = None;
            }
            return Some(down.then_some(Vec2::new(to.x, to.z)));
        }
        let (h, d) = (&self.herd[k], &self.herd[i]);
        // One it will not get has seen it first, and runs before it can leap.
        let flees = d.doing == Doing::Fleeing;
        if h.walker.leaping().is_some() || !flees && !hunt.wins() {
            return None;
        }
        let at = d.at();
        let off = Quat::from_rotation_y(-d.walker.yaw) * (h.walker.at - d.walker.at);
        let side = if off.x < 0.0 { -1.0 } else { 1.0 };
        let small = d.plan.hip < 0.6 * h.plan.hip;
        let to = if hunt.wins() {
            // Its paws come down where the other one's shoulders will be by then.
            let (paws, _) = d.walker.held_at(side, h.plan.hip);
            let most = if flees { self.runs(i) } else { d.walker.speed };
            let mut then = paws;
            for _ in 0..4 {
                let on = d.soon(h.walker.reaches_in(then)?, most);
                let lift = self.ground.at(on) - self.ground.at(at);
                let on = Vec3::new(on.x - at.x, lift, on.y - at.y);
                then = paws.map(|p| p + on);
            }
            self.herd[k]
                .walker
                .leap_on(then)
                .then(|| 0.5 * (then[0] + then[1]))
        } else {
            // At its back, or on it where it is small.
            let up = if small { 0.0 } else { 0.6 * d.plan.hip };
            let to = Vec3::new(at.x, self.ground.at(at) + up, at.y);
            self.herd[k].walker.leap(to).then_some(to)
        };
        to.map(|to| {
            self.herd[k].leaps = Some((to, side));
            None
        })
    }

    /// The one at `k` has its paws on the one at `i`.
    fn takes(&mut self, k: usize, i: usize) {
        let (h, d) = (&self.herd[k], &self.herd[i]);
        let Some(kill) = Kill::of(h.kind.species, d.kind.species) else {
            return;
        };
        let off = Quat::from_rotation_y(-d.walker.yaw) * (h.walker.at - d.walker.at);
        let side = h
            .leaps
            .map_or(if off.x < 0.0 { -1.0 } else { 1.0 }, |l| l.1);
        // Both go on together at first, by their weights.
        let share = h.plan.mass / (h.plan.mass + d.plan.mass);
        let hard = share * h.goes().distance(d.goes());
        let by = h.walker.at;
        let d = &mut self.herd[i];
        let goes = d.walker.grabbed(by, hard);
        (d.doing, d.since) = (Doing::Held, 0.0);
        d.way.clear();
        d.face = None;
        let h = &mut self.herd[k];
        (h.hunt, h.leaps) = (None, None);
        h.way.clear();
        (h.doing, h.since, h.face) = (Doing::Holding, 0.0, None);
        h.catch = Some(Catch {
            prey: i,
            kill,
            side,
            since: 0.0,
            down: 0.0,
            pulls: 0.0,
            goes,
            hauls: None,
            had: 0,
        });
    }

    /// Paws and teeth go where the other one is now, all the time: from the leap until
    /// it lies still, and then at the meal.
    fn catches(&mut self, dt: f32) {
        for k in 0..self.herd.len() {
            // Still in the air.
            if let (Some((i, hunt, _)), Some((_, side))) = (self.herd[k].hunt, self.herd[k].leaps)
                && hunt.wins()
            {
                self.grips(k, i, side);
                if self.herd[k].walker.holds() {
                    self.takes(k, i);
                }
            }
            let Some(mut catch) = self.herd[k].catch else {
                continue;
            };
            let i = catch.prey;
            if !matches!(self.herd[k].doing, Doing::Holding | Doing::Grazing) {
                // Something drove it off, or it has had enough.
                self.herd[k].catch = None;
                self.herd[i].hunter = None;
                if self.herd[i].doing == Doing::Held {
                    let from = self.herd[k].at();
                    self.herd[i].felled(from);
                }
                continue;
            }
            if self.herd[k].doing == Doing::Grazing {
                if catch.hauls.is_some() {
                    self.eats(k, i);
                } else if self.herd[i].since > 1.0 && self.herd[i].walker.fallen() > 0.95 {
                    // It lies still, so there is a belly to go to.
                    catch.hauls = Some(0.0);
                    self.herd[k].catch = Some(catch);
                    self.goes_round(k, i);
                }
                continue;
            }
            catch.since += dt;
            // The heavier the cat beside the other one, the sooner it is down.
            let m = [k, i].map(|n| self.herd[n].plan.mass);
            let share = m[0] / (m[0] + m[1]);
            // Out of the creek first, if that does not take too long, and away from the
            // bank and the boulders: it runs on for a second before it falls.
            let d = &self.herd[i];
            let there = d.at() + d.goes();
            let room = |p: Vec2| self.ground.dry(p) && self.ground.roomy(p, 1.3 * d.plan.hip);
            let tight = catch.since < 12.0 && !(room(d.at()) && room(there));
            let (by, d) = (self.herd[k].walker.at, &mut self.herd[i]);
            if d.walker.fallen() > 0.6 {
                // Now the cat changes to the throat, and the kicking starts to run out.
                catch.down += dt;
            } else if !catch.goes
                && d.walker.upper().is_none()
                && catch.since > PULLS * (1.0 - share) * (catch.pulls + 1.0)
                && !tight
            {
                // It hangs on and pulls until the other one's legs give.
                catch.pulls += 1.0;
                let hard = (0.5 * share + 0.10 * catch.pulls) * (9.81 * d.plan.hip).sqrt();
                catch.goes = d.walker.grabbed(by, hard);
            }
            self.herd[k].catch = Some(catch);
            let held = catch.kill.at(catch.down);
            match held {
                Held::Fights(much) => self.herd[i].walker.fights(much),
                Held::Limp | Held::Breath => {
                    let d = &mut self.herd[i];
                    d.walker.fights(0.0);
                    if d.doing == Doing::Held {
                        d.fall();
                        // It has done all its kicking.
                        (d.hunter, d.since) = (None, 3.0);
                    }
                }
                Held::Over => {
                    self.hauls(k, i, dt);
                    continue;
                }
            }
            if held != Held::Breath {
                self.grips(k, i, catch.side);
            }
        }
    }

    /// Skin breaks and flesh comes off where a cat has its teeth.
    fn wounds(&mut self, dt: f32, player: Option<Vec3>) {
        if self.meshes.is_empty() {
            return;
        }
        // What nobody sees is not worked out: it takes as long as all the rest of them.
        let film = self.sores.film;
        let seen = |h: &Beast| {
            film.map_or(
                player.is_some_and(|p| p.distance(h.walker.at) < BLOOD),
                |f| f == h.kind.species,
            )
        };
        for (k, h) in self.herd.iter().enumerate() {
            let Some(catch) = h.catch.filter(|_| seen(h)) else {
                continue;
            };
            let d = &self.herd[catch.prey];
            let Some(pelt) = self.meshes.get(catch.prey) else {
                continue;
            };
            let part = if catch.hauls.is_some() {
                Part::Belly
            } else {
                Part::Throat
            };
            let at = if part == Part::Belly {
                self.meal(k, catch.prey).0
            } else {
                d.walker.held_at(catch.side, h.plan.hip).1
            };
            // Before it lies its throat is not where it will be bitten.
            if part == Part::Belly || catch.down > 0.3 {
                self.sores.ready(
                    (catch.prey, d.id),
                    part,
                    &d.plan,
                    d.walker.pose(),
                    pelt,
                    at,
                    jaw(&h.plan),
                );
            }
        }
        let herd = &self.herd;
        let near =
            |d: &Beast| film.is_some() || player.is_some_and(|p| p.distance(d.walker.at) < BLOOD);
        let pose = |i: usize, id: Id| {
            herd.get(i)
                .filter(|d| d.id == id)
                .map(|d| (d.walker.pose(), near(d)))
        };
        let teeth = |i: usize, part: Part| {
            let none = (Does::Nothing, (Vec3::ZERO, Quat::IDENTITY));
            let Some((h, catch)) = herd
                .iter()
                .find_map(|h| Some((h, h.catch.filter(|c| c.prey == i)?)))
            else {
                return none;
            };
            let head = h.walker.pose().joints[foreplay_fauna::bone::HEAD].0;
            let at = h.walker.bite_at();
            let does = match (part, catch.hauls) {
                (Part::Throat, None) if h.doing == Doing::Holding => {
                    let held = herd[i].walker.held_at(catch.side, h.plan.hip).1;
                    if held.distance(at) < 0.8 * jaw(&h.plan) {
                        Does::Holds
                    } else {
                        return none;
                    }
                }
                (Part::Belly, Some(_)) if h.walker.pulls().is_some() => Does::Tears,
                _ => return none,
            };
            (does, (at, head))
        };
        self.sores.step(dt, pose, teeth);
        for h in &mut self.herd {
            if let Some(catch) = &mut h.catch
                && self.sores.gave(catch.prey, Part::Belly)
            {
                catch.had += 1;
                h.walker.gives();
            }
        }
    }

    /// Where the one at `k` next bites into the belly of the one at `i`, and which way it
    /// pulls: each time a little further on, and deeper.
    fn meal(&self, k: usize, i: usize) -> (Vec3, Vec3) {
        let (h, d) = (&self.herd[k], &self.herd[i]);
        let trunk = d.walker.trunk_of();
        let had = h.catch.map_or(0, |c| c.had);
        let (along, turn) = (
            (trunk.ends[1] - trunk.ends[0]).normalize_or(Vec3::Z),
            2.4 * had as f32,
        );
        let round = 0.35 * jaw(&h.plan) * (had as f32).sqrt().min(3.0);
        let deep = 0.22 * jaw(&h.plan) * had.min(8) as f32;
        let at = d.walker.on(Part::Belly, d.walker.upper().unwrap_or(1.0));
        let at = at + (along * turn.cos() + Vec3::Y * turn.sin()) * round + trunk.back * deep;
        let back = Vec3::new(h.walker.yaw.sin(), 0.0, h.walker.yaw.cos());
        (at, Vec3::Y * 1.2 - back)
    }

    /// Neither a cat nor its prey is in the other one, from the leap to the meal.
    fn keeps_apart(&mut self) {
        for k in 0..self.herd.len() {
            let h = &self.herd[k];
            let leaps = h.leaps.and(h.hunt).map(|(i, ..)| i);
            let Some(i) = h.catch.map(|c| c.prey).or(leaps) else {
                continue;
            };
            let (at, one, two) = (
                h.walker.at,
                h.walker.trunk_of(),
                self.herd[i].walker.trunk_of(),
            );
            self.herd[k].walker.beside(two);
            let d = &mut self.herd[i];
            d.walker.beside(one);
            if d.doing == Doing::Held {
                d.walker.held_from(at);
            }
        }
    }

    /// The one at `k` is told where the one at `i` is to be held.
    fn grips(&mut self, k: usize, i: usize, side: f32) {
        let d = &self.herd[i];
        let (paws, bite) = d.walker.held_at(side, self.herd[k].plan.hip);
        self.herd[k].walker.hold(paws, bite);
    }

    /// It takes its prey by the nape and drags it to cover, and eats there.
    fn hauls(&mut self, k: usize, i: usize, dt: f32) {
        let Some(mut catch) = self.herd[k].catch else {
            return;
        };
        if catch.hauls.is_none() {
            self.herd[k].way = self.to_cover(k, i);
        }
        let time = catch.hauls.unwrap_or(0.0) + dt;
        catch.hauls = Some(time);
        // Where it can't get there in a minute it stays.
        if self.herd[k].way.is_empty() || time > 60.0 {
            self.goes_round(k, i);
            return;
        }
        self.herd[k].catch = Some(catch);
        let d = &mut self.herd[i];
        // The dead don't lie still while they are dragged.
        d.since = d.since.min(3.0);
        let up = d.walker.upper().unwrap_or(1.0);
        let [neck, shoulder, nape] =
            [Part::Neck, Part::Shoulder, Part::Nape].map(|p| d.walker.on(p, up));
        let w = &mut self.herd[k].walker;
        if catch.tows() {
            w.drags(nape);
        } else {
            w.hold([neck, shoulder], nape);
        }
    }

    /// The prey of the one at `k` comes along with its mouth.
    fn comes_along(&mut self, k: usize) {
        let Some(catch) = self.herd[k].tows() else {
            return;
        };
        let w = &self.herd[k].walker;
        let (mouth, trunk) = (w.bite_at(), w.trunk_of());
        let w = &mut self.herd[catch.prey].walker;
        let nape = w.on(Part::Nape, w.upper().unwrap_or(1.0));
        w.dragged(nape, mouth, trunk);
    }

    /// The way to where a cat takes its prey: downhill and under trees. Real mountain
    /// lions take a grown deer 40 to 150 yards, and eat an elk where it fell (Mountain
    /// Lion Foundation). The ravine has no room for more than a part of that.
    fn to_cover(&self, k: usize, i: usize) -> Vec<Vec2> {
        let (h, d) = (&self.herd[k], &self.herd[i]);
        if d.plan.mass > 2.2 * h.plan.mass {
            return Vec::new();
        }
        let (at, ground) = (d.at(), &self.ground);
        let others = |p: Vec2| {
            let mut all = self.herd.iter().enumerate();
            all.all(|(n, o)| n == k || n == i || o.at().distance(p) > 3.0)
        };
        let worth = |p: Vec2| {
            let cover = cell(p).map_or(0.0, |c| ground.cover[c].min(12.0));
            let room = if ground.roomy(p, 1.3) { 3.0 } else { 0.0 };
            // It goes on the way it faces: turning round with it is the hardest.
            let ahead =
                Vec2::new(h.walker.yaw.sin(), h.walker.yaw.cos()).dot((p - at).normalize_or_zero());
            // Under trees, but not on top of ferns and sedges.
            let round = (0..9).map(|n| p + Vec2::new((n % 3) as f32 - 1.0, (n / 3) as f32 - 1.0));
            let herbs = round.filter_map(cell).map(|c| ground.herbs[c]).sum::<f32>() / 9.0;
            0.5 * cover - 14.0 * herbs + room + ground.at(at) - ground.at(p) + 6.0 * ahead
        };
        let mut all: Vec<Vec2> = (0..WIDE * LONG)
            .filter(|&c| ground.cost[c].is_some())
            .map(middle)
            .filter(|p| (7.0..15.0).contains(&p.distance(at)))
            .filter(|&p| ground.dry(p) && ground.slope(p) < 0.4 && others(p))
            .collect();
        all.sort_by(|a, b| worth(*b).total_cmp(&worth(*a)));
        let long = |w: &[Vec2]| w.windows(2).map(|w| w[0].distance(w[1])).sum::<f32>();
        let mut ways = all.into_iter().take(60).map(|to| ground.way(at, to, None));
        ways.find(|w| !w.is_empty() && long(w) < 25.0)
            .unwrap_or_default()
    }

    /// The way from where it held the other one round to the belly.
    fn goes_round(&mut self, k: usize, i: usize) {
        let flat = |p: Vec3| Vec2::new(p.x, p.z);
        let (h, d) = (&self.herd[k], &self.herd[i]);
        let (at, hip, long) = (h.at(), h.plan.hip, d.plan.hip);
        let up = d.walker.upper().unwrap_or(1.0);
        let trunk = d.walker.trunk_of();
        let belly = flat(d.walker.on(Part::Belly, up));
        // Away from its back, where its legs are.
        let along = flat(trunk.ends[1] - trunk.ends[0]).normalize_or(Vec2::Y);
        let mut out = along.perp();
        if out.dot(flat(trunk.back)) > 0.0 {
            out = -out;
        }
        let stands = belly + out * MOUTH * hip;
        let mut way = Vec::new();
        if long > 0.5 * hip {
            let before = belly + out * (1.3 * long + 0.8 * hip);
            if (at - belly).dot(out) < 0.8 * long {
                // Round its hind end, clear of the hooves.
                let end = flat(trunk.ends[0]) - along * (0.5 * long + 0.7 * hip);
                way.push(end - out * 0.3 * long);
                way.push(end + out * (1.3 * long + 0.6 * hip));
            }
            way.push(before);
        }
        way.push(stands);
        let h = &mut self.herd[k];
        (h.doing, h.since, h.busy) = (Doing::Grazing, 0.0, 75.0);
        (h.way, h.face, h.beat) = (way, Some(heading(-out)), (0.0, true));
    }

    /// The one at `k` will eat from the one at `i`, which it ran down or found. No two at once.
    fn dines(&mut self, k: usize, i: usize) {
        if self
            .herd
            .iter()
            .any(|h| h.catch.is_some_and(|c| c.prey == i))
        {
            return;
        }
        let kill = Kill {
            bite: Bite::Throat,
            fights: 0.0,
            still: 0.0,
            breath: 0.0,
        };
        self.herd[k].catch = Some(Catch {
            prey: i,
            kill,
            side: 1.0,
            since: 0.0,
            down: 0.0,
            pulls: 0.0,
            goes: true,
            hauls: None,
            had: 0,
        });
    }

    /// The one at `k` eats from the one at `i`, once it stands there.
    fn eats(&mut self, k: usize, i: usize) {
        let (at, way) = self.meal(k, i);
        let h = &mut self.herd[k];
        let faces = h.face.is_none_or(|to| (to - h.walker.yaw).cos() > 0.97);
        if h.way.is_empty() && faces {
            // It tears at it, and then it chews for a while.
            if h.since % 11.0 < 6.5 {
                h.walker.tears(at, way);
            } else {
                h.walker.feeds(at);
            }
        }
    }

    /// The one at `k` heads for `prey`, round what stands in between.
    fn after(&mut self, k: usize, prey: Vec2, dt: f32) {
        let at = self.herd[k].at();
        let straight = self.ground.straight(at, prey);
        let h = &mut self.herd[k];
        h.busy -= dt;
        if straight {
            h.way = vec![prey];
        } else if h.busy <= 0.0 || h.way.is_empty() {
            h.busy = 0.6;
            h.way = self.ground.way(at, prey, None);
        }
    }

    /// Hunters close in on what they will get.
    fn chases(&mut self, dt: f32) {
        for i in 0..self.herd.len() {
            let k = match self.herd[i].hunter {
                Some(Hunter::Beast(k)) => k,
                Some(Hunter::Bird) => {
                    let d = &self.herd[i];
                    let (id, at) = (d.id, d.at());
                    if self.flock.closes(id, at, &self.ground) {
                        self.herd[i].hunter = None;
                        // From behind, where the bird came from.
                        let from = at - self.herd[i].goes().normalize_or(Vec2::Y);
                        self.herd[i].felled(from);
                    } else if d.way.is_empty() {
                        let from = self.flock.hunter_of(id).map_or(at, |p| Vec2::new(p.x, p.z));
                        self.bolt(i, from);
                    }
                    continue;
                }
                None => continue,
            };
            if self.herd[k].doing != Doing::Chasing {
                // It creeps still.
                continue;
            }
            let wins = self.herd[k].hunt.is_none_or(|(_, h, _)| h.wins());
            let struck = match self.leap(k, i) {
                Some(None) => continue,
                Some(at) => at,
                None => None,
            };
            if !wins {
                // It came down where the other one was. That is all a bobcat tries.
                if struck.is_some() && self.herd[k].kind.species == Species::Bobcat {
                    self.lets_go(k, i);
                } else {
                    self.after(k, self.herd[i].at(), dt);
                }
                continue;
            }
            if struck.is_some() {
                self.herd[k].leaps = None;
            }
            let (prey, at) = (self.herd[i].at(), self.herd[k].at());
            let near = 0.7 + 0.6 * self.herd[k].size;
            let late = self.herd[k].since > 40.0;
            if prey.distance(struck.unwrap_or(at)) < near || late {
                if self.herd[k].hunt.is_some() && !late {
                    self.takes(k, i);
                    continue;
                }
                self.herd[i].hunter = None;
                self.herd[i].felled(at);
                let h = &mut self.herd[k];
                (h.hunt, h.leaps) = (None, None);
                h.way = if late { vec![prey] } else { Vec::new() };
                (h.doing, h.since, h.busy) = (Doing::Grazing, 0.0, 75.0);
                (h.face, h.beat) = (Some(heading(prey - at)), (0.0, true));
                if !late {
                    self.dines(k, i);
                }
                continue;
            }
            // One that was stalked is told by the hunt when to run.
            if self.herd[i].way.is_empty()
                && (self.herd[k].hunt.is_none() || self.herd[i].doing == Doing::Fleeing)
            {
                self.bolt(i, at);
            }
            self.after(k, prey, dt);
        }
    }

    /// Where one has died and nothing is left of it, another of its kind comes in
    /// from far off, once nobody is there to see it appear.
    fn newcomers(&mut self, player: Option<Vec2>) {
        for i in 0..self.herd.len() {
            let d = &self.herd[i];
            // Eris's days are short: somebody may still be at its meal.
            let eaten = |h: &Beast| h.catch.is_some_and(|c| c.prey == i);
            let gone = d.doing == Doing::Dead
                && !self.herd.iter().any(eaten)
                && !self.life.carcasses.iter().any(|c| c.of == d.id)
                && player.is_none_or(|p| p.distance(d.at()) > SEES);
            if !gone {
                continue;
            }
            let from = player.unwrap_or(d.at());
            let joined = self.ground.joined();
            let edge = (0..WIDE * LONG)
                .filter(|&c| joined[c])
                .map(middle)
                .max_by(|a, b| {
                    a.distance_squared(from)
                        .total_cmp(&b.distance_squared(from))
                });
            let Some(at) = edge.filter(|e| e.distance(from) > SEES) else {
                continue;
            };
            // One that fell before its first order has no place yet.
            let places = self.life.land.places.len() as u32;
            let home = if d.order.1 < places { d.order.1 } else { 0 };
            let id = self.life.animal(d.kind.species, 0, home);
            let d = &mut self.herd[i];
            d.id = id;
            d.walker = Walker::new(&d.plan, Vec3::new(at.x, 0.0, at.y), 0.0);
            (d.doing, d.since, d.calm) = (Doing::Standing, 0.0, 60.0);
            // It walks to where Eris has it already.
            d.order = (Act::Idle, u32::MAX);
        }
    }

    /// Runs from `from` to wherever that is best done.
    fn bolt(&mut self, i: usize, from: Vec2) {
        let (id, at) = (self.herd[i].id, self.herd[i].at());
        let mut place = self.bound(id).1;
        let pos = |p: u32| self.life.land.places[p as usize].pos;
        // Not past whoever frightened it.
        let away = |p: u32| {
            let to = pos(p);
            to.distance(from) - 0.4 * to.distance(at)
                + 9.0
                    * (to - at)
                        .normalize_or_zero()
                        .dot((at - from).normalize_or_zero())
        };
        if pos(place).distance(from) < 20.0 {
            place = (0..self.life.land.places.len() as u32)
                .max_by(|&a, &b| away(a).total_cmp(&away(b)))
                .unwrap_or(place);
        }
        let to = self.stand(i, place, false);
        let way = self.ground.way(at, to, Some(from));
        let order = self.bound(id);
        let d = &mut self.herd[i];
        (d.way, d.order, d.face, d.busy) = (way, order, None, 0.0);
        (d.doing, d.since, d.calm) = (Doing::Fleeing, 0.0, 0.0);
    }

    /// Who comes too close to this one, a person or somebody who hunts its kind.
    fn threat(&self, i: usize, player: Option<Vec2>) -> Option<Vec2> {
        let d = &self.herd[i];
        let at = d.at();
        player
            .filter(|p| p.distance(at) < d.kind.shy + 1.1 * self.pace)
            .or_else(|| {
                let (eats, eaten) = (|s: Species| s.nature().prey, d.kind.species);
                let hunts = |h: &&Beast| {
                    let after = matches!(h.doing, Doing::Chasing | Doing::Holding)
                        || h.doing == Doing::Going && h.order.0 == Act::Hunt;
                    // A kill close by frightens everyone who is somebody's prey and
                    // hunts nobody, not only this hunter's own, and every smaller hunter.
                    let small = d.doing != Doing::Holding && d.plan.mass < 0.7 * h.plan.mass;
                    let kills = h.doing == Doing::Holding && (eats(eaten).is_empty() || small);
                    after
                        && (kills || eats(h.kind.species).iter().any(|p| p.0 == eaten))
                        && h.at().distance(at) < HUNTED
                };
                self.herd.iter().find(hunts).map(Beast::at)
            })
    }

    /// Whoever is frightened runs, and takes its own kind nearby along.
    fn fears(&mut self, player: Option<Vec2>) {
        // One that is stalked does not know it, and has eyes for the others.
        let creeps = |h: Option<Hunter>| match h {
            // Nor does one that is leapt upon where it stands.
            Some(Hunter::Beast(k)) => {
                let h = &self.herd[k];
                h.hunt
                    .is_some_and(|(_, hunt, _)| !hunt.wins() || h.leaps.is_none())
            }
            Some(Hunter::Bird) => false,
            None => true,
        };
        let known: Vec<bool> = self.herd.iter().map(|d| !creeps(d.hunter)).collect();
        let calm = |i: usize, d: &Beast| {
            !known[i] && !matches!(d.doing, Doing::Fleeing | Doing::Chasing | Doing::Dead)
        };
        let bolts: Vec<(Species, Vec2, Vec2)> = (0..self.herd.len())
            .filter(|&i| calm(i, &self.herd[i]))
            .filter_map(|i| {
                let d = &self.herd[i];
                Some((d.kind.species, d.at(), self.threat(i, player)?))
            })
            .collect();
        for i in 0..self.herd.len() {
            let d = &self.herd[i];
            let at = d.at();
            let with = bolts
                .iter()
                .find(|b| b.0 == d.kind.species && b.1.distance(at) < 14.0);
            if let Some(&(_, _, from)) = with.filter(|_| calm(i, d)) {
                self.life.scare(d.id);
                self.bolt(i, from);
            }
        }
    }

    /// What Eris wants it to do, and where.
    fn bound(&self, id: Id) -> (Act, u32) {
        let b = &self.life.beings[id as usize];
        b.trip
            .as_ref()
            .map_or((b.act, b.at), |t| (t.plan.act, t.plan.place))
    }

    /// Its own spot in a place, apart from the others.
    fn stand(&self, i: usize, place: u32, lies: bool) -> Vec2 {
        let p = &self.life.land.places[place as usize];
        let turned = Vec2::from_angle(i as f32 * 2.399 + place as f32);
        let wish = p.pos + turned * (1.2 + 0.9 * (i % 4) as f32);
        let mine = self.herd[i].kind.species;
        let free = |c: usize| {
            let q = middle(c);
            // Nobody settles down beside one that hunts it.
            let taken = self.herd.iter().enumerate().any(|(k, d)| {
                let eats = |a: Species, b: Species| a.nature().prey.iter().any(|p| p.0 == b);
                let (a, b) = (mine, d.kind.species);
                let apart = if eats(a, b) || eats(b, a) { 6.5 } else { 1.9 };
                k != i
                    && d.doing != Doing::Dead
                    && d.way.last().map_or(d.at(), |w| *w).distance(q) < apart
            });
            !taken
                && if lies {
                    self.ground.dry(q)
                } else {
                    p.kind != PlaceKind::Waterhole || self.ground.bank(c).is_some()
                }
        };
        self.ground.open(wish, free).unwrap_or(p.pos)
    }

    /// Takes a new order from Eris once the last thing is done.
    fn obey(&mut self, i: usize, player: Option<Vec2>) {
        let d = &self.herd[i];
        let order = self.bound(d.id);
        let busy = match d.doing {
            Doing::Going | Doing::Chasing | Doing::Stalking => true,
            Doing::Holding | Doing::Held | Doing::Dead => true,
            Doing::Fleeing => !d.way.is_empty(),
            Doing::Standing => d.since < 3.0,
            _ => d.since < 22.0,
        };
        let busy = busy || d.hunter.is_some() || d.hunt.is_some() || d.busy > 0.0;
        if busy || (order == d.order && d.doing != Doing::Fleeing && d.doing != Doing::Standing) {
            return;
        }
        let at = d.at();
        // It has come all this way for a drink, and gets it, also if Eris is done.
        if d.doing == Doing::Standing
            && d.busy <= 0.0
            && matches!(d.order.0, Act::Drink | Act::Catch)
            && let Some(way) = cell(at).and_then(|c| self.ground.bank(c))
        {
            let d = &mut self.herd[i];
            (d.doing, d.since, d.beat) = (Doing::Drinking, 0.0, (0.0, true));
            d.face = Some(heading(way));
            return;
        }
        // What lies dead somewhere is eaten there.
        if let Act::Carcass(c) = order.0
            && let Some(c) = self.life.carcasses.get(c as usize)
            && self.life.beings[d.id as usize].trip.is_none()
            && let Some(m) = self
                .herd
                .iter()
                .position(|m| m.id == c.of && m.doing == Doing::Dead)
        {
            let meat = &self.herd[m];
            let (lies, near) = (meat.at(), 0.6 + 0.8 * d.size);
            let down = meat.walker.upper().is_some();
            if at.distance(lies) > near + 0.8 {
                let beside = lies + (at - lies).normalize_or(Vec2::X) * near;
                let way = self.ground.way(at, beside, player);
                let d = &mut self.herd[i];
                (d.doing, d.since, d.order, d.way, d.face) = (Doing::Going, 0.0, order, way, None);
            } else {
                let d = &mut self.herd[i];
                (d.doing, d.since, d.order) = (Doing::Grazing, 0.0, order);
                (d.busy, d.beat, d.face) = (20.0, (0.0, true), Some(heading(lies - at)));
                if down {
                    self.dines(i, m);
                }
            }
            return;
        }
        let place = &self.life.land.places[order.1 as usize];
        let far = at.distance(place.pos);
        let lies = order.0 == Act::Rest;
        // It drinks at the edge, and lies down where it is dry.
        let wrong = match order.0 {
            Act::Rest => !self.ground.dry(at),
            Act::Drink | Act::Catch => cell(at).and_then(|c| self.ground.bank(c)).is_none(),
            _ => false,
        };
        if order.1 != d.order.1 || far > 14.0 || wrong {
            let to = self.stand(i, order.1, lies);
            // It does not walk up to somebody.
            if player.is_some_and(|p| p.distance(to) < 15.0) {
                self.herd[i].doing = Doing::Standing;
                self.herd[i].since = 0.0;
                return;
            }
            let way = self.ground.way(at, to, player);
            let d = &mut self.herd[i];
            (d.doing, d.since, d.order, d.way, d.face) = (Doing::Going, 0.0, order, way, None);
            return;
        }
        let bank = cell(at).and_then(|c| self.ground.bank(c));
        let still = matches!(
            d.kind.species,
            Species::Wolf | Species::Lynx | Species::Fox | Species::Coyote | Species::Bobcat
        );
        let d = &mut self.herd[i];
        let doing = match order.0 {
            Act::Drink | Act::Catch if bank.is_some() => Doing::Drinking,
            // Those who hunt mice listen for them, with their heads up.
            Act::Mouse if still => Doing::Standing,
            Act::Graze | Act::Forage | Act::Mouse | Act::Nose => Doing::Grazing,
            Act::Rest if d.calm > 14.0 => Doing::Resting,
            _ => Doing::Standing,
        };
        if doing != d.doing || order != d.order {
            (d.doing, d.since, d.beat) = (doing, 0.0, (0.0, true));
        }
        d.order = order;
        d.face = bank.filter(|_| doing == Doing::Drinking).map(heading);
    }

    fn step(&mut self, i: usize, dt: f32, player: Option<Vec3>) {
        let others: Vec<Vec2> = (0..self.herd.len())
            .filter(|&k| k != i && self.herd[i].catch.is_none_or(|c| c.prey != k))
            .map(|k| self.herd[k].at())
            .collect();
        // Whom it stalks, a little under its back; and whether it will be caught.
        let prey = self.herd[i].hunt.map_or(Vec3::ZERO, |(p, ..)| {
            let p = &self.herd[p];
            p.walker.at + Vec3::Y * 0.9 * p.plan.hip
        });
        let run = self.runs(i);
        let ground = &self.ground;
        let d = &mut self.herd[i];
        d.since += dt;
        d.calm += dt;
        if !matches!(d.doing, Doing::Chasing | Doing::Stalking) {
            d.busy -= dt;
        }
        // The dead lie still once they are down.
        if d.doing == Doing::Dead && d.since > 4.0 {
            return;
        }
        let at = d.at();
        let yaw = d.walker.yaw;
        let ahead = Vec2::new(yaw.sin(), yaw.cos());
        let mut want = Intent::STAND;
        want.alarm = (1.0 - (d.calm - 4.0) / 9.0).clamp(0.0, 1.0);
        if d.hunt.is_some() && d.doing == Doing::Chasing {
            // It starts with all it has.
            want.alarm = 1.0;
        }
        let chases = d.doing == Doing::Chasing;
        let runs = d.doing == Doing::Fleeing || chases;
        let stalks = d.hunt.filter(|_| d.doing == Doing::Stalking);
        while d.way.first().is_some_and(|w| {
            let last = d.catch.is_some() && d.doing == Doing::Grazing && d.way.len() == 1;
            w.distance(at)
                < match (runs, last) {
                    (true, _) => 1.3,
                    // To its meal it goes as near as it must.
                    (_, true) => 0.10,
                    // With a load it cannot turn round for a place that it went past.
                    _ if d.doing == Doing::Holding => {
                        if (w - at).dot(ahead) < 0.0 {
                            3.5
                        } else {
                            1.1
                        }
                    }
                    _ => 0.45,
                }
        }) {
            d.way.remove(0);
        }
        let seen = player.filter(|p| p.distance(d.walker.at) < SEES);
        if let Some(&next) = d.way.first() {
            let most = if runs { 3.2 } else { 1.5 };
            let mut to = next - at;
            // Round each other, not through.
            for o in &others {
                let off = at - *o;
                if off.length() < 1.5 && off.dot(ahead) < 0.2 {
                    to += off.perp().normalize_or_zero() * 0.8 + off * 0.4;
                }
            }
            let to = heading(to);
            want.turn = turn(yaw, to, most);
            let on = (to - yaw).cos().max(0.0);
            let far: f32 =
                at.distance(next) + d.way.windows(2).map(|w| w[0].distance(w[1])).sum::<f32>();
            // Slower round corners, and up steep ground.
            let corner = d.way.get(1).map_or(1.0, |&n| {
                let turned = (n - next)
                    .normalize_or_zero()
                    .dot((next - at).normalize_or_zero());
                (0.55 + 0.45 * turned + at.distance(next) / 8.0).clamp(0.4, 1.0)
            });
            want.speed = if runs {
                let most = run * corner;
                let slows = if chases { f32::MAX } else { far };
                most.min(1.0 + (2.0 * 2.6 * slows).sqrt()) * on
            } else {
                d.kind.walk.min(0.35 + far) * on * on
            };
            if !runs {
                want.head = Head::Easy;
            }
            if let Some((_, hunt, _)) = stalks {
                // Its eyes stay on the other one all the way.
                want.head = Head::Look(prey);
                match hunt.now {
                    Move::Near => {}
                    Move::Creep => {
                        want.speed = want.speed.min(hunt.stalk.creep);
                        want.low = 1.0;
                    }
                    _ => (want.speed, want.turn, want.low) = (0.0, 0.0, 1.0),
                }
            }
        } else {
            if d.doing == Doing::Stalking {
                want.head = Head::Look(prey);
            } else if matches!(d.doing, Doing::Going) {
                (d.doing, d.since) = (Doing::Standing, 3.0);
            } else if runs && !chases && d.since > 1.0 {
                (d.doing, d.since) = (Doing::Standing, 0.0);
            }
            if d.since >= d.beat.0 && d.catch.is_none() {
                let down = !d.beat.1;
                let long = if down {
                    7.0 + 9.0 * d.roll()
                } else {
                    1.8 + 2.6 * d.roll()
                };
                d.beat = (d.since + long, down);
                // A few steps on to the next mouthful.
                if down && d.doing == Doing::Grazing {
                    let to = at + Vec2::from_angle(d.roll() * TAU) * 0.6 + ahead * 0.9;
                    let ok = ground.straight(at, to) && others.iter().all(|o| o.distance(to) > 1.8);
                    if ok {
                        d.way.push(to);
                    }
                }
            }
            if let Some(to) = d.face {
                want.turn = turn(yaw, to, 0.9);
            }
            let facing = d.face.is_none_or(|to| (to - yaw).cos() > 0.97);
            let there =
                d.doing != Doing::Drinking || ground.water(at + ahead * 0.61 * d.reach).is_finite();
            if !there && facing {
                // The last steps down to the water.
                want.speed = 0.4 * d.size.clamp(0.3, 1.0);
            } else if matches!(d.doing, Doing::Grazing | Doing::Drinking)
                && d.beat.1
                && facing
                && d.catch.is_none()
            {
                want.head = if d.doing == Doing::Grazing {
                    if d.walker.moves_on() && ground.straight(at, at + ahead * 1.2) {
                        want.speed = 0.35 * d.size.clamp(0.3, 1.2);
                    }
                    Head::Graze
                } else {
                    Head::Ground
                };
            }
        }
        if d.doing == Doing::Dead {
            want = Intent::STAND;
            if d.walker.upper().is_none() {
                want.head = Head::Ground;
            } else {
                let kicks = 1.0 - d.since / 3.0;
                d.walker
                    .fights(if d.hunter.is_none() { kicks } else { 0.0 });
            }
        } else if d.doing == Doing::Holding {
            if d.way.is_empty() || d.catch.is_none_or(|c| c.rests()) {
                want = Intent::STAND;
            } else if want.turn.abs() > 0.1
                && [0.4, 0.8]
                    .into_iter()
                    .all(|far| ground.walks(at + ahead * far))
            {
                // What it drags trails after it only while it walks: it goes in a curve.
                // A tight one would wind it up in the other one's legs.
                want.speed = want.speed.max(0.55 * d.plan.hip);
                let most = 0.55 * d.plan.hip / 0.9;
                want.turn = want.turn.clamp(-most, most);
            }
            want.alarm = 0.5;
        } else if d.doing == Doing::Held {
            // While it stands it drags the cat along.
            want = Intent::STAND;
            want.alarm = 1.0;
            if d.walker.upper().is_none() {
                let to = |a: f32, far| at + Vec2::from_angle(a).rotate(ahead) * far;
                // Not into the water, but out of it on the shortest way. It bolts, so it
                // has to see that early and turn hard.
                let turns = [0.0, 0.8, -0.8, 1.6, -1.6, 2.4, -2.4, PI];
                // Nor between the boulders, if it can help it.
                let way = [(4.0, true), (2.0, true), (4.0, false), (2.0, false)]
                    .into_iter()
                    .find_map(|(far, open)| {
                        turns.into_iter().find(|&a| {
                            let to = to(a, far);
                            ground.dry(to) && (!open || ground.straight(at, to))
                        })
                    });
                // On the ground the angle runs the other way round than `yaw`.
                want.turn = turn(0.0, -way.unwrap_or(0.0), 4.0);
                want.speed = 0.9 * d.size * want.turn.cos().max(0.3);
            }
        } else if let Some(p) = seen
            && !runs
            && stalks.is_none()
        {
            // It stops what it does and watches.
            let near = 1.0 - (p.distance(d.walker.at) - d.kind.shy) / (SEES - d.kind.shy);
            let long = 5.0 + 9.0 * near;
            if (d.since + d.id as f32 * 1.7).rem_euclid(long + 5.0) < long {
                want.head = Head::Look(p);
                want.alarm = want.alarm.max(0.25 + 0.4 * near);
                want.speed *= 0.3;
            }
        }
        // Hares and squirrels rest as they sit, on their feet.
        let sits = matches!(d.kind.species, Species::Rabbit | Species::Squirrel);
        let lies = d.doing == Doing::Dead && d.walker.upper().is_none()
            || d.doing == Doing::Resting && !sits;
        d.walker.rest(lies);
        let reach = d.reach;
        let drinks = d.doing == Doing::Drinking;
        // Where the water is too deep for its legs it swims, its back out of it.
        let wades = 0.75 * d.plan.hip;
        let deep = ground.water(at) - ground.at(at) > wades;
        if deep {
            // No faster than its feet can row: a guess.
            want.speed = want.speed.min(0.9);
        }
        // One that is down lies in the shallows, not under water.
        let wades = if d.walker.upper().is_some() {
            0.12 * d.plan.hip
        } else {
            wades
        };
        d.walker.step(dt, &want, |p| {
            let h = ground.at(p).max(ground.water(p) - wades);
            // Its lips stop at the water, its hooves do not.
            if drinks && (p - at).dot(ahead) > 0.69 * reach {
                h.max(ground.water(p))
            } else {
                h
            }
        });
    }
}

/// The iris of one eye, for the shader to draw on the ball: each kind has its own
/// colours and its own pupil, from `foreplay_eyes`.
struct Iris {
    at: Vec3,
    /// Across the eye, up, and along its gaze.
    axes: [Vec3; 3],
    /// Its radius in the model.
    wide: f32,
    /// Its colour round the pupil.
    inner: Vec3,
    /// Its colour further out in one number, and half the pupil's width and height
    /// in radii of the iris.
    rest: [f32; 3],
}

impl Iris {
    fn of(eye: &foreplay_fauna::Eyeball) -> Self {
        let a = foreplay_eyes::EyeRecipe::animal(eye.who, 0).anatomy;
        let [x, y] = a.pupil_shape.map(|k| k * a.pupil_radius / a.limbus_radius);
        // Eight bits a colour, as square roots: an iris is dark.
        let part = |c: f32| (c.clamp(0.0, 1.0).sqrt() * 255.0).round();
        let far = eye.who.glance(0.9, 0.0);
        let packed = part(far.x) + 256.0 * (part(far.y) + 256.0 * part(far.z));
        let across = eye.up.cross(eye.gaze).normalize();
        let edge = (x.min(0.88), y.min(0.88));
        Self {
            at: eye.at,
            axes: [across, eye.gaze.cross(across), eye.gaze],
            wide: eye.radius * a.limbus_radius / a.globe_radius,
            inner: eye.who.glance(edge.0 + 0.01, 0.0),
            rest: [packed, x, y],
        }
    }

    /// `uv` is how far a point lies from the middle of the iris, in its radii;
    /// on the back of the ball it goes on growing.
    fn paint(&self, v: &mut Vertex) {
        let d = Vec3::from(v.position) - self.at;
        let [x, y, out] = self.axes.map(|a| d.dot(a));
        let off = x.hypot(y).max(1e-9);
        let far = if out < 0.0 {
            2.0 * d.length() - off
        } else {
            off
        };
        let k = far / off / self.wide;
        v.uv = [x * k, y * k];
        v.color = self.inner.to_array();
        v.hinge = self.rest;
        v.surface = EYE;
    }
}

/// The skin of one animal for Rainline's shader: four bones in one number,
/// their weights in the other.
fn skinned(body: &Body, first: u32) -> Pelt {
    let mut vertices: Vec<Vertex> = body
        .vertices
        .iter()
        .map(|v| {
            let mut out = Vertex::new(v.pos, v.normal, v.colour.to_array(), COAT);
            out.uv = [v.rough, v.hair];
            out.hinge = v.grain.to_array();
            out.hinge_axis = first;
            out.skin = [
                u32::from_le_bytes(v.bones),
                u32::from_le_bytes(v.weights.map(|w| (w * 255.0).round() as u8)),
            ];
            out
        })
        .collect();
    // From near the shader draws the single hairs of a lock.
    for range in &body.locks {
        for i in range.clone() {
            let (lock, corner) = ((i - range.start) / 7, ((i - range.start) % 7) as usize);
            let own = (lock.wrapping_mul(0x9E37_79B9) >> 26) as f32;
            vertices[i as usize].uv = [
                10.0 + 2.0 * own + foreplay_fauna::fur::ALONG[corner],
                2.0 + foreplay_fauna::fur::ACROSS[corner],
            ];
        }
    }
    for eye in &body.eyes {
        let iris = Iris::of(eye);
        for &i in &body.indices[eye.indices.clone()] {
            iris.paint(&mut vertices[i as usize]);
        }
    }
    // The locks in no order, so that the first of them are a thinner coat.
    let bare = body.locks.first().map_or(body.indices.len(), |l| {
        let of = |t: &[u32]| t[0] < l.start;
        let skin = body.indices.chunks_exact(3).take_while(|t| of(t)).count();
        3 * skin
    });
    let (skin, fur) = body.indices.split_at(bare);
    let (mut indices, thin) = whiskers(body, skin);
    // The shader keeps these from getting thinner than a pixel.
    for &i in &thin {
        let v = &mut vertices[i as usize];
        if v.surface == COAT && v.uv[0] < 2.0 && v.uv[1] >= 0.0 {
            v.uv[0] += 3.0;
        }
    }
    let bare = indices.len() as u32;
    let locks = fur.len() / LOCK;
    // A step that shares no divisor with their number meets every one.
    let step = [10_007, 10_009, 10_037]
        .into_iter()
        .find(|p| locks % p != 0);
    for i in 0..locks {
        let k = i * step.unwrap_or(1) % locks;
        indices.extend(&fur[k * LOCK..(k + 1) * LOCK]);
    }
    let furred = indices.len() as u32;
    indices.extend(thin);
    Pelt {
        mesh: Mesh { vertices, indices },
        bare,
        furred,
    }
}

/// The triangles of a skin, and apart from them those of whiskers and other single
/// hairs, which from afar are only a sprinkle of dots.
fn whiskers(body: &Body, skin: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let mut piece: Vec<u32> = (0..body.vertices.len() as u32).collect();
    fn root(piece: &mut [u32], mut i: u32) -> u32 {
        while piece[i as usize] != i {
            piece[i as usize] = piece[piece[i as usize] as usize];
            i = piece[i as usize];
        }
        i
    }
    for t in skin.chunks_exact(3) {
        let a = root(&mut piece, t[0]);
        for &v in &t[1..] {
            let b = root(&mut piece, v);
            piece[b as usize] = a;
        }
    }
    let mut size = vec![(Vec3::INFINITY, Vec3::NEG_INFINITY, 0.0f32); piece.len()];
    for t in skin.chunks_exact(3) {
        let [a, b, c] = [0, 1, 2].map(|k| body.vertices[t[k] as usize].pos);
        let s = &mut size[root(&mut piece, t[0]) as usize];
        s.0 = s.0.min(a).min(b).min(c);
        s.1 = s.1.max(a).max(b).max(c);
        s.2 += 0.5 * (b - a).cross(c - a).length();
    }
    let (mut whole, mut thin) = (Vec::with_capacity(skin.len()), Vec::new());
    for t in skin.chunks_exact(3) {
        let (low, high, area) = size[root(&mut piece, t[0]) as usize];
        let hair = area < 0.09 * low.distance_squared(high);
        if hair { &mut thin } else { &mut whole }.extend(t);
    }
    (whole, thin)
}

/// Indices of one lock of fur.
pub(super) const LOCK: usize = 15;

/// A skin and the fur on it.
pub(super) struct Pelt {
    pub mesh: Mesh,
    /// How many of its indices are skin. Those of the locks follow, any first
    /// part of them spread over the whole animal.
    pub bare: u32,
    /// Where the locks end. The rest are whiskers.
    pub furred: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn birds_and_salmon_go_about_and_get_out_of_the_way() {
        let world = World::build().unwrap();
        let mut wild = Wildlife::new(&world).unwrap();
        println!("{}", wild.flock.tell());
        println!("{}", wild.run.tell(&wild.ground));
        assert_eq!(wild.flock.birds().count(), 7);
        assert_eq!(wild.run.fish().count(), 5);
        let mut seen = std::collections::HashSet::new();
        for n in 0..(20 * 60 * 20) {
            if n == 20 * 60 * 9 {
                // On into the evening.
                wild.life.advance(9 * HOUR);
            }

            let was: Vec<Vec3> = wild.flock.birds().map(|b| b.1).collect();
            let swam: Vec<Vec3> = wild.run.fish().map(|f| f.0).collect();
            wild.frame(0.05, None);
            for (b, was) in wild.flock.birds().zip(was) {
                // An eagle falls on its prey at 22 metres a second.
                let most = if b.0 == Species::Eagle { 1.3 } else { 0.9 };
                assert!(b.1.distance(was) < most, "a {:?} jumped", b.0);
                let over = b.1.y - wild.ground.at(Vec2::new(b.1.x, b.1.z));
                assert!(over > -0.02, "a {:?} in the ground: {over}", b.0);
                seen.insert(format!("{:?} up {} branch {}", b.0, b.3, b.4));
            }
            for ((p, _), was) in wild.run.fish().zip(swam) {
                assert!(p.distance(was) < 0.2, "a salmon jumped");
                let q = Vec2::new(p.x, p.z);
                assert!(p.y > wild.ground.at(q) + 0.08, "a salmon in the bed");
                assert!(p.y < wild.ground.water(q) - 0.05, "a salmon in the air");
            }
        }
        let mut all: Vec<_> = seen.iter().collect();
        all.sort();
        println!("{all:?}");
        for what in [
            "Owl up false branch true",
            "Owl up true branch true",
            "Owl up false branch false",
            "Crow up false branch false",
            "Crow up false branch true",
            "Eagle up true branch false",
            "Vulture up true branch false",
        ] {
            assert!(seen.contains(what), "never {what}: {seen:?}");
        }
        // Somebody steps up to a crow and to the bank.
        for _ in 0..4000 {
            if wild.flock.birds().any(|b| b.0 == Species::Crow && !b.3) {
                break;
            }
            wild.frame(0.05, None);
        }
        let k = wild
            .flock
            .birds()
            .position(|b| b.0 == Species::Crow && !b.3);
        let k = k.unwrap();
        let at = wild.flock.birds().nth(k).unwrap().1;
        for _ in 0..30 {
            wild.frame(0.05, Some(at + Vec3::new(2.0, 1.0, 0.0)));
        }
        assert!(wild.flock.birds().nth(k).unwrap().1.distance(at) > 1.5);
        let fish = wild.run.fish().next().unwrap().0;
        for _ in 0..60 {
            wild.frame(0.05, Some(fish + Vec3::new(1.5, 1.5, 0.0)));
        }
        let now = wild.run.fish().next().unwrap().0;
        assert!(now.distance(fish + Vec3::X * 1.5) > 2.2);
    }

    #[test]
    fn animals_live_in_the_ravine_and_run_from_people() {
        let world = World::build().unwrap();
        let mut wild = Wildlife::new(&world).unwrap();
        let mut seen = std::collections::HashSet::new();
        for _ in 0..(40 * 60 * 10) {
            let before: Vec<(Id, Vec2)> = wild.herd.iter().map(|d| (d.id, d.at())).collect();
            wild.frame(0.1, None);
            for (d, (id, was)) in wild.herd.iter().zip(before) {
                let who = d.kind.species;
                assert!(
                    d.id != id || d.at().distance(was) < 1.05,
                    "a {who:?} jumped"
                );
                seen.insert(format!("{who:?} {:?}", d.doing));
                let c = cell(d.at()).expect("one left the map");
                let deep = wild.ground.water(d.at()) - wild.ground.at(d.at());
                // A small one swims there, with its back out of the water.
                let swims = 0.75 * d.plan.hip < 0.4;
                assert!(
                    deep < if swims { 1.0 } else { 0.7 },
                    "a {who:?} in {deep} m of water at {:?}",
                    middle(c)
                );
            }
        }
        let mut all: Vec<_> = seen.iter().collect();
        all.sort();
        println!("{all:?}");
        for what in [
            "Deer Going",
            "Deer Grazing",
            "Deer Drinking",
            "Deer Resting",
            "Bear Going",
            "Bear Drinking",
            "Wolf Going",
            "Lynx Going",
            "Raccoon Going",
            "Elk Going",
            "Elk Grazing",
            "Rabbit Going",
            "Rabbit Grazing",
            "Squirrel Going",
            "Squirrel Grazing",
            "Coyote Going",
            "Fox Going",
            "Puma Going",
            "Bobcat Going",
        ] {
            assert!(seen.contains(what), "never {what}: {seen:?}");
        }
        // Somebody walks up to one: it lets them come, watches, and is gone.
        let i = wild.herd.iter().position(|d| d.doing != Doing::Dead);
        let i = i.unwrap();
        let at = wild.herd[i].at();
        let from = at + Vec2::new(18.0, 0.0);
        let mut ran = false;
        for k in 0..400 {
            let p = from.move_towards(at, k as f32 * 0.14);
            wild.frame(0.1, Some(Vec3::new(p.x, wild.ground.at(p) + 1.7, p.y)));
            ran |= wild.herd[i].doing == Doing::Fleeing;
        }
        assert!(ran);
        assert!(wild.herd[i].at().distance(at) > 9.0);
    }

    /// On foot or on wings, whoever Eris lets have it gets it, and is there when it
    /// falls. Cats creep up first, and rush no further than real ones.
    #[test]
    fn every_hunter_gets_its_prey() {
        let world = World::build().unwrap();
        let hunts = [
            (Species::Puma, Species::Elk),
            (Species::Puma, Species::Deer),
            (Species::Bobcat, Species::Squirrel),
            (Species::Bobcat, Species::Rabbit),
            (Species::Lynx, Species::Rabbit),
            (Species::Lynx, Species::Squirrel),
            (Species::Coyote, Species::Rabbit),
            (Species::Fox, Species::Rabbit),
            (Species::Eagle, Species::Rabbit),
        ];
        let next = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    let one = || next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    while let Some(&(hunter, prey)) = hunts.get(one()) {
                        gets(&world, hunter, prey);
                    }
                });
            }
        });
    }

    fn gets(world: &World, hunter: Species, prey: Species) {
        let mut wild = Wildlife::new(world).unwrap();
        for _ in 0..300 {
            wild.frame(0.1, None);
        }
        assert!(wild.hunt(hunter, prey), "no {hunter:?} or no {prey:?}");
        let who = wild.herd.iter().position(|d| {
            d.kind.species == prey
                && d.doing != Doing::Dead
                && !wild.life.beings[d.id as usize].alive
        });
        let who = who.unwrap();
        let (mut near, mut k) = (f32::MAX, 0);
        let (mut ran, mut low, mut from) = (0.0, 0.0, None);
        while wild.herd[who].doing != Doing::Dead {
            near = wild.chased(prey).unwrap_or(near);
            wild.frame(0.05, None);
            k += 1;
            assert!(k < 14000, "a {hunter:?} never got its {prey:?}");
            let hunt = |h: &Beast| h.hunt.filter(|h| h.0 == who).map(|h| h.1);
            if let Some(hunt) = wild.herd.iter().find_map(hunt) {
                ran = hunt.ran();
                match hunt.now {
                    Move::Creep => low += 0.05,
                    Move::Rush => from = from.or(Some(near)),
                    _ => {}
                }
            }
        }
        println!(
            "a {hunter:?} got a {prey:?} after {:.0} s, from {near:.1} m; crept {low:.0} s, \
             rushed from {:.1} m, ran {ran:.1} m",
            k as f32 * 0.05,
            from.unwrap_or(0.0)
        );
        assert!(near < 2.5, "a {prey:?} fell {near} m from the {hunter:?}");
        if Stalk::of(hunter, prey).is_some() {
            assert!(low > 2.0, "a {hunter:?} did not creep up on its {prey:?}");
            let most = if hunter == Species::Puma { 10.0 } else { 33.0 };
            assert!(ran <= most, "a {hunter:?} ran {ran} m after its {prey:?}");
        }
        if hunter == Species::Eagle {
            for _ in 0..50 {
                wild.frame(0.05, None);
            }
            let (_, at) = wild.flock.who(hunter).unwrap();
            let far = at.distance(wild.herd[who].at());
            assert!(far < 3.0, "it left its catch, {far} m");
        }
    }

    /// From the leap to the meal no leg of a hunter is pulled longer than it is.
    #[test]
    fn legs_keep_their_length_in_a_hunt() {
        let world = World::build().unwrap();
        let hunts = [
            (Species::Puma, Species::Deer),
            (Species::Puma, Species::Elk),
            (Species::Lynx, Species::Rabbit),
            (Species::Bobcat, Species::Rabbit),
            (Species::Wolf, Species::Deer),
            (Species::Coyote, Species::Rabbit),
            (Species::Bear, Species::Deer),
        ];
        std::thread::scope(|s| {
            for (hunter, prey) in hunts {
                let world = &world;
                s.spawn(move || legs_in(world, hunter, prey));
            }
        });
    }

    fn legs_in(world: &World, hunter: Species, prey: Species) {
        let mut wild = Wildlife::new(world).unwrap();
        for _ in 0..400 {
            wild.frame(0.05, None);
        }
        assert!(wild.hunt(hunter, prey));
        let (mut time, mut meal, mut most) = (0.0, 0.0, (0.0f32, String::new()));
        while meal < 20.0 && time < 700.0 {
            let dt = 1.0 / 24.0;
            wild.frame(dt, None);
            time += dt;
            let Some(([k, _], since, eats)) = wild.catch(hunter) else {
                continue;
            };
            if eats {
                meal += dt;
            }
            let d = &wild.herd[k];
            let pose = d.walker.pose();
            for (n, leg) in d.plan.legs.iter().enumerate() {
                let long = [leg.upper, leg.lower, leg.cannon, leg.foot].map(|j| {
                    let b = &d.plan.bones[j];
                    b.head.distance(b.tail)
                });
                let far = d.walker.hooves()[n].distance(pose.joints[leg.upper].1);
                let part = far / long.iter().sum::<f32>();
                if part > most.0 {
                    let hauls = d.catch.and_then(|c| c.hauls);
                    most = (part, format!("leg {n}, {since:.1?}, {hauls:.1?}, {eats}"));
                }
            }
        }
        println!("{hunter:?} and {prey:?}: {most:?}, meal {meal:.0} s");
        assert!(meal > 0.0, "the {hunter:?} never ate its {prey:?}");
        assert!(
            most.0 < 1.18,
            "a leg of the {hunter:?} is too long: {most:?}"
        );
    }

    /// A mountain lion drags its deer to cover, on dry land, and eats it there.
    #[test]
    fn a_deer_is_dragged_to_cover() {
        let world = World::build().unwrap();
        let mut wild = Wildlife::new(&world).unwrap();
        for _ in 0..300 {
            wild.frame(0.1, None);
        }
        assert!(wild.hunt(Species::Puma, Species::Deer));
        let (mut from, mut off, mut time) = (None, 0.0f32, 0.0f32);
        for _ in 0..12000 {
            wild.frame(0.05, None);
            let Some(([k, i], _, eats)) = wild.catch(Species::Puma) else {
                continue;
            };
            let (cat, deer) = (&wild.herd[k], &wild.herd[i]);
            if eats {
                let far = deer.at().distance(from.expect("it was never dragged"));
                println!("dragged {far:.1} m in {time:.0} s, its teeth at most {off:.2} m off");
                assert!(
                    far > 4.0 && off < 0.15,
                    "dragged {far} m, {off} m off its teeth"
                );
                assert!(wild.ground.dry(deer.at()), "it lies in the water");
                // It stays there with it.
                let lies = deer.at();
                for _ in 0..1200 {
                    wild.frame(0.05, None);
                }
                let (cat, deer) = (&wild.herd[k], &wild.herd[i]);
                let near = cat.at().distance(deer.at());
                assert!(
                    deer.doing == Doing::Dead && near < 2.0 && lies.distance(deer.at()) < 0.5,
                    "{near} m from its meal"
                );
                return;
            }
            if let Some(t) = cat.catch.and_then(|c| c.hauls)
                && cat.doing == Doing::Holding
            {
                from.get_or_insert(deer.at());
                time = t;
                if t > 2.5 {
                    let up = deer.walker.upper().unwrap();
                    let nape = deer.walker.on(Part::Nape, up);
                    off = off.max(nape.distance(cat.walker.bite_at()));
                }
            }
        }
        panic!("it never got to its meal");
    }

    /// Whom it eats comes open: skin first, then what lies under it.
    #[test]
    fn a_deer_is_torn_open() {
        let world = World::build().unwrap();
        for hunter in [Species::Puma, Species::Wolf] {
            opens(&world, hunter);
        }
    }

    fn opens(world: &World, hunter: Species) {
        let mut wild = Wildlife::new(world).unwrap();
        wild.arrive(&Wildlife::grow().unwrap());
        for _ in 0..300 {
            wild.frame(0.1, None);
        }
        assert!(wild.hunt(hunter, Species::Deer));
        let mut ate = 0.0;
        for _ in 0..24000 {
            wild.frame(1.0 / 24.0, None);
            let Some((_, _, eats)) = wild.catch(hunter) else {
                continue;
            };
            // The throat takes long to work out and is not looked at here.
            if wild.drags(hunter) {
                wild.sores.film = Some(hunter);
            }
            ate += if eats { 1.0 / 24.0 } else { 0.0 };
            if ate > 25.0 {
                break;
            }
        }
        let had = wild.herd.iter().find_map(|h| h.catch).map_or(0, |c| c.had);
        println!(
            "{hunter:?}: {had} pieces, {:.0} g in {ate:.0} s",
            wild.sores.had()
        );
        assert!(
            had >= 2 && wild.sores.had() > 5.0,
            "{hunter:?}: {had} pieces came off"
        );
    }

    /// In the game a thread works on a wound all the time, and still the whole skin over it goes.
    #[test]
    fn a_wound_takes_the_skin_away_while_it_is_worked_on() {
        let world = World::build().unwrap();
        let mut wild = Wildlife::new(&world).unwrap();
        wild.arrive(&Wildlife::grow().unwrap());
        wild.frame(0.1, None);
        let of = |d: &Beast| d.kind.species == Species::Deer;
        let i = wild.herd.iter().position(of).unwrap();
        let (d, jaw) = (&wild.herd[i], jaw(&Plan::puma(1)));
        let (at, pose) = (d.walker.on(Part::Belly, 1.0), d.walker.pose());
        let sores = &mut wild.sores;
        sores.ready(
            (i, d.id),
            Part::Belly,
            &d.plan,
            pose.clone(),
            &wild.meshes[i],
            at,
            jaw,
        );
        let start = std::time::Instant::now();
        let mut gone = 0;
        while gone == 0 && start.elapsed().as_secs() < 60 {
            let teeth = |_, _| (Does::Tears, (at, Quat::IDENTITY));
            sores.step(1.0 / 60.0, |_, _| Some((pose.clone(), true)), teeth);
            gone = sores.news().iter().map(|n| n.1.len()).sum();
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(gone > 0, "the whole skin still lies over the wound");
    }

    /// One that is seen too soon gives up, and the other one lives on.
    #[test]
    fn a_cat_that_is_seen_goes_without() {
        let world = World::build().unwrap();
        for (hunter, prey) in [
            (Species::Puma, Species::Deer),
            (Species::Lynx, Species::Rabbit),
        ] {
            let mut wild = Wildlife::new(&world).unwrap();
            for _ in 0..300 {
                wild.frame(0.1, None);
            }
            let of = |s: Species| {
                wild.herd
                    .iter()
                    .position(|d| d.kind.species == s && d.free())
            };
            let (k, i) = (of(hunter).unwrap(), of(prey).unwrap());
            assert!(wild.stalk(k, i, false));
            let (mut ran, mut fled, mut n) = (0.0, false, 0);
            while let Some((_, hunt, _)) = wild.herd[k].hunt {
                ran = hunt.ran();
                wild.frame(0.05, None);
                fled |= wild.herd[i].doing == Doing::Fleeing;
                n += 1;
                assert!(n < 8000, "a {hunter:?} never gave up");
            }
            println!(
                "a {hunter:?} gave up after {:.0} s, ran {ran:.1} m",
                n as f32 * 0.05
            );
            assert!(fled && wild.herd[i].doing != Doing::Dead);
            assert!(wild.herd[i].hunter.is_none());
            assert!(ran < Stalk::of(hunter, prey).unwrap().follows + 1.0);
        }
    }

    #[test]
    fn a_wolf_catches_a_deer_and_another_deer_comes() {
        let world = World::build().unwrap();
        let mut wild = Wildlife::new(&world).unwrap();
        for _ in 0..600 {
            wild.frame(0.1, None);
        }
        let ids: Vec<Id> = wild.herd.iter().map(|d| d.id).collect();
        assert!(wild.hunt(Species::Wolf, Species::Deer));
        let mut k = 0;
        while !wild.herd.iter().any(|d| d.doing == Doing::Dead) {
            wild.frame(0.1, None);
            k += 1;
            assert!(k < 450, "it never got it");
        }
        let dead = wild.herd.iter().find(|d| d.doing == Doing::Dead).unwrap();
        let wolf = wild.herd.iter().find(|d| d.busy > 60.0).unwrap();
        println!("after {k} steps, {} m apart", dead.at().distance(wolf.at()));
        assert!(
            dead.at().distance(wolf.at()) < 2.0,
            "it fell with nobody near"
        );
        // Days later nothing is left, and there are as many deer as before.
        wild.life.advance(6 * 24 * HOUR);
        wild.frame(0.1, None);
        assert!(wild.herd.iter().zip(&ids).any(|(d, id)| d.id != *id));
        assert!(wild.herd.iter().filter(|d| d.doing != Doing::Dead).count() >= 8);
    }
}
