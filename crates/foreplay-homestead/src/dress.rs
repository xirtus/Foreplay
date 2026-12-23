// SPDX-License-Identifier: MPL-2.0
//! Finish carpentry: draws a [`Building`] with everything a carpenter, floor layer and painter
//! would add to the studs, joists, wires and boards that [`foreplay_hometown::frame`] builds.

use crate::look::Look;
use crate::masonry::{self, Cladding, Clay};
use crate::mesh::{HouseMesh, P, Pen, Stain};
use crate::{craft, mainstreet, roof, things, victorian, yard};
use bevy_math::{Quat, Vec3};
use foreplay_hometown::frame::{self, Detail};
use foreplay_hometown::model::*;
use foreplay_hometown::parts::{Owner, Part, PartKind, Shape};
use foreplay_hometown::pitched;
use std::f32::consts::{FRAC_PI_2, PI};

/// Trim enamel.
pub const WHITE: [f32; 3] = [0.80, 0.79, 0.755];
/// Red oak under varnish.
pub const OAK: [f32; 3] = [0.47, 0.27, 0.125];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DressOptions {
    /// Studs, joists, insulation, wires: hidden unless the house is cut open or broken.
    pub structure: bool,
    pub furniture: bool,
    /// Lawn, drive, path, porch, bushes and trees.
    pub yard: bool,
    /// Draw simple plants on the plant spots. Turn off to fill them with Flora.
    pub plants: bool,
    /// Blades of grass per square metre in front of the house; 0 leaves the lawn a sheet.
    pub grass: f32,
    /// How long people have lived in it, 0 new to 1 tired: paint rubs off edges and doors, floors
    /// turn from narrow oak to old wide boards from 0.4 on.
    pub age: f32,
}

impl Default for DressOptions {
    fn default() -> Self {
        Self {
            structure: true,
            furniture: true,
            yard: true,
            plants: true,
            grass: 0.0,
            age: 0.2,
        }
    }
}

/// An old house has sunk at one end and leans a little: one to three centimetres over its size.
/// Straight things stay straight, so what lies flat on a board still does.
fn settle(b: &Building, m: &mut HouseMesh) {
    let k = |s: i32| crate::look::hash(s, 7, 3, b.seed as u32 ^ 0x0d1d) * 2.0 - 1.0;
    let (lo, hi, _) = b.extent();
    let (x, y) = ((lo[0] + hi[0]) as f32 / 2.0, lo[1] as f32);
    let (tip, back) = (0.0042 * k(1), 0.0020 * k(2));
    let lean = Vec3::new(0.0038 * k(3), 0.0030 * k(4), 0.0);
    let shift = |p: &mut Vec3| {
        *p += Vec3::Z * ((p.x - x) * tip + (p.y - y) * back) + lean * p.z.max(0.0);
    };
    m.positions.iter_mut().for_each(shift);
    for s in &mut m.stains {
        shift(&mut s.a);
        shift(&mut s.b);
    }
}

/// Draws the whole building. Z up, metres, the ground outside at 0.
#[must_use]
pub fn dress(b: &Building, options: &DressOptions) -> HouseMesh {
    let mut m = HouseMesh {
        age: options.age,
        by_hand: masonry::by_hand(b),
        ..HouseMesh::default()
    };
    rough(b, options, &mut m);
    for s in 0..b.storeys.len() {
        floors(b, s, &mut m);
        for w in 0..b.storeys[s].walls.len() {
            openings(b, s, w, &mut m);
            if mainstreet::is_shopfront(b, s, &b.storeys[s].walls[w]) {
                mainstreet::front(b, s, w, &mut wall_pen(b, s, w, &mut m));
            } else if masonry::is_brick(b, &b.storeys[s].walls[w]) {
                masonry::wall(b, s, w, HALF, &mut wall_pen(b, s, w, &mut m));
            } else {
                siding(b, s, w, &mut m);
            }
        }
        for r in 0..b.storeys[s].rooms.len() {
            trim(b, s, r, &mut m);
        }
        for i in 0..b.storeys[s].stairs.len() {
            stairs(b, s, i, &mut m);
        }
        if options.furniture {
            things::furnish(b, s, &mut m);
        }
    }
    outside(b, &mut m);
    if b.era == Era::Victorian {
        settle(b, &mut m);
    }
    if options.yard {
        yard::yard(b, options.grass, &mut m);
    }
    if options.plants {
        for s in m.plants.clone() {
            yard::simple_plant(&mut m, &s);
        }
    }
    m.wear_down(&levels(b));
    m.never_flat(b.seed, masonry::by_hand(b));
    m
}

/// What the house wears outside besides its walls.
pub(crate) fn outside(b: &Building, m: &mut HouseMesh) {
    if mainstreet::is_shop(b) {
        mainstreet::outside(b, m);
    } else if b.era == Era::Victorian {
        victorian::outside(b, m);
    } else {
        corner_boards(b, m);
        roof::roofs(b, m);
        chimney(b, m);
    }
}

/// Heights of the storeys.
pub(crate) fn levels(b: &Building) -> Vec<f32> {
    b.storeys.iter().map(|s| s.elevation as f32).collect()
}

/// The parts behind the finishes, straight from the shared frame.
fn rough(b: &Building, options: &DressOptions, m: &mut HouseMesh) {
    let f = frame::build(b, Detail::for_building(b));
    for p in &f.parts {
        if let Some((look, color)) = finish(p, options.structure) {
            let paper = p.kind == PartKind::Drywall
                && b.room(p.owner.room).is_some_and(|r| wallpaper(b, r.1.kind));
            solid(m, p, if paper { Look::Papered } else { look }, color);
        }
    }
}

/// The best rooms of an old house wear wallpaper.
pub(crate) fn wallpaper(b: &Building, room: RoomKind) -> bool {
    b.era == Era::Victorian
        && matches!(
            room,
            RoomKind::Living
                | RoomKind::Dining
                | RoomKind::Hall
                | RoomKind::Office
                | RoomKind::Bedroom
        )
}

/// Look and colour of a part of the frame; nothing for what the finished house draws better.
/// Without `structure` only what shows between the finishes.
pub(crate) fn finish(p: &Part, structure: bool) -> Option<(Look, [f32; 3])> {
    use foreplay_hometown::assembly::Material as M;
    let pine = [0.66, 0.46, 0.25];
    let painted = p.paint[0] >= 0.0;
    let paint = if painted { p.paint } else { [0.62, 0.61, 0.58] };
    Some(match p.kind {
        PartKind::Foundation | PartKind::Slab => (Look::Concrete, [0.42, 0.41, 0.39]),
        PartKind::Drywall | PartKind::Ceiling => (Look::Wall, paint),
        PartKind::Sheathing | PartKind::Deck => (Look::Osb, pine),
        PartKind::RoofSheet if p.material == M::Osb => (Look::Osb, pine),
        PartKind::RoofSheet if p.material == M::Underlay => (Look::Paper, [0.05, 0.05, 0.055]),
        PartKind::Masonry => (Look::Brick, [0.23, 0.085, 0.060]),
        PartKind::RoofSheet if p.material == M::Membrane => (Look::Asphalt, [0.075, 0.074, 0.072]),
        _ if !structure => return None,
        PartKind::RoofSheet => (Look::Insulation, [0.42, 0.33, 0.20]),
        PartKind::Stud
        | PartKind::Plate
        | PartKind::Header
        | PartKind::Joist
        | PartKind::Rafter
        | PartKind::Beam => {
            if p.material == M::Steel {
                (Look::Steel, [0.36, 0.17, 0.12])
            } else {
                (Look::Wood, pine)
            }
        }
        PartKind::Wrap => (Look::Paper, [0.72, 0.74, 0.76]),
        PartKind::Insulation => (Look::Insulation, [0.8, 0.4, 0.4]),
        PartKind::Wire => (Look::Plastic, [0.75, 0.62, 0.12]),
        PartKind::Pipe => (
            if p.material == M::Copper {
                Look::Brass
            } else {
                Look::Plastic
            },
            if p.material == M::Copper {
                [0.72, 0.36, 0.20]
            } else {
                [0.72, 0.72, 0.69]
            },
        ),
        PartKind::Duct => (Look::Steel, [0.6, 0.61, 0.62]),
        _ => return None,
    })
}

/// A part as a closed solid in its place.
pub(crate) fn solid(m: &mut HouseMesh, p: &Part, look: Look, color: [f32; 3]) {
    let mut pen = Pen::new(m, p.center, 0.0, p.owner, p.board.seed);
    let mut pen = pen.within(Vec3::ZERO, p.rotation);
    let h = p.half;
    if p.shape == Shape::Cylinder {
        pen.lathe(
            look,
            color,
            [0.0, 0.0, -h.z],
            &[[h.x, 0.0], [h.x, 2.0 * h.z]],
            10,
        );
    } else if p.shape == Shape::IBeam {
        let t = 0.012;
        pen.block(look, color, [-h.x, -h.y, h.z - t], h.to_array(), 0.0);
        pen.block(look, color, (-h).to_array(), [h.x, h.y, -h.z + t], 0.0);
        pen.block(
            look,
            color,
            [-h.x, -0.004, -h.z + t],
            [h.x, 0.004, h.z - t],
            0.0,
        );
    } else {
        pen.block(look, color, (-h).to_array(), h.to_array(), 0.0);
    }
}

/// One face of a wall as seen from a room: X along the wall with the room on the left (+Y).
#[derive(Clone, Debug)]
pub struct Run {
    pub wall: usize,
    pub exterior: bool,
    /// On the drywall face, at the start.
    pub origin: P2,
    pub yaw: f64,
    pub len: f64,
    /// How the two ends meet the next wall: +1 inside corner, -1 outside corner, 0 straight on.
    pub ends: [f32; 2],
    /// Start and end along the run, with the opening's index in the wall.
    pub openings: Vec<(f64, f64, usize)>,
}

impl Run {
    pub fn pen<'a>(&self, m: &'a mut HouseMesh, z: f64, owner: Owner) -> Pen<'a> {
        let seed = (owner.wall.0 ^ owner.room.0 ^ (z.to_bits() >> 20)) as u32;
        Pen::new(m, at(self.origin, z), self.yaw as f32, owner, seed)
    }

    /// Spans between openings that satisfy `skip`, keeping `gap` to them, with the end style.
    #[must_use]
    pub fn between(&self, gap: f64, skip: &dyn Fn(usize) -> bool) -> Vec<(f64, f64, [f32; 2])> {
        let mut v = Vec::new();
        let (mut from, mut style) = (0.0, self.ends[0]);
        for &(a, z, i) in &self.openings {
            if skip(i) {
                v.push((from, a - gap, [style, 0.0]));
                (from, style) = (z + gap, 0.0);
            }
        }
        v.push((from, self.len, [style, self.ends[1]]));
        v.retain(|(a, z, _)| z - a > 0.02);
        v
    }
}

/// A plan point at a height.
#[must_use]
pub fn at(p: P2, z: f64) -> Vec3 {
    Vec3::new(p[0] as f32, p[1] as f32, z as f32)
}

fn same2(a: P2, b: P2) -> bool {
    (a[0] - b[0]).abs() < 1e-4 && (a[1] - b[1]).abs() < 1e-4
}

/// Wall faces around a room.
#[must_use]
pub fn runs(st: &Storey, room: Id) -> Vec<Run> {
    let mut out = Vec::new();
    for (wi, w) in st.walls.iter().enumerate() {
        for side in 0..2 {
            if w.sides[side] != room || !room.is_some() {
                continue;
            }
            let (p, q) = if side == 0 { (w.a, w.b) } else { (w.b, w.a) };
            let len = w.length();
            if len < 0.05 {
                continue;
            }
            let d = [(q[0] - p[0]) / len, (q[1] - p[1]) / len];
            let left = [-d[1], d[0]];
            let half = w.assembly.thickness() / 2.0;
            let end = |c: P2| -> (f64, f32) {
                for o in st
                    .walls
                    .iter()
                    .filter(|o| o.id != w.id && o.sides.contains(&room))
                {
                    let same = |a: P2| (a[0] - c[0]).abs() < 1e-4 && (a[1] - c[1]).abs() < 1e-4;
                    let far = if same(o.a) {
                        o.b
                    } else if same(o.b) {
                        o.a
                    } else {
                        continue;
                    };
                    let v = [far[0] - c[0], far[1] - c[1]];
                    let l = v[0].hypot(v[1]).max(1e-9);
                    let v = [v[0] / l, v[1] / l];
                    let across = v[0] * left[0] + v[1] * left[1];
                    if across.abs() > 1e-3 {
                        // way into the room from the other wall, which comes before or after
                        // this one around the room
                        let first = same2(c, p);
                        let n = if first { [v[1], -v[0]] } else { [-v[1], v[0]] };
                        let along = (d[0] * n[0] + d[1] * n[1]) * if first { 1.0 } else { -1.0 };
                        let lean = left[0] * n[0] + left[1] * n[1];
                        let t = (o.assembly.thickness() / 2.0 - half * lean) / along;
                        return (t, ((1.0 - lean) / along) as f32);
                    }
                }
                (0.0, 0.0)
            };
            let ((t0, e0), (t1, e1)) = (end(p), end(q));
            let openings = w.openings.iter().enumerate().map(|(i, o)| {
                let c = if side == 0 { o.along } else { len - o.along } - t0;
                (c - o.width / 2.0, c + o.width / 2.0, i)
            });
            let mut openings: Vec<_> = openings.collect();
            openings.sort_by(|a, b| a.0.total_cmp(&b.0));
            out.push(Run {
                wall: wi,
                exterior: w.is_exterior(),
                origin: [
                    p[0] + d[0] * t0 + left[0] * half,
                    p[1] + d[1] * t0 + left[1] * half,
                ],
                yaw: d[1].atan2(d[0]),
                len: len - t0 - t1,
                ends: [e0, e1],
                openings,
            });
        }
    }
    out
}

const BASE: [P; 9] = [
    [0.0, 0.0],
    [0.014, 0.0],
    [0.014, 0.088],
    [0.0125, 0.094],
    [0.0125, 0.101],
    [0.009, 0.110],
    [0.006, 0.122],
    [0.004, 0.130],
    [0.0, 0.130],
];
const SHOE: [P; 6] = [
    [0.0145, 0.0],
    [0.030, 0.0],
    [0.0295, 0.008],
    [0.026, 0.0145],
    [0.020, 0.0185],
    [0.0145, 0.019],
];
const CROWN: [P; 12] = [
    [0.0, 0.0],
    [0.088, 0.0],
    [0.088, -0.010],
    [0.080, -0.014],
    [0.074, -0.026],
    [0.060, -0.042],
    [0.042, -0.054],
    [0.026, -0.066],
    [0.016, -0.080],
    [0.012, -0.090],
    [0.012, -0.100],
    [0.0, -0.100],
];
const RAIL: [P; 8] = [
    [0.0, -0.035],
    [0.010, -0.035],
    [0.014, -0.022],
    [0.022, -0.010],
    [0.030, 0.004],
    [0.030, 0.014],
    [0.022, 0.022],
    [0.0, 0.022],
];
const PANEL: [P; 7] = [
    [0.0, 0.0],
    [0.008, 0.0],
    [0.013, 0.008],
    [0.016, 0.016],
    [0.010, 0.023],
    [0.006, 0.030],
    [0.0, 0.030],
];
/// Thickness off the wall, then distance from the opening.
const CASING: [P; 9] = [
    [0.0, 0.0],
    [0.010, 0.0],
    [0.0125, 0.007],
    [0.0130, 0.042],
    [0.0155, 0.052],
    [0.0185, 0.058],
    [0.0200, 0.066],
    [0.0200, 0.083],
    [0.0, 0.083],
];

/// Picture-frame of a moulding, mitred at the four corners. `profile` is (off the wall, away
/// from the middle).
fn picture_frame(
    pen: &mut Pen,
    look: Look,
    color: [f32; 3],
    profile: &[P],
    x: [f32; 2],
    z: [f32; 2],
    legs_only: bool,
) {
    // flipping a profile keeps the shape closed: `mould` accepts both ways round
    let up = |s: f32| profile.iter().map(|p| [p[0], p[1] * s]).collect::<Vec<P>>();
    pen.within(Vec3::new(0.0, 0.0, z[1]), Quat::IDENTITY).mould(
        look,
        color,
        &up(1.0),
        x[0],
        x[1],
        [[0.0, -1.0], [0.0, 1.0]],
    );
    let foot = if legs_only { 0.0 } else { 1.0 };
    let stand = Quat::from_rotation_y(-FRAC_PI_2);
    pen.within(Vec3::new(x[0], 0.0, 0.0), stand).mould(
        look,
        color,
        &up(1.0),
        z[0],
        z[1],
        [[0.0, -foot], [0.0, 1.0]],
    );
    pen.within(Vec3::new(x[1], 0.0, 0.0), stand).mould(
        look,
        color,
        &up(-1.0),
        z[0],
        z[1],
        [[0.0, foot], [0.0, -1.0]],
    );
    if !legs_only {
        pen.within(Vec3::new(0.0, 0.0, z[0]), Quat::IDENTITY).mould(
            look,
            color,
            &up(-1.0),
            x[0],
            x[1],
            [[0.0, 1.0], [0.0, -1.0]],
        );
    }
}

fn mitre(e: [f32; 2]) -> [P; 2] {
    [[e[0], 0.0], [-e[1], 0.0]]
}

/// Baseboards, crown, chair rail and panels of one room, and what hangs at its windows.
pub(crate) fn trim(b: &Building, s: usize, r: usize, m: &mut HouseMesh) {
    let st = &b.storeys[s];
    let room = &st.rooms[r];
    let own = Owner {
        storey: s as u16,
        room: room.id,
        ..Owner::default()
    };
    if matches!(room.kind, RoomKind::Garage | RoomKind::Empty) {
        return;
    }
    let ceiling = crate::plan::ceiling(b, s);
    if room.kind == RoomKind::SalesFloor && mainstreet::is_shop(b) {
        mainstreet::tin_ceiling(b, s, room, m);
    }
    let (wood, stain) = joinery(b);
    let formal = matches!(
        room.kind,
        RoomKind::Dining
            | RoomKind::Living
            | RoomKind::Hall
            | RoomKind::Office
            | RoomKind::SalesFloor
    );
    let panelled = room.kind == RoomKind::Dining || room.kind == RoomKind::Hall && s == 0;
    let foot = |st: &Storey, wall: usize, i: usize| st.walls[wall].openings[i].sill < 0.05;
    for run in runs(st, room.id) {
        let own = Owner {
            wall: st.walls[run.wall].id,
            ..own
        };
        let mut pen = run.pen(m, st.elevation, own);
        for (a, z, e) in run.between(0.088, &|i| foot(st, run.wall, i)) {
            pen.mould(wood, stain, &BASE, a as f32, z as f32, mitre(e));
            pen.mould(wood, stain, &SHOE, a as f32, z as f32, mitre(e));
        }
        if formal {
            let mut top = pen.within(Vec3::Z * ceiling as f32, Quat::IDENTITY);
            // the stair opening has no ceiling to hang a crown on
            let open: Vec<(P2, P2)> = st.stairs.iter().map(|h| bounds(&h.hole)).collect();
            let (c, k) = (run.yaw.cos(), run.yaw.sin());
            let over = |x: f64| {
                let p = [
                    run.origin[0] + c * x - k * 0.1,
                    run.origin[1] + k * x + c * 0.1,
                ];
                open.iter()
                    .any(|h| p[0] > h.0[0] && p[0] < h.1[0] && p[1] > h.0[1] && p[1] < h.1[1])
            };
            let steps = (run.len / 0.05) as usize;
            let mut from: Option<f64> = None;
            for i in 0..=steps {
                let x = run.len * i as f64 / steps as f64;
                let free = !over(x);
                if free && from.is_none() {
                    from = Some(x);
                }
                if let (Some(a), true) = (from, !free || i == steps) {
                    let e = [
                        if a == 0.0 { run.ends[0] } else { 0.0 },
                        if i == steps && free { run.ends[1] } else { 0.0 },
                    ];
                    top.mould(wood, stain, &CROWN, a as f32, x as f32, mitre(e));
                    from = None;
                }
            }
        }
        if panelled && !st.stairs.iter().any(|t| near_stair(&run, t)) {
            let rail = 0.90;
            for (a, z, e) in run.between(0.088, &|_| true) {
                let (a, z) = (a as f32, z as f32);
                pen.within(Vec3::Z * rail, Quat::IDENTITY).mould(
                    wood,
                    stain,
                    &RAIL,
                    a,
                    z,
                    mitre(e),
                );
                pen.mould(
                    wood,
                    stain,
                    &[
                        [0.0005, 0.131],
                        [0.0035, 0.131],
                        [0.0035, rail - 0.036],
                        [0.0005, rail - 0.036],
                    ],
                    a,
                    z,
                    mitre(e),
                );
                let n = ((z - a) / 0.62).round().max(1.0);
                let w = (z - a) / n;
                if w > 0.24 {
                    for k in 0..n as usize {
                        let x = a + w * k as f32;
                        let mut p = pen.within(Vec3::Y * 0.0035, Quat::IDENTITY);
                        picture_frame(
                            &mut p,
                            wood,
                            stain,
                            &PANEL,
                            [x + 0.09, x + w - 0.09],
                            [0.24, rail - 0.13],
                            false,
                        );
                    }
                }
            }
        }
    }
}

/// The stair runs along this wall face.
fn near_stair(run: &Run, t: &Stair) -> bool {
    let (c, k) = (run.yaw.cos(), run.yaw.sin());
    t.flights.iter().flatten().any(|p| {
        let v = [p[0] - run.origin[0], p[1] - run.origin[1]];
        let (x, y) = (v[0] * c + v[1] * k, v[1] * c - v[0] * k);
        y > 0.0 && y < t.width && x > 0.0 && x < run.len && {
            let d = &t.flights[0];
            ((d[1][0] - d[0][0]) * k - (d[1][1] - d[0][1]) * c).abs() < 0.1
        }
    })
}

pub(crate) fn wall_pen<'a>(b: &Building, s: usize, w: usize, m: &'a mut HouseMesh) -> Pen<'a> {
    let st = &b.storeys[s];
    let w = &st.walls[w];
    let own = Owner {
        storey: s as u16,
        wall: w.id,
        ..Owner::default()
    };
    let yaw = (w.b[1] - w.a[1]).atan2(w.b[0] - w.a[0]);
    Pen::new(m, at(w.a, st.elevation), yaw as f32, own, w.id.0 as u32)
}

/// Colours that belong to the house as a whole.
#[derive(Clone, Copy, Debug)]
pub struct Scheme {
    pub era: Era,
    pub siding: [f32; 3],
    pub accent: [f32; 3],
    pub roof: [f32; 3],
    /// Boards around windows, corners and eaves.
    pub trim: [f32; 3],
    /// Patterned shingles between the storeys and in the gables.
    pub belt: [f32; 3],
    pub counter: [f32; 3],
    pub cabinet: [f32; 3],
    pub oak: [f32; 3],
    pub cladding: Cladding,
    pub clay: Clay,
    /// Set for a shop.
    pub trade: Option<mainstreet::Trade>,
}

/// Woodwork of the rooms: white enamel, or dark stained wood in an old house.
pub(crate) fn joinery(b: &Building) -> (Look, [f32; 3]) {
    match b.era {
        Era::Modern => (Look::Paint, WHITE),
        Era::Victorian => (Look::Varnish, victorian::stain(b)),
    }
}

#[must_use]
pub fn scheme(b: &Building) -> Scheme {
    const S: [([f32; 3], [f32; 3], [f32; 3]); 5] = [
        (
            [0.74, 0.73, 0.69],
            [0.035, 0.055, 0.085],
            [0.085, 0.085, 0.090],
        ),
        (
            [0.245, 0.320, 0.365],
            [0.30, 0.055, 0.035],
            [0.10, 0.095, 0.09],
        ),
        (
            [0.62, 0.565, 0.43],
            [0.055, 0.10, 0.065],
            [0.13, 0.095, 0.07],
        ),
        (
            [0.36, 0.405, 0.32],
            [0.10, 0.045, 0.025],
            [0.09, 0.09, 0.085],
        ),
        ([0.50, 0.53, 0.55], [0.02, 0.02, 0.022], [0.075, 0.08, 0.09]),
    ];
    const CAB: [[f32; 3]; 4] = [
        WHITE,
        [0.10, 0.155, 0.20],
        [0.42, 0.47, 0.41],
        [0.70, 0.66, 0.58],
    ];
    const TOP: [[f32; 3]; 3] = [[0.80, 0.79, 0.77], [0.055, 0.055, 0.06], [0.62, 0.58, 0.52]];
    let i = b.seed as usize;
    let (siding, accent, roof) = S[(i + 4) % 5];
    if b.era == Era::Victorian {
        return victorian::scheme(b);
    }
    let oak = [OAK, [0.30, 0.155, 0.070], [0.60, 0.41, 0.235]][(i / 2) % 3];
    Scheme {
        era: b.era,
        siding,
        accent,
        roof,
        trim: WHITE,
        belt: siding,
        counter: TOP[i % 3],
        cabinet: CAB[(i + 3) % 4],
        oak,
        cladding: [Cladding::Siding, Cladding::Brick, Cladding::BrickFront][i % 3],
        clay: [masonry::BUFF, masonry::RED, masonry::PLUM][(i / 3 + i) % 3],
        trade: None,
    }
}

pub(crate) const HALF: f32 = 0.088;

/// Doors and windows of a wall, with jambs, casings, sashes, leaves and hardware.
#[allow(clippy::too_many_lines)]
pub(crate) fn openings(b: &Building, s: usize, w: usize, m: &mut HouseMesh) {
    let st = &b.storeys[s];
    let wall = &st.walls[w];
    let sch = scheme(b);
    let kind = |id: Id| st.rooms.iter().find(|r| r.id == id).map(|r| r.kind);
    let half = wall.assembly.thickness() as f32 / 2.0;
    let out = wall.is_exterior();
    let front = out && wall.b[0] - wall.a[0] > 0.9 * wall.length();
    let mut pen = wall_pen(b, s, w, m);
    let (wood, stain) = joinery(b);
    let (jl, jc) = if out {
        (Look::Paint, sch.trim)
    } else {
        (wood, stain)
    };
    let old = b.era == Era::Victorian;
    for op in &wall.openings {
        let (x0, x1) = (
            (op.along - op.width / 2.0) as f32,
            (op.along + op.width / 2.0) as f32,
        );
        let (z0, z1) = (op.sill as f32, (op.sill + op.height) as f32);
        let t = 0.019;
        let garage = op.style == OpeningStyle::GarageDoor;
        // jambs fill the wall from face to face
        let (j0, j1) = (-half - 0.002, half + 0.002);
        pen.block(jl, jc, [x0, j0, z0], [x0 + t, j1, z1], 0.001);
        pen.block(jl, jc, [x1 - t, j0, z0], [x1, j1, z1], 0.001);
        pen.block(jl, jc, [x0 + t, j0, z1 - t], [x1 - t, j1, z1], 0.001);
        let window = op.style.is_window();
        // casing on the room sides
        for side in 0..2 {
            let id = wall.sides[side];
            if !id.is_some() {
                continue;
            }
            let turn = if side == 0 {
                Quat::IDENTITY
            } else {
                Quat::from_rotation_z(PI)
            };
            let mut p = pen.within(
                Vec3::new(0.0, if side == 0 { half } else { -half }, 0.0),
                turn,
            );
            let (a, z) = if side == 0 { (x0, x1) } else { (-x1, -x0) };
            let rev = 0.005;
            if garage {
                continue;
            }
            picture_frame(
                &mut p,
                wood,
                stain,
                &CASING,
                [a + t - rev, z - t + rev],
                [if window { z0 } else { 0.0 }, z1 - t + rev],
                true,
            );
            if window {
                p.block(
                    wood,
                    stain,
                    [a - 0.085, -0.060, z0 - 0.024],
                    [z + 0.085, 0.048, z0 + 0.001],
                    0.008,
                );
                p.mould(
                    wood,
                    stain,
                    &CASING.map(|c| [c[0], z0 - 0.024 - 0.083 + c[1]]),
                    a - 0.066,
                    z + 0.066,
                    [[0.0; 2]; 2],
                );
                if op.style == OpeningStyle::ShopWindow {
                    // nothing hides the goods
                } else if b.era == Era::Victorian {
                    victorian::drapes(&mut p, (id, kind(id)), [a, z], [z0, z1], op.id);
                } else {
                    hangings(&mut p, kind(id), [a, z], [z0, z1], op.id);
                }
            }
        }
        if out {
            if mainstreet::is_shopfront(b, s, wall) {
                // the front has its own boards
            } else if masonry::is_brick(b, wall) {
                brick_mould(
                    &mut pen,
                    op,
                    [x0, x1],
                    [z0, z1],
                    &sch,
                    front && !garage && !old,
                );
            } else {
                outside_trim(
                    &mut pen,
                    op,
                    [x0, x1],
                    [z0, z1],
                    &sch,
                    front && !garage && !old,
                );
                if old {
                    victorian::hood(&mut pen, [x0, x1], z1, &sch);
                }
            }
        } else if op.style != OpeningStyle::CasedOpening {
            // saddle under the leaf
            pen.block(
                Look::Varnish,
                sch.oak,
                [x0 + t, -half - 0.004, -0.012],
                [x1 - t, half + 0.004, 0.005],
                0.004,
            );
        } else {
            pen.block(
                Look::Varnish,
                sch.oak,
                [x0 + t, -half - 0.004, -0.012],
                [x1 - t, half + 0.004, 0.0],
                0.001,
            );
        }
        let (a, z) = (x0 + t, x1 - t);
        match op.style {
            OpeningStyle::ShopWindow if old => {
                mainstreet::show_window(&mut pen, [a, z], [z0, z1 - t], &sch);
            }
            _ if window && old => victorian::sashes(&mut pen, [a, z], [z0, z1 - t], &sch),
            _ if window => sashes(&mut pen, [a, z], [z0, z1 - t], op.width < 2.0),
            OpeningStyle::GarageDoor => garage_door(&mut pen, [x0, x1], z1),
            OpeningStyle::SlidingGlassDoor => {
                let c = (a + z) / 2.0;
                for (p, q, y) in [(a, c + 0.04, -0.028), (c - 0.04, z, 0.022)] {
                    glazed_leaf(&mut pen, [p, q], [0.012, z1 - t], y, 0.075);
                }
                pen.block(
                    Look::Steel,
                    [0.55; 3],
                    [a, -half, -0.01],
                    [z, half, 0.012],
                    0.003,
                );
                pen.bar(
                    Look::BlackMetal,
                    [0.03; 3],
                    [c - 0.005, 0.075, 0.90],
                    [c - 0.005, 0.075, 1.20],
                    0.009,
                    10,
                );
            }
            OpeningStyle::InteriorDoor | OpeningStyle::ExteriorDoor => {
                let into = if op.opens_into == wall.sides[1] && !out {
                    -1.0
                } else {
                    1.0
                };
                let y = into * (half - 0.019);
                // stops
                for (p, q) in [([a, 0.0], [a + 0.011, 0.0]), ([z - 0.011, 0.0], [z, 0.0])] {
                    pen.block(
                        jl,
                        jc,
                        [p[0], y - into * 0.055, 0.0],
                        [q[0], y - into * 0.022, z1 - t],
                        0.002,
                    );
                }
                let c = pen.chance(op.id.0 as u32);
                let private = matches!(
                    kind(op.opens_into),
                    Some(
                        RoomKind::Bathroom
                            | RoomKind::Closet
                            | RoomKind::Garage
                            | RoomKind::Laundry
                    )
                );
                let open = if out
                    || kind(wall.sides[0]) == Some(RoomKind::Garage)
                    || kind(wall.sides[1]) == Some(RoomKind::Garage)
                    || private && c < 0.55
                {
                    0.0
                } else {
                    1.25 + 0.3 * c
                };
                let (hx, yaw) = if op.hinge_at_a {
                    (a + 0.002, into * open)
                } else {
                    (z - 0.002, PI - into * open)
                };
                let mut p = pen.within(Vec3::new(hx, y, 0.008), Quat::from_rotation_z(yaw));
                let color = if out { sch.accent } else { WHITE };
                let flip = if op.hinge_at_a { into } else { -into };
                if old {
                    let size = [z - a - 0.004, z1 - t - 0.011];
                    victorian::door(&mut p, size, (wood, stain), out, flip);
                } else {
                    panel_door(&mut p, z - a - 0.004, z1 - t - 0.011, color, flip);
                }
                if out {
                    pen.block(
                        Look::Steel,
                        [0.45, 0.44, 0.42],
                        [a, -half - 0.03, -0.012],
                        [z, half, 0.010],
                        0.004,
                    );
                }
            }
            _ => {}
        }
    }
}

/// Six raised panels between stiles and rails, hinges and knobs. Hinged at X = 0.
fn panel_door(p: &mut Pen, w: f32, h: f32, color: [f32; 3], hinge_side: f32) {
    let t = 0.0175;
    let (stile, mid) = (0.112, 0.105);
    let rails = [
        (0.0, 0.235),
        (0.235 + 0.62 * (h / 2.03), 0.18),
        (h - 0.115 - 0.235 * (h / 2.03) - 0.105, 0.105),
        (h - 0.115, 0.115),
    ];
    let bl = |p: &mut Pen, a: [f32; 2], z: [f32; 2]| {
        p.block(
            Look::Paint,
            color,
            [a[0], -t, z[0]],
            [a[1], t, z[1]],
            0.0022,
        )
    };
    bl(p, [0.0, stile], [0.0, h]);
    bl(p, [w - stile, w], [0.0, h]);
    for (z, r) in rails {
        bl(p, [stile, w - stile], [z, z + r]);
    }
    for k in 0..3 {
        let (z0, z1) = (rails[k].0 + rails[k].1, rails[k + 1].0);
        let cols: &[(f32, f32)] = if w > 0.55 {
            bl(p, [w / 2.0 - mid / 2.0, w / 2.0 + mid / 2.0], [z0, z1]);
            &[
                (stile, w / 2.0 - mid / 2.0),
                (w / 2.0 + mid / 2.0, w - stile),
            ]
        } else {
            &[(stile, w - stile)]
        };
        for &(a, z) in cols {
            p.block(Look::Paint, color, [a, -0.006, z0], [z, 0.006, z1], 0.0);
            // raised field: a wide shallow bevel
            let i = 0.012;
            for s in [-1.0, 1.0] {
                raised(
                    p,
                    Look::Paint,
                    color,
                    [a + i, z - i],
                    [z0 + i, z1 - i],
                    s * 0.006,
                    s * 0.0085,
                    0.032,
                );
            }
        }
    }
    for z in [0.19, h / 2.0, h - 0.20] {
        p.bar(
            Look::Brass,
            [0.72, 0.50, 0.22],
            [-0.003, hinge_side * (t + 0.004), z - 0.045],
            [-0.003, hinge_side * (t + 0.004), z + 0.045],
            0.006,
            10,
        );
    }
    knobs(p, w - 0.066, 0.93, t);
}

pub(crate) fn knobs(p: &mut Pen, x: f32, z: f32, t: f32) {
    let brass = [0.74, 0.53, 0.25];
    for s in [-1.0f32, 1.0] {
        let turn = Quat::from_rotation_x(-s * FRAC_PI_2);
        p.within(Vec3::new(x, s * t, z), turn).lathe(
            Look::Brass,
            brass,
            [0.0; 3],
            &[
                [0.031, 0.0],
                [0.031, 0.004],
                [0.026, 0.009],
                [0.0105, 0.012],
                [0.0105, 0.028],
                [0.021, 0.035],
                [0.0265, 0.044],
                [0.0265, 0.052],
                [0.021, 0.060],
                [0.008, 0.0645],
            ],
            20,
        );
    }
}

/// Raised panel field standing off a surface at `y0` to `y0 + dy`, its edge sloping over `bevel`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn raised(
    p: &mut Pen,
    look: Look,
    color: [f32; 3],
    x: [f32; 2],
    z: [f32; 2],
    y0: f32,
    dy: f32,
    bevel: f32,
) {
    let piece = p.begin(look, color);
    let bevel = bevel.min((x[1] - x[0]) * 0.4).min((z[1] - z[0]) * 0.4);
    let ring = |i: f32| {
        [
            [x[0] + i, z[0] + i],
            [x[1] - i, z[0] + i],
            [x[1] - i, z[1] - i],
            [x[0] + i, z[1] - i],
        ]
    };
    let (outer, inner) = (ring(0.0), ring(bevel));
    let s = dy.signum();
    let v = |p: &mut Pen, q: P, y: f32, n: Vec3| {
        p.vertex(Vec3::new(q[0], y, q[1]), n, Vec3::new(q[1], q[0], y))
    };
    let face = |p: &mut Pen, q: [(P, f32); 4]| {
        let w = q.map(|(c, y)| Vec3::new(c[0], y, c[1]));
        let n = (w[1] - w[0]).cross(w[2] - w[0]).normalize_or(Vec3::Y);
        let ids = q.map(|(c, y)| v(p, c, y, n));
        p.quad(piece, ids);
    };
    let (a, b) = (y0, y0 + dy);
    let mut go = |q: [(P, f32); 4]| {
        // written for the side facing +Y; mirrored for the other
        face(p, if s > 0.0 { [q[3], q[2], q[1], q[0]] } else { q });
    };
    go(inner.map(|c| (c, b)));
    for k in 0..4 {
        let j = (k + 1) % 4;
        go([(outer[k], a), (outer[j], a), (inner[j], b), (inner[k], b)]);
    }
    let back = [outer[3], outer[2], outer[1], outer[0]];
    go(back.map(|c| (c, a)));
}

/// Glass in a frame of `stile` wide members.
fn glazed_leaf(p: &mut Pen, x: [f32; 2], z: [f32; 2], y: f32, stile: f32) {
    let d = 0.021;
    p.block(
        Look::Paint,
        WHITE,
        [x[0], y - d, z[0]],
        [x[0] + stile, y + d, z[1]],
        0.003,
    );
    p.block(
        Look::Paint,
        WHITE,
        [x[1] - stile, y - d, z[0]],
        [x[1], y + d, z[1]],
        0.003,
    );
    p.block(
        Look::Paint,
        WHITE,
        [x[0] + stile, y - d, z[0]],
        [x[1] - stile, y + d, z[0] + stile * 1.3],
        0.003,
    );
    p.block(
        Look::Paint,
        WHITE,
        [x[0] + stile, y - d, z[1] - stile],
        [x[1] - stile, y + d, z[1]],
        0.003,
    );
    p.block(
        Look::Glass,
        [0.95, 0.97, 0.96],
        [x[0] + stile, y - 0.003, z[0] + stile * 1.3],
        [x[1] - stile, y + 0.003, z[1] - stile],
        0.0,
    );
}

/// Double hung: two sashes that slide past each other, each with six lights.
fn sashes(p: &mut Pen, x: [f32; 2], z: [f32; 2], bars: bool) {
    // sloped sill
    p.mould(
        Look::Paint,
        WHITE,
        &[
            [-HALF - 0.012, z[0] - 0.012],
            [HALF - 0.03, z[0]],
            [HALF - 0.03, z[0] + 0.016],
            [-HALF - 0.012, z[0] + 0.004],
        ],
        x[0],
        x[1],
        [[0.0; 2]; 2],
    );
    let (a, b) = (x[0], x[1]);
    let z0 = z[0] + 0.014;
    let mid = (z0 + z[1]) / 2.0;
    let wide = b - a > 1.3;
    for (p0, p1, y) in [(z0, mid + 0.016, 0.004), (mid - 0.016, z[1], -0.034)] {
        let (d, r) = (0.0165, 0.042);
        let bl = |p: &mut Pen, u: [f32; 2], v: [f32; 2]| {
            p.block(
                Look::Paint,
                WHITE,
                [u[0], y - d, v[0]],
                [u[1], y + d, v[1]],
                0.003,
            )
        };
        bl(p, [a, a + r], [p0, p1]);
        bl(p, [b - r, b], [p0, p1]);
        bl(p, [a + r, b - r], [p0, p0 + r * 1.15]);
        bl(p, [a + r, b - r], [p1 - r * 0.8, p1]);
        let (u, v) = ([a + r, b - r], [p0 + r * 1.15, p1 - r * 0.8]);
        p.block(
            Look::Glass,
            [0.95, 0.97, 0.96],
            [u[0], y - 0.002, v[0]],
            [u[1], y + 0.002, v[1]],
            0.0,
        );
        if bars {
            let n = if wide { 5 } else { 3 };
            for side in [-1.0, 1.0] {
                let (y0, y1) = (y + side * 0.002, y + side * 0.012);
                for k in 1..n {
                    let c = u[0] + (u[1] - u[0]) * k as f32 / n as f32;
                    p.block(
                        Look::Paint,
                        WHITE,
                        [c - 0.009, y0, v[0]],
                        [c + 0.009, y1, v[1]],
                        0.003,
                    );
                }
                let c = (v[0] + v[1]) / 2.0;
                p.block(
                    Look::Paint,
                    WHITE,
                    [u[0], y0, c - 0.009],
                    [u[1], y1, c + 0.009],
                    0.003,
                );
            }
        }
        for u in [a, b - 0.012] {
            // parting beads
            p.block(
                Look::Paint,
                WHITE,
                [u, -0.0165, z0],
                [u + 0.012, -0.0135, z[1]],
                0.0,
            );
        }
    }
    // sash lock on the meeting rail
    let c = (a + b) / 2.0;
    p.block(
        Look::Brass,
        [0.72, 0.50, 0.22],
        [c - 0.028, 0.006, mid + 0.016],
        [c + 0.028, 0.020, mid + 0.026],
        0.003,
    );
}

/// Boards, sill, drip cap and shutters around an opening, on the weather side (-Y).
pub(crate) fn outside_trim(
    p: &mut Pen,
    op: &Opening,
    x: [f32; 2],
    z: [f32; 2],
    sch: &Scheme,
    shutters: bool,
) {
    let w = 0.089;
    let (y0, y1) = (-HALF - 0.030, -HALF);
    let window = op.style.is_window();
    let foot = if window { z[0] } else { -0.02 };
    p.block(
        Look::Paint,
        sch.trim,
        [x[0] - w, y0, foot],
        [x[0] + 0.004, y1, z[1]],
        0.002,
    );
    p.block(
        Look::Paint,
        sch.trim,
        [x[1] - 0.004, y0, foot],
        [x[1] + w, y1, z[1]],
        0.002,
    );
    p.block(
        Look::Paint,
        sch.trim,
        [x[0] - w - 0.012, y0 - 0.004, z[1] - 0.004],
        [x[1] + w + 0.012, y1, z[1] + 0.115],
        0.002,
    );
    // drip cap: slopes away from the wall
    let c = z[1] + 0.115;
    p.mould(
        Look::Paint,
        sch.trim,
        &[
            [y1, c],
            [y0 - 0.030, c],
            [y0 - 0.034, c + 0.010],
            [y0 - 0.026, c + 0.018],
            [y1, c + 0.030],
        ],
        x[0] - w - 0.038,
        x[1] + w + 0.038,
        [[0.0; 2]; 2],
    );
    if window {
        let c = z[0];
        p.mould(
            Look::Paint,
            sch.trim,
            &[
                [y1, c - 0.045],
                [y0 - 0.028, c - 0.052],
                [y0 - 0.030, c - 0.014],
                [y1, c],
            ],
            x[0] - w - 0.02,
            x[1] + w + 0.02,
            [[0.0; 2]; 2],
        );
        let (a, b) = (
            p.at(Vec3::new(x[0] - w, y1, c - 0.05)),
            p.at(Vec3::new(x[1] + w, y1, c - 0.05)),
        );
        p.mesh.stains.push(Stain { a, b, long: 0.5 });
    }
    if shutters && window && op.width < 1.2 {
        let sw = (op.width as f32 * 0.42).max(0.30);
        for a in [x[0] - w - sw - 0.012, x[1] + w + 0.012] {
            louvred(
                p,
                sch.accent,
                [a, a + sw],
                [z[0] - 0.03, z[1] + 0.10],
                y0 - 0.012,
            );
        }
    }
}

/// Narrow moulding that closes the gap between a frame and the bricks, set back in the reveal.
fn brick_mould(p: &mut Pen, op: &Opening, x: [f32; 2], z: [f32; 2], sch: &Scheme, shutters: bool) {
    let w = 0.050;
    let (y0, y1) = (-HALF - 0.034, -HALF);
    let window = op.style.is_window();
    let foot = if window { z[0] } else { -0.02 };
    const M: [P; 6] = [
        [0.0, 0.0],
        [-0.034, 0.0],
        [-0.034, 0.012],
        [-0.022, 0.026],
        [-0.020, 0.040],
        [0.0, 0.054],
    ];
    for (s, u) in [(-1.0f32, x[0]), (1.0, x[1])] {
        p.block(
            Look::Paint,
            WHITE,
            [u, y0, foot],
            [u + s * w, y1, z[1] + w],
            0.003,
        );
        p.block(
            Look::Paint,
            WHITE,
            [u + s * 0.012, y0 - 0.010, foot],
            [u + s * 0.034, y0, z[1] + 0.034],
            0.004,
        );
    }
    p.mould(
        Look::Paint,
        WHITE,
        &M.map(|q| [y1 + q[0], z[1] - 0.002 + q[1]]),
        x[0] - 0.002,
        x[1] + 0.002,
        [[0.0; 2]; 2],
    );
    if window {
        p.mould(
            Look::Paint,
            WHITE,
            &[
                [y1, z[0] - 0.01],
                [y0 - 0.012, z[0] - 0.008],
                [y0 - 0.012, z[0] + 0.004],
                [y1, z[0] + 0.016],
            ],
            x[0] - w,
            x[1] + w,
            [[0.0; 2]; 2],
        );
    }
    if shutters && window && op.width < 1.2 {
        let sw = (op.width as f32 * 0.42).max(0.30);
        let y = -HALF - masonry::PROUD - 0.020;
        for (a, s) in [(x[0] - w - sw - 0.010, -1.0f32), (x[1] + w + 0.010, 1.0)] {
            louvred(p, sch.accent, [a, a + sw], [z[0] - 0.02, z[1] + 0.045], y);
            // hinges by the frame, a scrolled iron holdback at the far side
            let hinge = if s < 0.0 { a + sw } else { a };
            for h in [z[0] + 0.18, z[1] - 0.16] {
                p.block(
                    Look::BlackMetal,
                    [0.02; 3],
                    [hinge - 0.055, y - 0.021, h - 0.014],
                    [hinge + 0.022, y - 0.016, h + 0.014],
                    0.001,
                );
            }
            let c = Vec3::new(
                if s < 0.0 { a + 0.05 } else { a + sw - 0.05 },
                y - 0.022,
                z[0] - 0.035,
            );
            let path: Vec<Vec3> = (0..=18)
                .map(|k| {
                    let t = k as f32 / 18.0 * 2.0 - 1.0;
                    let g = t * 4.2;
                    c + Vec3::new(
                        t.signum() * 0.022 * (1.0 - (g.abs()).cos()) * 0.5,
                        0.0,
                        t * 0.062,
                    )
                })
                .collect();
            craft::sweep(
                p,
                Look::BlackMetal,
                [0.02; 3],
                &path,
                Vec3::Y,
                3.0,
                8,
                |t| [0.007 - 0.004 * (t * 2.0 - 1.0).abs(), 0.004],
            );
        }
    }
}

fn louvred(p: &mut Pen, color: [f32; 3], x: [f32; 2], z: [f32; 2], y: f32) {
    let (d, r) = (0.016, 0.050);
    let bl = |p: &mut Pen, u: [f32; 2], v: [f32; 2]| {
        p.block(
            Look::Paint,
            color,
            [u[0], y - d, v[0]],
            [u[1], y + d, v[1]],
            0.002,
        )
    };
    bl(p, [x[0], x[0] + r], z);
    bl(p, [x[1] - r, x[1]], z);
    let mid = (z[0] + z[1]) / 2.0 - 0.04;
    for (a, b) in [(z[0], z[0] + 0.09), (mid, mid + 0.07), (z[1] - 0.07, z[1])] {
        bl(p, [x[0] + r, x[1] - r], [a, b]);
    }
    for (a, b) in [(z[0] + 0.09, mid), (mid + 0.07, z[1] - 0.07)] {
        let n = ((b - a) / 0.034).round();
        for k in 0..n as usize {
            let c = a + (b - a) * (k as f32 + 0.5) / n;
            p.mould(
                Look::Paint,
                color,
                &[
                    [y - 0.014, c - 0.017],
                    [y - 0.010, c - 0.019],
                    [y + 0.012, c + 0.013],
                    [y + 0.008, c + 0.015],
                ],
                x[0] + r,
                x[1] - r,
                [[0.0; 2]; 2],
            );
        }
    }
}

/// Four hinged sections of raised panels, lights in the top one.
fn garage_door(p: &mut Pen, x: [f32; 2], h: f32) {
    let n = 4;
    let cols = ((x[1] - x[0]) / 0.61).round().max(2.0) as usize;
    let w = (x[1] - x[0]) / cols as f32;
    let sh = h / n as f32;
    let y = 0.02;
    for r in 0..n {
        let (z0, z1) = (sh * r as f32 + 0.002, sh * (r + 1) as f32 - 0.002);
        let lights = r == n - 1;
        if !lights {
            p.block(
                Look::Paint,
                WHITE,
                [x[0], y - 0.02, z0],
                [x[1], y + 0.02, z1],
                0.004,
            );
        }
        for c in 0..cols {
            let a = x[0] + w * c as f32;
            if lights {
                glazed_light(p, [a, a + w], [z0, z1], y);
            } else {
                raised(
                    p,
                    Look::Paint,
                    WHITE,
                    [a + 0.055, a + w - 0.055],
                    [z0 + 0.075, z1 - 0.075],
                    y - 0.02,
                    -0.012,
                    0.028,
                );
            }
        }
    }
    let c = (x[0] + x[1]) / 2.0;
    p.bar(
        Look::BlackMetal,
        [0.03; 3],
        [c - 0.09, y - 0.055, sh * 0.5 + 0.17],
        [c + 0.09, y - 0.055, sh * 0.5 + 0.17],
        0.008,
        8,
    );
}

fn glazed_light(p: &mut Pen, x: [f32; 2], z: [f32; 2], y: f32) {
    let (d, e) = (0.02, 0.055);
    let bl = |p: &mut Pen, u: [f32; 2], v: [f32; 2]| {
        p.block(
            Look::Paint,
            WHITE,
            [u[0], y - d, v[0]],
            [u[1], y + d, v[1]],
            0.003,
        )
    };
    bl(p, [x[0], x[0] + e], z);
    bl(p, [x[1] - e, x[1]], z);
    bl(p, [x[0] + e, x[1] - e], [z[0], z[0] + 0.09]);
    bl(p, [x[0] + e, x[1] - e], [z[1] - 0.09, z[1]]);
    p.block(
        Look::Glass,
        [0.95, 0.97, 0.96],
        [x[0] + e, y - 0.002, z[0] + 0.09],
        [x[1] - e, y + 0.002, z[1] - 0.09],
        0.0,
    );
    let c = (x[0] + x[1]) / 2.0;
    bl(p, [c - 0.009, c + 0.009], [z[0] + 0.09, z[1] - 0.09]);
}

/// Curtains in living rooms and bedrooms, slatted blinds in the others.
fn hangings(p: &mut Pen, kind: Option<RoomKind>, x: [f32; 2], z: [f32; 2], id: Id) {
    let c = |k: u32| p.chance(id.0 as u32 ^ k);
    let (c1, c2) = (c(1), c(2));
    match kind {
        Some(RoomKind::Living | RoomKind::Dining | RoomKind::Bedroom) => {
            const CLOTH: [[f32; 3]; 5] = [
                [0.72, 0.69, 0.62],
                [0.50, 0.53, 0.53],
                [0.60, 0.50, 0.38],
                [0.30, 0.36, 0.40],
                [0.70, 0.66, 0.60],
            ];
            let color = CLOTH[(p.owner.room.0 % 5) as usize];
            let top = z[1] + 0.19;
            let (a, b) = (x[0] - 0.30, x[1] + 0.30);
            p.bar(
                Look::BlackMetal,
                [0.035; 3],
                [a - 0.05, 0.085, top],
                [b + 0.05, 0.085, top],
                0.0125,
                12,
            );
            for (e, s) in [(a - 0.05, -1.0f32), (b + 0.05, 1.0)] {
                p.within(
                    Vec3::new(e, 0.085, top),
                    Quat::from_rotation_y(s * FRAC_PI_2),
                )
                .lathe(
                    Look::BlackMetal,
                    [0.035; 3],
                    [0.0; 3],
                    &[[0.013, 0.0], [0.024, 0.012], [0.024, 0.028], [0.010, 0.042]],
                    12,
                );
                p.block(
                    Look::BlackMetal,
                    [0.035; 3],
                    [e - s * 0.09 - 0.008, 0.0, top - 0.010],
                    [e - s * 0.09 + 0.008, 0.085, top + 0.006],
                    0.002,
                );
            }
            for (u, v) in [(a, x[0] + 0.02), (x[1] - 0.02, b)] {
                let w = v - u;
                let folds = (w / 0.062).round();
                let cols = folds as usize * 8;
                let rows: Vec<Vec<Vec3>> = (0..=12)
                    .map(|i| {
                        let t = i as f32 / 12.0;
                        // falls to just above the floor and spreads a little on the way
                        let zz = top + 0.025 - t * (top + 0.025 - 0.015);
                        (0..=cols)
                            .map(|k| {
                                let f = k as f32 / cols as f32;
                                let phase = f * folds * std::f32::consts::TAU
                                    + (t * 2.2 + c1 * 6.0).sin() * 0.55;
                                let deep = 0.020 + 0.018 * t + 0.008 * (f * 7.0 + c2 * 9.0).sin();
                                let spread = 1.0 + 0.10 * t;
                                Vec3::new(
                                    u + w * (0.5 + (f - 0.5) * spread) + phase.cos() * 0.006,
                                    0.085 + phase.sin() * deep,
                                    zz,
                                )
                            })
                            .collect()
                    })
                    .collect();
                p.cloth(Look::Fabric, color, &rows, 0.0022);
            }
        }
        Some(RoomKind::Office | RoomKind::Bathroom | RoomKind::Laundry) => {
            // half drawn, slats tilted open
            let (a, b) = (x[0] + 0.024, x[1] - 0.024);
            let top = z[1] - 0.02;
            p.block(
                Look::Paint,
                WHITE,
                [a, -0.055, top - 0.045],
                [b, -0.004, top],
                0.003,
            );
            let drop = (top - z[0]) * (0.35 + 0.4 * c1);
            let n = ((drop - 0.05) / 0.042) as usize;
            for k in 0..n {
                let c = top - 0.07 - k as f32 * 0.042;
                p.mould(
                    Look::Paint,
                    WHITE,
                    &[
                        [-0.052, c - 0.007],
                        [-0.030, c + 0.001],
                        [-0.007, c + 0.005],
                        [-0.007, c + 0.008],
                        [-0.030, c + 0.004],
                        [-0.052, c - 0.004],
                    ],
                    a,
                    b,
                    [[0.0; 2]; 2],
                );
            }
            let c = top - 0.07 - n as f32 * 0.042;
            p.block(
                Look::Paint,
                WHITE,
                [a, -0.052, c - 0.018],
                [b, -0.007, c],
                0.003,
            );
            for u in [a + 0.12, b - 0.12] {
                p.bar(
                    Look::Paint,
                    WHITE,
                    [u, -0.030, c],
                    [u, -0.030, top - 0.04],
                    0.0012,
                    5,
                );
            }
        }
        _ => {}
    }
}

/// Clears `hole` out of the span `a..b` of a row between `v0` and `v1`.
fn around(a: f64, b: f64, v0: f64, v1: f64, holes: &[(P2, P2)]) -> Vec<(f64, f64)> {
    let mut runs = vec![(a, b)];
    for h in holes
        .iter()
        .filter(|h| v1 > h.0[1] + 1e-4 && v0 < h.1[1] - 1e-4)
    {
        runs = runs
            .into_iter()
            .flat_map(|(p, q)| [(p, q.min(h.0[0])), (p.max(h.1[0]), q)])
            .filter(|(p, q)| q - p > 0.01)
            .collect();
    }
    runs
}

/// Boards, tiles and carpet, laid room by room.
/// Joists that carry old boards lie this far apart.
const NAILS: f64 = 0.4064;

pub(crate) fn floors(b: &Building, s: usize, m: &mut HouseMesh) {
    let st = &b.storeys[s];
    let sch = scheme(b);
    let mut holes: Vec<(P2, P2)> = Vec::new();
    if s > 0 {
        holes.extend(b.storeys[s - 1].stairs.iter().map(|h| bounds(&h.hole)));
    }
    let deck = -0.0115;
    for r in &st.rooms {
        let own = Owner {
            storey: s as u16,
            room: r.id,
            ..Owner::default()
        };
        let (lo, hi) = r.bounds();
        let e = 0.060;
        let (x0, x1, y0, y1) = (lo[0] + e, hi[0] - e, lo[1] + e, hi[1] - e);
        let mut pen = Pen::new(m, at([0.0; 2], st.elevation), 0.0, own, r.id.0 as u32);
        // rooms with slanted walls: boards are sawn to the wall
        let slant = r.outline.len() > 4;
        let parts: Vec<Vec<P2>> = if slant {
            let shrink = |q: Vec<P2>| {
                let n = r.outline.len();
                pitched::sides(&r.outline, -e)
                    .into_iter()
                    .enumerate()
                    .filter(|(i, _)| {
                        // only sides of the room, not the cuts through it
                        let (a, b) = (r.outline[*i], r.outline[(*i + 1) % n]);
                        (0..q.len()).any(|k| {
                            let (c, d) = (q[k], q[(k + 1) % q.len()]);
                            let off = |p: P2| {
                                ((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]))
                                    .abs()
                            };
                            off(c) < 1e-6 && off(d) < 1e-6
                        })
                    })
                    .fold(q.clone(), |p, (_, c)| pitched::clip(&p, c))
            };
            pitched::convex_parts(&r.outline)
                .into_iter()
                .map(shrink)
                .collect()
        } else {
            Vec::new()
        };
        match r.finishes.floor {
            FloorFinish::Oak | FloorFinish::Vinyl => {
                let old = pen.mesh.age >= 0.4 && r.finishes.floor == FloorFinish::Oak;
                let w = if old { 0.127 } else { 0.0826 };
                let rows = ((y1 - y0) / w).ceil() as usize;
                for i in 0..rows {
                    let (v0, v1) = (y0 + w * i as f64, (y0 + w * (i + 1) as f64).min(y1));
                    // a random start keeps end joints apart from row to row
                    let start = 1.4 * f64::from(pen.chance(i as u32 * 3 + 1));
                    // old boards are nailed to the joists, and end on one
                    let nailed = |l: f64| if old { (l / NAILS).ceil() * NAILS } else { l };
                    let mut u = x0 - nailed(start);
                    let mut k = 0;
                    while u < x1 {
                        k += 1;
                        let len =
                            nailed(0.55 + 1.5 * f64::from(pen.chance((i * 131 + k * 17) as u32)));
                        // a floor layer runs the last board on rather than end on an offcut
                        let end = if x1 - (u + len) < 0.10 { x1 } else { u + len };
                        let (a, z) = (u.max(x0), end);
                        u = end;
                        if z - a < 0.02 {
                            continue;
                        }
                        if slant {
                            for q in &parts {
                                let t = pitched::common(&rect(a, v0, z - 0.0003, v1 - 0.0003), q);
                                if signed_area(&t) > 1e-4 {
                                    let t: Vec<P> = t.iter().map(|p| p.map(|v| v as f32)).collect();
                                    pen.prism(Look::Varnish, sch.oak, &t, deck, 0.0);
                                }
                            }
                            continue;
                        }
                        for (a, z) in around(a, z, v0, v1, &holes) {
                            if r.contains([(a + z) / 2.0, (v0 + v1) / 2.0]) {
                                pen.block(
                                    if old { Look::Floorboard } else { Look::Varnish },
                                    sch.oak,
                                    [a as f32, v0 as f32, deck],
                                    [z as f32 - 0.0003, v1 as f32 - 0.0003, 0.0],
                                    0.0011,
                                );
                            }
                        }
                    }
                }
            }
            FloorFinish::Tile => {
                pen.block(
                    Look::Concrete,
                    [0.50, 0.49, 0.46],
                    [x0 as f32, y0 as f32, deck],
                    [x1 as f32, y1 as f32, -0.0018],
                    0.0,
                );
                let small = r.kind == RoomKind::Bathroom;
                let (tw, th) = if small { (0.61, 0.305) } else { (0.457, 0.457) };
                let tint = if small {
                    [0.62, 0.61, 0.58]
                } else {
                    [0.36, 0.345, 0.32]
                };
                let (n, k) = (
                    ((x1 - x0) / tw).ceil() as i32 + 1,
                    ((y1 - y0) / th).ceil() as i32,
                );
                for j in 0..k {
                    for i in 0..n {
                        let shift = if small {
                            f64::from(j % 3) * tw / 3.0
                        } else {
                            0.0
                        };
                        let (a, v) = (x0 + tw * f64::from(i) - shift, y0 + th * f64::from(j));
                        let (p, q) = (
                            [a.max(x0), v],
                            [(a + tw - 0.003).min(x1), (v + th - 0.003).min(y1)],
                        );
                        if q[0] - p[0] > 0.01
                            && q[1] - p[1] > 0.01
                            && r.contains([(p[0] + q[0]) / 2.0, (p[1] + q[1]) / 2.0])
                        {
                            pen.block(
                                Look::Tile,
                                tint,
                                [p[0] as f32, p[1] as f32, -0.010],
                                [q[0] as f32, q[1] as f32, 0.0],
                                0.0013,
                            );
                        }
                    }
                }
            }
            FloorFinish::Carpet => {
                pen.block(
                    Look::Carpet,
                    [0.50, 0.46, 0.39],
                    [x0 as f32, y0 as f32, deck],
                    [x1 as f32, y1 as f32, 0.004],
                    0.003,
                );
            }
            FloorFinish::Bare => {
                pen.block(
                    Look::Concrete,
                    [0.40, 0.39, 0.37],
                    [x0 as f32, y0 as f32, deck],
                    [x1 as f32, y1 as f32, 0.0],
                    0.0,
                );
            }
        }
    }
}

/// Lap boards with their real wedge profile, cut around the openings.
pub(crate) fn siding(b: &Building, s: usize, w: usize, m: &mut HouseMesh) {
    let st = &b.storeys[s];
    let wall = &st.walls[w];
    if !wall.is_exterior() {
        return;
    }
    let sch = scheme(b);
    let len = wall.length() as f32;
    // boards run to the corner boards at outside corners and to the wall at inside ones
    let end = |c: P2, start: bool| -> f32 {
        let d = [
            (wall.b[0] - wall.a[0]) / wall.length(),
            (wall.b[1] - wall.a[1]) / wall.length(),
        ];
        for o in st.walls.iter().filter(|o| o.id != wall.id) {
            let same = |a: P2| (a[0] - c[0]).abs() < 1e-4 && (a[1] - c[1]).abs() < 1e-4;
            let far = if same(o.a) {
                o.b
            } else if same(o.b) {
                o.a
            } else {
                continue;
            };
            let v = [far[0] - c[0], far[1] - c[1]];
            // wall leaving to the weather side makes an inside corner
            let right = v[0] * d[1] - v[1] * d[0];
            if o.is_exterior() && right.abs() > 1e-3 {
                let l = v[0].hypot(v[1]);
                let turn = -(v[0] * d[0] + v[1] * d[1]) / l * if start { -1.0 } else { 1.0 };
                // half the turn: 1 at a square corner
                let k = ((1.0 + turn) / (1.0 - turn)).max(0.0).sqrt() as f32;
                return if right > 0.0 {
                    -(HALF + 0.012) * k
                } else {
                    HALF * k
                };
            }
            if right > 1e-3 {
                return -0.057 - 0.012;
            }
        }
        0.0
    };
    let (u0, u1) = (-end(wall.a, true), len + end(wall.b, false));
    let base = if s == 0 { -0.39 } else { 0.0 };
    let (lo, hi) = (st.elevation + base, st.elevation + st.height);
    let show = 0.127;
    let first = (lo / show).ceil() as i64;
    let last = ((hi / show).ceil() as i64) - 1;
    let mut pen = wall_pen(b, s, w, m);
    let bands = victorian::belts(b, s);
    for q in &bands {
        victorian::belt(&mut pen, wall, [u0, u1], q, &sch);
    }
    // starter strip and boards; heights are on one grid for the whole house
    for row in first..=last {
        let z0 = (row as f64 * show - st.elevation) as f32;
        let z1 = z0 + show as f32 + 0.028;
        if bands.iter().any(|q| z0 + 0.03 > q[0] && z0 + 0.03 < q[1]) {
            continue;
        }
        // back leans on the sheathing, the butt stands on the board below
        let depth = |z: f32, face: bool| {
            let t = (z - z0) / (z1 - z0);
            let lean = 0.011 * (1.0 - t);
            -HALF - lean - if face { 0.011 } else { 0.0 }
        };
        let mut u = u0;
        let mut k = 0;
        while u < u1 - 0.01 {
            let step = if k == 0 {
                0.9 + 2.7 * pen.chance(row as u32 * 7 + 1)
            } else {
                3.66
            };
            let e = if u1 - u - step < 0.4 {
                u1
            } else {
                (u + step).min(u1)
            };
            k += 1;
            // cut the board by the openings: full height beside them, strips above and below
            let mut cuts = vec![u, e];
            let trim = 0.092;
            let holes: Vec<[f32; 4]> = wall
                .openings
                .iter()
                .map(|o| {
                    let (a, z) = (
                        (o.along - o.width / 2.0) as f32 - trim,
                        (o.along + o.width / 2.0) as f32 + trim,
                    );
                    let (p, q) = (
                        o.sill as f32 - if o.sill > 0.05 { 0.055 } else { 1.0 },
                        (o.sill + o.height) as f32 + 0.14,
                    );
                    [a, z, p, q]
                })
                .filter(|h| h[2] < z1 && h[3] > z0 && h[0] < e && h[1] > u)
                .collect();
            for h in &holes {
                cuts.extend(h[..2].iter().filter(|&&c| c > u + 0.005 && c < e - 0.005));
            }
            cuts.sort_by(f32::total_cmp);
            for c in cuts.windows(2) {
                let mid = (c[0] + c[1]) / 2.0;
                let mut bands = vec![(z0, z1)];
                for h in holes.iter().filter(|h| mid > h[0] && mid < h[1]) {
                    bands = bands
                        .into_iter()
                        .flat_map(|(p, q)| [(p, q.min(h[2])), (p.max(h[3]), q)])
                        .filter(|(p, q)| q - p > 0.004)
                        .collect();
                }
                for (p, q) in bands {
                    let y = [
                        [depth(p, false), p],
                        [depth(p, true), p],
                        [depth(q, true), q],
                        [depth(q, false), q],
                    ];
                    pen.mould(
                        Look::Siding,
                        sch.siding,
                        &y,
                        c[0],
                        c[1] - 0.0015,
                        [[0.0; 2]; 2],
                    );
                }
            }
            u = e;
        }
    }
}

/// Brick chimney outside a gable wall, where no window is in the way: wide at the hearth,
/// shouldered in above it, and well clear of the ridge.
pub(crate) fn chimney(b: &Building, m: &mut HouseMesh) {
    let Some(st) = b.storeys.first() else { return };
    let (lo, hi, _) = b.extent();
    let top_wall = b.storeys.last().map_or(0.0, |s| s.elevation + s.height);
    let sides = [(hi[0], 1.0f64), (lo[0], -1.0)];
    for (x, s) in sides {
        // free stretch of this side of the house, on every floor
        let free =
            |y: f64| {
                b.storeys.iter().all(|st| {
                    let on = |w: &&Wall| {
                        w.is_exterior() && (w.a[0] - x).abs() < 1e-3 && (w.b[0] - x).abs() < 1e-3
                    };
                    let there =
                        st.walls.iter().filter(on).any(|w| {
                            w.a[1].min(w.b[1]) < y - 0.75 && w.a[1].max(w.b[1]) > y + 0.75
                        }) || st
                            .walls
                            .iter()
                            .filter(on)
                            .map(|w| (w.a[1] - w.b[1]).abs())
                            .sum::<f64>()
                            > 1.5
                            && st
                                .walls
                                .iter()
                                .filter(on)
                                .map(|w| w.a[1].min(w.b[1]))
                                .fold(f64::MAX, f64::min)
                                < y - 0.75
                            && st
                                .walls
                                .iter()
                                .filter(on)
                                .map(|w| w.a[1].max(w.b[1]))
                                .fold(f64::MIN, f64::max)
                                > y + 0.75;
                    there
                        && st.walls.iter().filter(on).all(|w| {
                            w.openings
                                .iter()
                                .all(|o| (w.at(o.along, 0.0)[1] - y).abs() > o.width / 2.0 + 0.86)
                        })
                })
            };
        let mid = (lo[1] + hi[1]) / 2.0;
        let spot = (0..80)
            .map(|k| mid + 0.08 * f64::from((k + 1) / 2) * if k % 2 == 0 { 1.0 } else { -1.0 })
            .find(|&y| free(y));
        let Some(y) = spot else { continue };
        let ridge = b
            .roofs
            .iter()
            .map(|r| {
                let (a, z) = bounds(&r.outline);
                let half = (z[0] - a[0]).min(z[1] - a[1]) / 2.0;
                r.base + half * r.pitch
            })
            .fold(top_wall, f64::max) as f32;
        let sch = scheme(b);
        let own = Owner {
            storey: b.storeys.len() as u16,
            ..Owner::default()
        };
        let mut p = Pen::new(
            m,
            at([x + s * (f64::from(HALF) + 0.27), y], 0.0),
            if s > 0.0 { 0.0 } else { PI },
            own,
            4711,
        );
        let shoulder = (st.elevation + st.height) as f32 + 0.1;
        let clay = sch.clay;
        masonry::stack(&mut p, &clay, 0.60, 1.46, [-0.10, shoulder], 501);
        // sloping shoulders of stone
        for e in [-1.0f32, 1.0] {
            let mut q = p.within(Vec3::ZERO, Quat::from_rotation_z(FRAC_PI_2));
            plate(
                &mut q,
                Look::Stone,
                masonry::LIMESTONE,
                &[
                    [e * 0.75, shoulder - 0.008],
                    [e * 0.77, shoulder + 0.035],
                    [e * 0.40, shoulder + 0.44],
                    [e * 0.38, shoulder - 0.008],
                ],
                -0.325,
                0.30,
            );
        }
        masonry::chimney(
            &mut p,
            &clay,
            0.60,
            0.80,
            [shoulder - 0.05, ridge + 1.05],
            601,
        );
        return;
    }
}

/// White boards that cover the ends of the siding at outside corners, from the foundation to
/// the roof, and a water table along the bottom.
pub(crate) fn corner_boards(b: &Building, m: &mut HouseMesh) {
    let Some(g) = b.storeys.first() else { return };
    let clad = scheme(b).cladding;
    if clad == Cladding::Brick {
        return;
    }
    let mut done: Vec<P2> = Vec::new();
    for st in &b.storeys {
        for outline in &st.outlines {
            let n = outline.len();
            for i in 0..n {
                let c = outline[i];
                if done
                    .iter()
                    .any(|d| (d[0] - c[0]).abs() + (d[1] - c[1]).abs() < 1e-3)
                {
                    continue;
                }
                let (p, q) = (outline[(i + n - 1) % n], outline[(i + 1) % n]);
                let unit = |a: P2, b: P2| {
                    let l = (b[0] - a[0]).hypot(b[1] - a[1]);
                    [(b[0] - a[0]) / l, (b[1] - a[1]) / l]
                };
                let (din, dout) = (unit(p, c), unit(c, q));
                if din[0] * dout[1] - din[1] * dout[0] < 0.5 {
                    continue;
                }
                // heights at which all four surroundings are outside
                let free = |s: &Storey| {
                    let probe = [
                        c[0] + (din[0] - dout[0]) * 0.2,
                        c[1] + (din[1] - dout[1]) * 0.2,
                    ];
                    let l = [
                        c[0] - dout[0] * 0.2 - din[0] * 0.2,
                        c[1] - dout[1] * 0.2 - din[1] * 0.2,
                    ];
                    let r = [
                        c[0] + dout[0] * 0.2 + din[0] * 0.2,
                        c[1] + dout[1] * 0.2 + din[1] * 0.2,
                    ];
                    let inside_any = |p: P2| s.outlines.iter().any(|o| inside(o, p));
                    s.outlines.iter().any(|o| {
                        inside(
                            o,
                            [
                                c[0] - (din[0] - dout[0]) * 0.2,
                                c[1] - (din[1] - dout[1]) * 0.2,
                            ],
                        )
                    }) && !inside_any(probe)
                        && !inside_any(l)
                        && !inside_any(r)
                };
                let levels: Vec<&Storey> = b.storeys.iter().filter(|s| free(s)).collect();
                let (Some(a), Some(z)) = (levels.first(), levels.last()) else {
                    continue;
                };
                done.push(c);
                let z0 = if a.elevation == g.elevation {
                    a.elevation - 0.33
                } else {
                    a.elevation
                };
                let z1 = z.elevation + z.height + 0.05;
                let own = Owner {
                    storey: 0,
                    ..Owner::default()
                };
                let yaw = dout[1].atan2(dout[0]) as f32;
                let mut pen = Pen::new(m, at(c, 0.0), yaw, own, i as u32 + 77);
                // X along the outgoing wall, Y into the house; the corner is at the origin
                let (h, t, w) = (HALF, 0.032, 0.115);
                // a brick front covers one of the two boards
                let brick = |d: P2| clad == Cladding::BrickFront && d[0] > 0.9;
                if !brick(dout) {
                    pen.block(
                        Look::Paint,
                        WHITE,
                        [-h - if brick(din) { 0.0 } else { t }, -h - t, z0 as f32],
                        [-h + w, -h, z1 as f32],
                        0.002,
                    );
                }
                if !brick(din) {
                    pen.block(
                        Look::Paint,
                        WHITE,
                        [-h - t, -h, z0 as f32],
                        [-h, -h + w, z1 as f32],
                        0.002,
                    );
                }
            }
        }
    }
}

/// Polygon in (X, Z) with a thickness from `y0` to `y1`.
pub fn plate(p: &mut Pen, look: Look, color: [f32; 3], outline: &[P], y0: f32, y1: f32) {
    let ring: Vec<P> = outline.iter().map(|q| [-q[0], q[1]]).collect();
    p.within(Vec3::ZERO, Quat::from_rotation_z(FRAC_PI_2))
        .mould(look, color, &ring, y0, y1, [[0.0; 2]; 2]);
}

/// Oak treads with nosings, white risers, skirt boards, turned balusters, newels and rails.
#[allow(clippy::too_many_lines)]
pub(crate) fn stairs(b: &Building, s: usize, i: usize, m: &mut HouseMesh) {
    let st = &b.storeys[s];
    let stair = &st.stairs[i];
    let sch = scheme(b);
    let (wood, stain) = joinery(b);
    let old = b.era == Era::Victorian;
    // rails and posts
    let post = if old { stain } else { sch.oak };
    let hw = stair.width as f32 / 2.0;
    let (run, rise) = (stair.run as f32, stair.rise as f32);
    let mut z = st.elevation;
    for (fi, f) in stair.flights.iter().enumerate() {
        let (p, q) = (f[0], f[f.len() - 1]);
        let len = (q[0] - p[0]).hypot(q[1] - p[1]);
        let n = (len / stair.run).round().max(1.0) as usize;
        let d = [(q[0] - p[0]) / len, (q[1] - p[1]) / len];
        let room = st.rooms.iter().find(|r| r.contains(p));
        let own = Owner {
            storey: s as u16,
            room: room.map_or(Id::NONE, |r| r.id),
            ..Owner::default()
        };
        // a side is open when the room goes on past it
        let mid = [(p[0] + q[0]) / 2.0, (p[1] + q[1]) / 2.0];
        let open = |side: f64| {
            let o = side * (stair.width / 2.0 + 0.25);
            room.is_some_and(|r| r.contains([mid[0] - d[1] * o, mid[1] + d[0] * o]))
        };
        let mut pen = Pen::new(
            m,
            at(p, z),
            d[1].atan2(d[0]) as f32,
            own,
            stair.id.0 as u32 ^ fi as u32,
        );
        let last = fi + 1 == stair.flights.len();
        let sides = [(-1.0f32, open(-1.0)), (1.0, open(1.0))];
        let edge = |side: usize| sides[side].0 * (hw + if sides[side].1 { 0.030 } else { 0.0 });
        for k in 0..n {
            let (x0, top) = (run * k as f32, rise * (k + 1) as f32);
            pen.block(
                Look::Varnish,
                sch.oak,
                [x0 - 0.028, edge(0), top - 0.027],
                [x0 + run + 0.012, edge(1), top],
                0.009,
            );
            pen.block(
                wood,
                stain,
                [x0, -hw, top - rise],
                [x0 + 0.018, hw, top - 0.027],
                0.0,
            );
            // carpet runner held by brass rods
            if fi == 0 || stair.flights.len() > 1 {
                let rw = hw - 0.17;
                let wine = [
                    [0.20, 0.032, 0.036],
                    [0.045, 0.070, 0.115],
                    [0.055, 0.090, 0.062],
                ][if old { 0 } else { (b.seed % 3) as usize }];
                let nose = 0.028 + 0.006;
                let path = [
                    [x0 - 0.004, top - rise + 0.004],
                    [x0 - 0.006, top - 0.040],
                    [x0 - nose, top - 0.030],
                    [x0 - nose - 0.001, top - 0.010],
                    [x0 - nose + 0.010, top + 0.004],
                    [x0 + 0.04, top + 0.006],
                    [x0 + run - 0.008, top + 0.005],
                ];
                for (a, z, c) in [
                    (-rw, rw, wine),
                    (-rw + 0.045, -rw + 0.075, [0.55, 0.43, 0.24]),
                    (rw - 0.075, rw - 0.045, [0.55, 0.43, 0.24]),
                ] {
                    let up = if c == wine { 0.0 } else { 0.0012 };
                    let rows: Vec<Vec<Vec3>> = (0..=8)
                        .map(|i| {
                            path.iter()
                                .map(|q| {
                                    Vec3::new(q[0] - up, z + (a - z) * i as f32 / 8.0, q[1] + up)
                                })
                                .collect()
                        })
                        .collect();
                    pen.cloth(Look::Carpet, c, &rows, 0.007);
                }
                pen.bar(
                    Look::Brass,
                    craft::BRASS,
                    [x0 - 0.014, -rw - 0.035, top - rise + 0.014],
                    [x0 - 0.014, rw + 0.035, top - rise + 0.014],
                    0.0055,
                    10,
                );
                for e in [-1.0f32, 1.0] {
                    pen.cushion(
                        Look::Brass,
                        craft::BRASS,
                        [x0 - 0.024, e * (rw + 0.043) - 0.010, top - rise + 0.004],
                        [x0 - 0.004, e * (rw + 0.043) + 0.010, top - rise + 0.024],
                        1.0,
                    );
                }
            }
            // scotia under the nosing
            pen.block(
                wood,
                stain,
                [x0 - 0.012, -hw, top - 0.041],
                [x0, hw, top - 0.027],
                0.005,
            );
        }
        if last {
            let (x0, top) = (run * n as f32, rise * (n + 1) as f32);
            pen.block(
                wood,
                stain,
                [x0, -hw, top - rise],
                [x0 + 0.018, hw, top - 0.027],
                0.0,
            );
            pen.block(
                Look::Varnish,
                sch.oak,
                [x0 - 0.028, edge(0), top - 0.027],
                [x0 + 0.075, edge(1), top],
                0.009,
            );
        }
        let end = run * n as f32;
        let slope = rise / run;
        for (side, is_open) in sides {
            // skirt follows the steps on the open side and the slope along a wall
            let mut poly: Vec<P> = Vec::new();
            if is_open {
                poly.push([0.0, 0.0]);
                for k in 0..n {
                    let (x0, top) = (run * k as f32, rise * (k + 1) as f32 - 0.027);
                    poly.push([x0, top]);
                    poly.push([x0 + run, top]);
                }
                poly.push([end, end * slope - 0.12]);
                poly.push([0.24 / slope, 0.0]);
            } else {
                poly.extend([
                    [0.0, 0.0],
                    [0.0, rise + 0.10],
                    [end, end * slope + rise + 0.10],
                    [end, end * slope - 0.10],
                    [0.20 / slope, 0.0],
                ]);
            }
            let y = side * hw;
            plate(&mut pen, wood, stain, &poly, y - 0.010, y + 0.010);
            if is_open {
                // closed underneath: the wall of the closet below the stair
                let wall = room.map_or([0.8; 3], |r| r.finishes.wall);
                let clear = [0.24 / slope + 0.02, end];
                let top = |x: f32| x * slope - 0.13;
                if !old {
                    plate(
                        &mut pen,
                        Look::Wall,
                        wall,
                        &[
                            [clear[0] + 0.2, 0.0],
                            [clear[1], 0.0],
                            [clear[1], top(clear[1])],
                            [clear[0] + 0.2, top(clear[0] + 0.2)],
                        ],
                        y - side * 0.013,
                        y,
                    );
                }
                let mut base = pen.within(
                    Vec3::new(0.0, y, 0.0),
                    Quat::from_rotation_z(if side > 0.0 { 0.0 } else { PI }),
                );
                let (a, z) = (clear[0] + 0.02, clear[1] - 0.004);
                let (a, z) = if side > 0.0 { (a, z) } else { (-z, -a) };
                base.mould(wood, stain, &BASE, a, z, [[0.0; 2]; 2]);
                if old {
                    // panels all the way down, on the side of the room
                    let (from, to) = (clear[0] + 0.2, clear[1]);
                    if side > 0.0 {
                        let mut q =
                            pen.within(Vec3::new(from + to, y, 0.0), Quat::from_rotation_z(PI));
                        victorian::spandrel(&mut q, [from, to], |x| top(from + to - x), stain);
                    } else {
                        let mut q = pen.within(Vec3::new(0.0, y, 0.0), Quat::IDENTITY);
                        victorian::spandrel(&mut q, [from, to], top, stain);
                    }
                }
                // the railing
                let ry = side * (hw - 0.035);
                let height = 0.90;
                let line = |x: f32| (x / run + 1.0) * rise;
                let scroll = fi == 0 && !old;
                for k in 0..n {
                    let top = rise * (k + 1) as f32;
                    for j in 0..3 {
                        let x = run * (k as f32 + 0.17 + j as f32 / 3.0);
                        if k == 0 && j < 1 {
                            continue;
                        }
                        craft::baluster(
                            &mut pen,
                            [x, ry, top],
                            line(x) + height - 0.022 - top,
                            j,
                            (wood, stain),
                        );
                    }
                    // carved scroll under the end of the tread
                    let x0 = run * k as f32;
                    let c: Vec<P> = craft::step_bracket(run, rise)
                        .iter()
                        .map(|q| [x0 + 0.004 + q[0], top - 0.029 + q[1]])
                        .collect();
                    plate(
                        &mut pen,
                        wood,
                        stain,
                        &c,
                        (y + side * 0.010).min(y + side * 0.019),
                        (y + side * 0.010).max(y + side * 0.019),
                    );
                    let eye =
                        Vec3::new(x0 + run * 0.23, y + side * 0.018, top - 0.029 - rise * 0.30);
                    pen.within(eye, Quat::from_rotation_x(-side * FRAC_PI_2))
                        .lathe(
                            wood,
                            stain,
                            [0.0; 3],
                            &[
                                [0.020, 0.0],
                                [0.019, 0.005],
                                [0.012, 0.006],
                                [0.010, 0.010],
                                [0.0, 0.013],
                            ],
                            18,
                        );
                }
                if scroll {
                    let c = craft::scroll_rail(
                        &mut pen,
                        ry,
                        side,
                        [0.02, end - 0.04],
                        |x| line(x) + height,
                        sch.oak,
                    );
                    // the first step swells out under the scroll and carries a ring of balusters
                    let mut q = pen.within(Vec3::new(c.x + 0.02, c.y, 0.0), Quat::IDENTITY);
                    craft::slab(
                        &mut q,
                        Look::Varnish,
                        sch.oak,
                        [0.205, 0.205],
                        0.205,
                        &[
                            [0.010, rise - 0.027],
                            [0.0, rise - 0.020],
                            [0.0, rise - 0.008],
                            [0.009, rise],
                        ],
                    );
                    craft::slab(
                        &mut q,
                        wood,
                        stain,
                        [0.172, 0.172],
                        0.172,
                        &[
                            [0.0, 0.0],
                            [0.0, rise - 0.045],
                            [-0.010, rise - 0.034],
                            [-0.012, rise - 0.027],
                        ],
                    );
                    craft::slab(
                        &mut q,
                        wood,
                        stain,
                        [0.184, 0.184],
                        0.184,
                        &[[0.0, 0.0], [0.0, 0.085], [0.010, 0.100]],
                    );
                    let level = c.z - rise;
                    for k in 0..7 {
                        let a = -side * FRAC_PI_2 - side * (0.45 + 0.80 * k as f32);
                        craft::baluster(
                            &mut pen,
                            [c.x + 0.112 * a.cos(), c.y + 0.112 * a.sin(), rise],
                            level - 0.022,
                            k,
                            (wood, stain),
                        );
                    }
                    craft::newel(&mut pen, [c.x, c.y, rise], level - 0.024, sch.oak, false);
                } else {
                    if old {
                        victorian::newel(
                            &mut pen,
                            [0.01, ry, 0.0],
                            height + rise + 0.24,
                            stain,
                            fi == 0,
                        );
                    } else {
                        craft::newel(&mut pen, [0.06, ry, rise], height + 0.20, sch.oak, true);
                    }
                    handrail(
                        &mut pen,
                        [0.10, ry, line(0.10) + height],
                        [end - 0.04, ry, line(end - 0.04) + height],
                        post,
                    );
                }
                // the guard rail of the floor above brings its own post
                if !last || b.storeys.len() == s + 1 {
                    craft::newel(
                        &mut pen,
                        [end + 0.03, ry, rise * (n + 1) as f32],
                        1.16,
                        post,
                        true,
                    );
                }
            }
        }
        z += stair.rise * n as f64;
        if !last {
            let next = stair.flights[fi + 1][0];
            z += stair.rise;
            let (lo, hi) = bounds(&[q, next]);
            let w = stair.width / 2.0;
            let (y0, y1) = if d[1] > 0.5 {
                (q[1], q[1] + stair.width)
            } else {
                (q[1] - stair.width, q[1])
            };
            let mut l = Pen::new(m, at([0.0; 2], z), 0.0, own, 5);
            l.block(
                Look::Varnish,
                sch.oak,
                [(lo[0] - w) as f32, y0 as f32, -0.027],
                [(hi[0] + w) as f32, y1 as f32, 0.0],
                0.006,
            );
            l.block(
                wood,
                stain,
                [(lo[0] - w) as f32, y0 as f32, -0.22],
                [(hi[0] + w) as f32, y1 as f32, -0.027],
                0.0,
            );
        }
    }
    well(b, s, stair, m, &sch);
}

/// Guard rail and fascia around the hole in the floor above.
fn well(b: &Building, s: usize, stair: &Stair, m: &mut HouseMesh, sch: &Scheme) {
    let Some(up) = b.storeys.get(s + 1) else {
        return;
    };
    let (lo, hi) = bounds(&stair.hole);
    let Some(room) = up.rooms.iter().find(|r| {
        r.contains([lo[0] - 0.15, (lo[1] + hi[1]) / 2.0])
            || r.contains([hi[0] + 0.15, (lo[1] + hi[1]) / 2.0])
    }) else {
        return;
    };
    let own = Owner {
        storey: s as u16 + 1,
        room: room.id,
        ..Owner::default()
    };
    let (wood, stain) = joinery(b);
    let old = b.era == Era::Victorian;
    let post = if old { stain } else { sch.oak };
    let depth = b.construction.floor().depth as f32;
    let f = stair.flights.last().map_or([0.0; 2], |f| f[f.len() - 1]);
    let corners = [lo, [hi[0], lo[1]], hi, [lo[0], hi[1]]];
    for k in 0..4 {
        let (p, q) = (corners[k], corners[(k + 1) % 4]);
        let len = (q[0] - p[0]).hypot(q[1] - p[1]);
        let yaw = (q[1] - p[1]).atan2(q[0] - p[0]);
        // X along the edge, Y towards the hole
        let mut pen = Pen::new(m, at(p, up.elevation), yaw as f32, own, k as u32 + 900);
        let mid = [(p[0] + q[0]) / 2.0, (p[1] + q[1]) / 2.0];
        let out = [mid[0] + yaw.sin() * 0.2, mid[1] - yaw.cos() * 0.2];
        let arrives = (f[0] - mid[0]).hypot(f[1] - mid[1]) < stair.width * 0.5;
        let l = len as f32;
        pen.block(
            wood,
            stain,
            [0.0, -0.002, -depth - 0.012],
            [l, 0.012, -0.027],
            0.001,
        );
        if arrives || !room.contains(out) {
            continue;
        }
        pen.block(
            Look::Varnish,
            sch.oak,
            [-0.02, -0.10, -0.022],
            [l + 0.02, 0.028, 0.004],
            0.008,
        );
        let y = -0.045;
        let n = (l / 0.115).round();
        for i in 1..n as usize {
            craft::baluster(
                &mut pen,
                [l * i as f32 / n, y, 0.004],
                0.925,
                i,
                (wood, stain),
            );
        }
        handrail(&mut pen, [0.0, y, 0.955], [l, y, 0.955], post);
        for x in [0.0, l] {
            if old {
                victorian::newel(&mut pen, [x, y, 0.004], 1.10, stain, false);
            } else {
                craft::newel(&mut pen, [x, y, 0.004], 1.13, sch.oak, true);
            }
        }
    }
}

fn handrail(p: &mut Pen, a: [f32; 3], b: [f32; 3], oak: [f32; 3]) {
    let (a, b) = (Vec3::from(a), Vec3::from(b));
    let d = b - a;
    let turn = Quat::from_rotation_y(-(d.z / d.truncate().length()).atan());
    const RAIL: [P; 14] = [
        [-0.020, -0.028],
        [0.020, -0.028],
        [0.020, -0.018],
        [0.026, -0.008],
        [0.031, 0.004],
        [0.030, 0.016],
        [0.022, 0.025],
        [0.010, 0.029],
        [-0.010, 0.029],
        [-0.022, 0.025],
        [-0.030, 0.016],
        [-0.031, 0.004],
        [-0.026, -0.008],
        [-0.020, -0.018],
    ];
    p.within(a, turn)
        .mould(Look::Varnish, oak, &RAIL, 0.0, d.length(), [[0.0; 2]; 2]);
}
