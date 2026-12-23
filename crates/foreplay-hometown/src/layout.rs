// SPDX-License-Identifier: MPL-2.0
//! Floor plans for apartments, offices, shops, hotels, schools and a simple town house.
//!
//! Every storey is a hall with rooms on both sides and a core (stairs, lift, toilets) that sits
//! in the same place on all storeys. Walls are never drawn by hand: [`rewall`] derives them, and
//! the doors and windows in them, from the room outlines, so any edit of the rooms stays sound.

use crate::furnish;
use crate::model::*;
use serde::{Deserialize, Serialize};

/// Everything a person decides about a whole building.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Brief {
    pub usage: Usage,
    /// Along X and Y, metres to the wall centrelines. The front faces -Y.
    pub width: f64,
    pub depth: f64,
    pub storeys: u32,
    pub storey_height: f64,
    /// Rooms wanted on each storey besides hall and core; `None` picks by usage.
    pub rooms: Option<u32>,
    pub layout: FloorLayout,
    pub construction: Construction,
    pub furnished: bool,
    pub seed: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FloorLayout {
    /// Rooms on both sides of the hall.
    #[default]
    Cellular,
    /// One big room along the front, small rooms along the back.
    Open,
}

impl Brief {
    #[must_use]
    pub fn new(usage: Usage) -> Self {
        let b = |width, depth, storeys, storey_height, layout, construction| Self {
            usage,
            width,
            depth,
            storeys,
            storey_height,
            rooms: None,
            layout,
            construction,
            furnished: true,
            seed: 1,
        };
        use Construction::{ConcreteFrame, SteelFrame, TimberFrame};
        use FloorLayout::{Cellular, Open};
        match usage {
            Usage::House => b(11.0, 8.6, 2, 2.75, Cellular, TimberFrame),
            Usage::Apartments => b(24.0, 14.0, 4, 3.0, Cellular, ConcreteFrame),
            Usage::Office => b(27.0, 15.0, 6, 3.9, Open, SteelFrame),
            Usage::Shop => b(16.0, 12.0, 2, 3.8, Open, ConcreteFrame),
            Usage::Hotel => b(30.0, 14.0, 5, 3.2, Cellular, ConcreteFrame),
            Usage::School => b(36.0, 16.0, 2, 3.8, Cellular, ConcreteFrame),
            Usage::Townhouse => crate::townhouse::settle(&b(7.08, 7.7, 3, 3.275, Cellular, TimberFrame)),
        }
    }
}

/// What will be built when this is asked for.
#[must_use]
pub fn settled(b: &Brief) -> Brief {
    if b.usage == Usage::Townhouse { crate::townhouse::settle(b) } else { *b }
}

/// Plans, walls and furnishes a building.
#[must_use]
pub fn plan(brief: &Brief) -> Building {
    let b = Brief {
        width: brief.width.clamp(if brief.usage == Usage::Townhouse { 4.7 } else { 6.0 }, 120.0),
        depth: brief.depth.clamp(6.0, 60.0),
        storeys: brief.storeys.clamp(1, 60),
        storey_height: brief.storey_height.clamp(2.4, 8.0),
        ..*brief
    };
    let row = b.usage == Usage::Townhouse;
    let b = settled(&b);
    let plinth = if row { crate::townhouse::FLOOR } else if b.construction == Construction::TimberFrame { 0.45 } else { 0.15 };
    let mut out = Building {
        name: format!("{} {}", b.usage.name(), b.seed),
        usage: b.usage,
        construction: b.construction,
        seed: b.seed,
        ..Default::default()
    };
    for s in 0..b.storeys {
        let mut st = Storey {
            elevation: plinth + f64::from(s) * b.storey_height,
            height: b.storey_height,
            outlines: vec![rect(0.0, 0.0, b.width, b.depth)],
            ..Default::default()
        };
        plan_storey(&b, s, &mut st);
        out.storeys.push(st);
    }
    let top = plinth + f64::from(b.storeys) * b.storey_height;
    let timber = b.construction == Construction::TimberFrame;
    out.roofs.push(Roof {
        id: Id::of(&[b.seed, 0x700f]),
        outline: rect(0.0, 0.0, b.width, b.depth),
        base: top,
        shape: if timber { RoofShape::Gable } else { RoofShape::Flat { parapet: 0.9 } },
        pitch: 0.65,
        eaves: if timber { 0.45 } else { 0.0 },
    });
    if row {
        // attic and chimneys come with the brickwork
        out.roofs.clear();
    }
    for s in 0..out.storeys.len() {
        if row {
            crate::townhouse::part_rooms(&mut out, s);
        }
        rewall(&mut out, s);
        if b.furnished {
            furnish::furnish_storey(&mut out, s);
        }
    }
    out
}

/// Hall width by usage.
fn hall_width(u: Usage) -> f64 {
    match u {
        Usage::House => 1.25,
        // the houses in a row are not deep
        Usage::Townhouse => 1.0,
        Usage::Shop | Usage::Apartments => 1.6,
        Usage::Office | Usage::Hotel => 1.8,
        Usage::School => 2.6,
    }
}

/// Kinds and relative widths for one band of a storey.
fn program(b: &Brief, storey: u32, front: bool, width: f64) -> Vec<(RoomKind, f64)> {
    use RoomKind as K;
    let ground = storey == 0;
    let share = |n: u32| -> usize {
        let n = n.max(1);
        (if front { n.div_ceil(2) } else { (n / 2).max(1) }) as usize
    };
    let repeat = |k: K, each: f64| -> Vec<(K, f64)> {
        let n = b.rooms.map_or(((width / each).round() as usize).max(1), share);
        vec![(k, 1.0); n]
    };
    let pick = |mut list: Vec<(K, f64)>, spare: K| -> Vec<(K, f64)> {
        if let Some(n) = b.rooms.map(share) {
            list.truncate(n);
            while list.len() < n {
                list.push((spare, 1.0));
            }
        }
        list
    };
    match (b.usage, ground, front) {
        (Usage::House | Usage::Townhouse, true, true) => {
            pick(vec![(K::Living, 1.5), (K::Dining, 1.0)], K::Office)
        }
        (Usage::House | Usage::Townhouse, true, false) => pick(vec![(K::Kitchen, 1.5), (K::Bathroom, 0.7)], K::Laundry),
        (Usage::House | Usage::Townhouse, false, true) => pick(vec![(K::Bedroom, 1.3), (K::Bedroom, 1.0)], K::Bedroom),
        (Usage::House | Usage::Townhouse, false, false) => pick(vec![(K::Bedroom, 1.3), (K::Bathroom, 0.8)], K::Closet),
        (Usage::Apartments, _, _) => {
            let mut v = Vec::new();
            for (i, _) in repeat(K::Living, 8.5).iter().enumerate() {
                let mut unit = vec![(K::Living, 1.35), (K::Kitchen, 0.8), (K::Bathroom, 0.65), (K::Bedroom, 1.1)];
                if i % 2 == 1 {
                    unit.reverse();
                }
                v.extend(unit);
            }
            v
        }
        (Usage::Office, true, true) => pick(
            vec![(K::Reception, 1.6), (K::Meeting, 0.9), (K::OpenOffice, 1.8)],
            K::Office,
        ),
        (Usage::Office, _, true) if b.layout == FloorLayout::Open => {
            pick(vec![(K::OpenOffice, 3.0), (K::Meeting, 0.85)], K::Office)
        }
        (Usage::Office, _, true) => repeat(K::Office, 3.6),
        (Usage::Office, _, false) => {
            let mut v = pick(
                vec![(K::BreakRoom, 1.1), (K::Office, 0.8), (K::Office, 0.8), (K::Server, 0.6), (K::Meeting, 1.1)],
                K::Office,
            );
            let turn = storey as usize % v.len();
            v.rotate_left(turn);
            v
        }
        (Usage::Shop, true, true) => vec![(K::SalesFloor, 1.0)],
        (Usage::Shop, true, false) => pick(vec![(K::Storage, 1.4), (K::BreakRoom, 1.0)], K::Storage),
        (Usage::Shop, false, _) => pick(vec![(K::Office, 1.0), (K::Storage, 1.0)], K::Office),
        (Usage::Hotel, true, true) => pick(
            vec![(K::Reception, 1.5), (K::Dining, 1.6), (K::Meeting, 1.0)],
            K::Office,
        ),
        (Usage::Hotel, _, _) => repeat(K::HotelRoom, 4.0),
        (Usage::School, _, true) => repeat(K::Classroom, 9.0),
        (Usage::School, _, false) => pick(
            vec![(K::Classroom, 1.6), (K::Office, 0.7), (K::BreakRoom, 0.9), (K::Storage, 0.6)],
            K::Classroom,
        ),
    }
}

fn plan_storey(b: &Brief, storey: u32, st: &mut Storey) {
    let hall = hall_width(b.usage);
    let (w, d) = (b.width, b.depth);
    // the front band is deeper; the back band must fit a stair (3.6 m)
    let back = ((d - hall) * if b.layout == FloorLayout::Open { 0.40 } else { 0.47 }).max(3.75);
    let y0 = d - back - hall;
    let y1 = d - back;
    let stairs = b.storeys > 1;
    let lift = stairs && !b.usage.is_house() && b.usage != Usage::Shop;
    let public = !b.usage.is_house() && b.usage != Usage::Apartments;
    // core widths, placed left of the middle in the back band
    let mut core: Vec<(RoomKind, f64)> = Vec::new();
    if stairs {
        core.push((RoomKind::StairHall, if b.usage.is_house() { 2.3 } else { 2.8 }));
    }
    if lift {
        core.push((RoomKind::Lift, 2.3));
    }
    if public && b.usage != Usage::Hotel || (b.usage == Usage::Hotel && storey == 0) {
        core.push((RoomKind::Toilets, if w > 20.0 { 4.2 } else { 3.0 }));
    }
    let core_w: f64 = core.iter().map(|c| c.1).sum();
    let core_x = if b.usage.is_house() { (w - core_w) * 0.42 } else { ((w - core_w) * 0.5).max(0.0) };
    let mut add = |kind: RoomKind, n: u64, x0: f64, y0: f64, x1: f64, y1: f64| {
        if x1 - x0 > 0.6 && y1 - y0 > 0.6 {
            st.rooms.push(Room {
                id: Id::of(&[b.seed, u64::from(storey), n]),
                kind,
                outline: rect(x0, y0, x1, y1),
                finishes: furnish::finishes(kind, b.usage, b.seed ^ n),
                ..Default::default()
            });
        }
    };
    let band = |list: Vec<(RoomKind, f64)>, x0: f64, x1: f64| -> Vec<(RoomKind, f64, f64)> {
        // rooms narrower than a door and a wall make no sense: drop from the end
        let mut list = list;
        while list.len() > 1 && (x1 - x0) / (list.len() as f64) < 1.7 {
            list.pop();
        }
        let sum: f64 = list.iter().map(|l| l.1).sum();
        let mut x = x0;
        list.iter()
            .map(|&(k, share)| {
                let w = (x1 - x0) * share / sum;
                let r = (k, x, x + w);
                x += w;
                r
            })
            .collect()
    };
    add(RoomKind::Hall, 1, 0.0, y0, w, y1);
    for (i, (k, a, c)) in band(program(b, storey, true, w), 0.0, w).into_iter().enumerate() {
        add(k, 100 + i as u64, a, 0.0, c, y0);
    }
    let mut x = core_x;
    for (i, &(k, cw)) in core.iter().enumerate() {
        add(k, 10 + i as u64, x, y1, x + cw, d);
        if k == RoomKind::StairHall {
            // stairs lead up from every storey but the last
            if storey + 1 < b.storeys {
                st.stairs.push(half_turn_stair(b, storey, [x, y1], cw));
            }
        }
        x += cw;
    }
    // what the core leaves free on both sides, shared out by width
    let list = program(b, storey, false, w - core_w);
    let (left, right) = (core_x, w - core_x - core_w);
    let split = if core_w == 0.0 {
        list.len()
    } else {
        ((list.len() as f64 * left / (left + right).max(1e-9)).round() as usize).min(list.len())
    };
    let (la, lb) = list.split_at(split);
    let mut n = 200;
    for (part, a, c) in [(la, 0.0, core_x), (lb, core_x + core_w, w)] {
        if c - a < 0.6 {
            continue;
        }
        let mut part = if part.is_empty() { vec![(RoomKind::Storage, 1.0)] } else { part.to_vec() };
        // nobody has a bathroom as large as a bedroom: it takes what it needs, another room the rest
        const BATH: f64 = 2.3;
        if b.usage.is_house() && b.rooms.is_none() && part.len() == 1 && part[0].0 == RoomKind::Bathroom && c - a > BATH + 1.9 {
            let spare = if storey > 0 && c - a > BATH + 2.5 { RoomKind::Bedroom } else { RoomKind::Laundry };
            part = vec![(RoomKind::Bathroom, BATH), (spare, c - a - BATH)];
        }
        for (k, xa, xb) in band(part, a, c) {
            add(k, n, xa, y1, xb, d);
            n += 1;
        }
    }
}

/// Up along the left side, landing at the back, up again along the right side.
fn half_turn_stair(b: &Brief, storey: u32, at: P2, room_width: f64) -> Stair {
    let clear = room_width - 0.24;
    let width = (clear - 0.1) / 2.0;
    let steps = ((b.storey_height / 0.18).ceil() as u32).div_ceil(2) * 2;
    let run = 0.26;
    let flight = f64::from(steps / 2 - 1) * run;
    let (x0, y0) = (at[0] + 0.12, at[1] + 0.35);
    let (xl, xr) = (x0 + width / 2.0, x0 + clear - width / 2.0);
    Stair {
        id: Id::of(&[b.seed, u64::from(storey), 0x57a1]),
        width,
        flights: vec![vec![[xl, y0], [xl, y0 + flight]], vec![[xr, y0 + flight], [xr, y0]]],
        rise: b.storey_height / f64::from(steps),
        run,
        hole: rect(x0, y0 + 0.2, x0 + clear, y0 + flight + width),
    }
}

/// Rebuilds the walls of a storey from its rooms. Walls between two untouched rooms keep their
/// doors and windows; new ones get fresh openings.
pub fn rewall(b: &mut Building, storey: usize) {
    let (usage, construction) = (b.usage, b.construction);
    let Some(st) = b.storeys.get_mut(storey) else { return };
    let old = std::mem::take(&mut st.walls);
    let mut walls: Vec<Wall> = Vec::new();
    for r in &st.rooms {
        let n = r.outline.len();
        for e in 0..n {
            let (p, q) = (r.outline[e], r.outline[(e + 1) % n]);
            let len = (q[0] - p[0]).hypot(q[1] - p[1]);
            if len < 1e-6 {
                continue;
            }
            let dir = [(q[0] - p[0]) / len, (q[1] - p[1]) / len];
            // cut where any other room has a corner on this edge
            let mut cuts = vec![0.0, len];
            for o in st.rooms.iter().filter(|o| o.id != r.id) {
                for c in &o.outline {
                    let v = [c[0] - p[0], c[1] - p[1]];
                    let t = v[0] * dir[0] + v[1] * dir[1];
                    if (v[0] * dir[1] - v[1] * dir[0]).abs() < 1e-4 && t > 1e-4 && t < len - 1e-4 {
                        cuts.push(t);
                    }
                }
            }
            cuts.sort_by(f64::total_cmp);
            cuts.dedup_by(|a, b| (*a - *b).abs() < 1e-4);
            let mut run: Option<(f64, f64, Id)> = None;
            let mut runs = Vec::new();
            for c in cuts.windows(2) {
                let m = (c[0] + c[1]) / 2.0;
                let probe = [p[0] + dir[0] * m + dir[1] * 0.05, p[1] + dir[1] * m - dir[0] * 0.05];
                let other = st
                    .rooms
                    .iter()
                    .find(|o| o.id != r.id && o.contains(probe))
                    .map_or(Id::NONE, |o| o.id);
                run = match run {
                    Some((a, _, id)) if id == other => Some((a, c[1], id)),
                    prev => {
                        runs.extend(prev);
                        Some((c[0], c[1], other))
                    }
                };
            }
            runs.extend(run);
            for (a, c, other) in runs {
                // each inside wall appears in both rooms: keep one
                if other.is_some() && other < r.id {
                    continue;
                }
                let at = |t: f64| [p[0] + dir[0] * t, p[1] + dir[1] * t];
                let (wa, wb) = (at(a), at(c));
                let id = Id::of(&[storey as u64, mm(wa[0]), mm(wa[1]), mm(wb[0]), mm(wb[1]), 0x3a11]);
                let kinds = [
                    Some(r.kind),
                    st.rooms.iter().find(|o| o.id == other).map(|o| o.kind),
                ];
                walls.push(Wall {
                    id,
                    a: wa,
                    b: wb,
                    assembly: assembly_for(usage, construction, kinds),
                    sides: [r.id, other],
                    load_bearing: other == Id::NONE
                        || kinds.iter().flatten().any(|k| k.is_circulation())
                            && (wb[1] - wa[1]).abs() < 1e-6,
                    openings: Vec::new(),
                });
            }
        }
    }
    let entry = (storey == 0).then(|| entry_wall(st, &walls)).flatten();
    windows(usage, construction, st, &mut walls, entry, storey);
    doors(usage, st, &mut walls);
    // a wall whose rooms did not change keeps what a person put into it
    for w in &mut walls {
        if let Some(o) = old.iter().find(|o| o.id == w.id && o.sides == w.sides && o.assembly == w.assembly) {
            w.openings.clone_from(&o.openings);
        }
    }
    st.walls = walls;
    if usage == Usage::Townhouse {
        crate::townhouse::wall_up(b, storey);
    }
}

fn assembly_for(u: Usage, c: Construction, kinds: [Option<RoomKind>; 2]) -> WallAssembly {
    let exterior = kinds[1].is_none();
    let has = |k: RoomKind| kinds.contains(&Some(k));
    match c {
        Construction::TimberFrame if exterior => WallAssembly::TimberExterior,
        Construction::TimberFrame => WallAssembly::TimberInterior,
        _ if !exterior && (has(RoomKind::Lift) || has(RoomKind::StairHall)) => WallAssembly::ConcreteCore,
        Construction::SteelFrame if exterior => WallAssembly::CurtainWall,
        Construction::ConcreteFrame if exterior => WallAssembly::MasonryExterior,
        _ if u == Usage::Office
            && (has(RoomKind::Meeting) || has(RoomKind::OpenOffice) || has(RoomKind::Reception))
            && has(RoomKind::Hall) =>
        {
            WallAssembly::GlassPartition
        }
        _ => WallAssembly::MetalStud,
    }
}

/// Longest front wall, preferring rooms people should arrive in.
fn entry_wall(st: &Storey, walls: &[Wall]) -> Option<usize> {
    let rank = |w: &Wall| -> (u32, f64) {
        let kind = st.rooms.iter().find(|r| r.id == w.sides[0]).map_or(RoomKind::Empty, |r| r.kind);
        let k = match kind {
            RoomKind::Reception | RoomKind::SalesFloor | RoomKind::Hall => 3,
            RoomKind::Living => 2,
            _ => 1,
        };
        (k, w.length())
    };
    let front = walls.iter().map(|w| w.a[1].min(w.b[1])).fold(f64::MAX, f64::min);
    (0..walls.len())
        .filter(|&i| {
            let w = &walls[i];
            w.is_exterior() && (w.a[1] - w.b[1]).abs() < 1e-6 && (w.a[1] - front).abs() < 1e-3 && w.length() > 1.8
        })
        .max_by(|&a, &b| {
            let (ka, la) = rank(&walls[a]);
            let (kb, lb) = rank(&walls[b]);
            ka.cmp(&kb).then(la.total_cmp(&lb))
        })
}

fn windows(u: Usage, c: Construction, st: &Storey, walls: &mut [Wall], entry: Option<usize>, storey: usize) {
    for (i, w) in walls.iter_mut().enumerate() {
        if !w.is_exterior() {
            continue;
        }
        let Some(room) = st.rooms.iter().find(|r| r.id == w.sides[0]) else { continue };
        let len = w.length();
        let push = |w: &mut Wall, style, along, width, sill, height, into| {
            let n = w.openings.len() as u64;
            w.openings.push(Opening {
                id: Id::of(&[w.id.0, n, 0x0be2]),
                style,
                along,
                width,
                sill,
                height,
                hinge_at_a: true,
                opens_into: into,
            });
        };
        let mut from = 0.0;
        if entry == Some(i) {
            let width = if u.is_house() { 0.95 } else { 1.9 };
            let along = if len > 5.0 { len * 0.5 } else { width / 2.0 + 0.35 };
            push(w, OpeningStyle::ExteriorDoor, along, width, 0.0, 2.1, room.id);
            from = along + width / 2.0;
        }
        // a curtain wall is all glass already
        if c == Construction::SteelFrame || matches!(room.kind, RoomKind::Lift) {
            continue;
        }
        let (style, width, sill, height, pitch) = match (room.kind, storey) {
            (RoomKind::SalesFloor, _) => (OpeningStyle::ShopWindow, 2.6, 0.45, 2.35, 3.1),
            (RoomKind::Reception, 0) => (OpeningStyle::ShopWindow, 2.0, 0.45, 2.2, 2.7),
            (RoomKind::Garage, _) => (OpeningStyle::GarageDoor, 2.7, 0.0, 2.2, 3.2),
            (RoomKind::Bathroom | RoomKind::Toilets | RoomKind::Closet | RoomKind::Storage | RoomKind::Laundry, _) => {
                (OpeningStyle::DoubleHung, 0.6, 1.35, 0.75, 4.5)
            }
            (RoomKind::Kitchen, _) => (OpeningStyle::DoubleHung, 1.2, 1.1, 1.05, 2.6),
            (RoomKind::Classroom, _) => (OpeningStyle::FixedWindow, 1.8, 0.9, 1.8, 2.3),
            _ if u.is_house() => (OpeningStyle::DoubleHung, 0.95, 0.7, 1.45, 2.3),
            _ => (OpeningStyle::DoubleHung, 1.15, 0.75, 1.6, 2.4),
        };
        let height = f64::min(height, st.height - sill - 0.45);
        // spans left free by the door
        let free = if from > 0.0 {
            let o = w.openings[0];
            vec![(0.0, o.along - o.width / 2.0), (from, len)]
        } else {
            vec![(0.0, len)]
        };
        for (a, z) in free {
            let span = z - a - 0.5;
            if span < width {
                continue;
            }
            let n = ((span / pitch).floor() as usize).max(1);
            for k in 0..n {
                let along = a + 0.25 + span * (k as f64 + 0.5) / n as f64;
                push(w, style, along, width, sill, height, Id::NONE);
            }
        }
    }
}

fn doors(u: Usage, st: &Storey, walls: &mut [Wall]) {
    let kind = |id: Id| st.rooms.iter().find(|r| r.id == id).map(|r| r.kind);
    let mut reached: Vec<Id> = Vec::new();
    // start from the halls, or from the largest room when there is none
    if let Some(r) = st.rooms.iter().find(|r| r.kind == RoomKind::Hall).or_else(|| {
        st.rooms.iter().max_by(|a, b| a.area().total_cmp(&b.area()))
    }) {
        reached.push(r.id);
    }
    loop {
        // best next wall: hall doors first, then through the room that costs least privacy
        let mut best: Option<(u32, f64, usize, usize)> = None;
        for (i, w) in walls.iter().enumerate() {
            if w.is_exterior() || w.length() < 1.05 {
                continue;
            }
            for s in 0..2 {
                let (from, to) = (w.sides[s], w.sides[1 - s]);
                if !reached.contains(&from) || reached.contains(&to) {
                    continue;
                }
                let k = kind(from).unwrap_or_default();
                if k == RoomKind::Lift {
                    continue;
                }
                let cost = match k {
                    k if k.is_circulation() => 0,
                    RoomKind::Living | RoomKind::Reception | RoomKind::OpenOffice | RoomKind::SalesFloor => 1,
                    RoomKind::Bathroom | RoomKind::Toilets | RoomKind::Closet => 9,
                    _ => 3,
                };
                let better = best.is_none_or(|b| cost < b.0 || cost == b.0 && w.length() > b.1);
                if better {
                    best = Some((cost, w.length(), i, s));
                }
            }
        }
        let Some((_, _, i, s)) = best else { break };
        let (from, to) = (walls[i].sides[s], walls[i].sides[1 - s]);
        let (kf, kt) = (kind(from).unwrap_or_default(), kind(to).unwrap_or_default());
        reached.push(to);
        let len = walls[i].length();
        let open = matches!(kt, RoomKind::StairHall)
            || u.is_house() && matches!(kt, RoomKind::Living | RoomKind::Dining | RoomKind::Kitchen)
            || matches!((kf, kt), (RoomKind::Living, RoomKind::Kitchen) | (RoomKind::Kitchen, RoomKind::Living));
        let (style, width) = match kt {
            RoomKind::Lift => (OpeningStyle::LiftDoor, 1.0),
            _ if open => (OpeningStyle::CasedOpening, 1.3_f64.min(len - 0.5)),
            RoomKind::OpenOffice | RoomKind::SalesFloor | RoomKind::Classroom => (OpeningStyle::InteriorDoor, 0.95),
            _ => (OpeningStyle::InteriorDoor, 0.82_f64.min(len - 0.24)),
        };
        // near a corner, so the rest of the wall stays free for furniture
        let along = if matches!(style, OpeningStyle::LiftDoor | OpeningStyle::CasedOpening) || len < 1.8 {
            len / 2.0
        } else if walls[i].id.0 & 1 == 0 {
            width / 2.0 + 0.3
        } else {
            len - width / 2.0 - 0.3
        };
        let w = &mut walls[i];
        w.openings.push(Opening {
            id: Id::of(&[w.id.0, w.openings.len() as u64, 0xd002]),
            style,
            along,
            width,
            sill: 0.0,
            height: 2.05,
            hinge_at_a: along < len / 2.0,
            opens_into: to,
        });
    }
}

/// Rooms that no door leads to, from the first room or from a door of their own to the street.
#[must_use]
pub fn unreachable(st: &Storey) -> Vec<Id> {
    let Some(first) = st.rooms.first() else { return Vec::new() };
    let mut seen = vec![first.id];
    for w in st.walls.iter().filter(|w| {
        w.is_exterior()
            && w.openings
                .iter()
                .any(|o| o.style == OpeningStyle::ExteriorDoor)
    }) {
        let id = w.sides[usize::from(!w.sides[0].is_some())];
        if !seen.contains(&id) {
            seen.push(id);
        }
    }
    let mut i = 0;
    while i < seen.len() {
        for w in st.walls.iter().filter(|w| w.openings.iter().any(|o| !o.style.is_window())) {
            for s in 0..2 {
                if w.sides[s] == seen[i] && w.sides[1 - s].is_some() && !seen.contains(&w.sides[1 - s]) {
                    seen.push(w.sides[1 - s]);
                }
            }
        }
        i += 1;
    }
    st.rooms.iter().map(|r| r.id).filter(|id| !seen.contains(id)).collect()
}
