// SPDX-License-Identifier: MPL-2.0
//! Puts the things people own into rooms.
//!
//! Each kind of room has a list of wishes in order of importance. A wish finds a free spot
//! against a wall or in the middle, keeps door swings and the space in front of itself clear,
//! and is dropped if the room is too small. Small things stand on what was placed before.

use crate::model::*;

/// Paint and floor for a new room.
#[must_use]
pub fn finishes(kind: RoomKind, usage: Usage, seed: u64) -> Finishes {
    use FloorFinish as F;
    let home = usage.is_house() || usage == Usage::Apartments;
    let floor = match kind {
        RoomKind::Bathroom | RoomKind::Toilets | RoomKind::Laundry => F::Tile,
        RoomKind::Kitchen | RoomKind::BreakRoom | RoomKind::Classroom | RoomKind::Reception => {
            if home { F::Oak } else { F::Vinyl }
        }
        RoomKind::Garage | RoomKind::Storage | RoomKind::Server | RoomKind::Lift => F::Bare,
        RoomKind::Hall if !home && usage != Usage::Hotel => F::Vinyl,
        RoomKind::OpenOffice | RoomKind::Office | RoomKind::Meeting | RoomKind::HotelRoom => F::Carpet,
        RoomKind::Hall if usage == Usage::Hotel => F::Carpet,
        RoomKind::StairHall if !home => F::Vinyl,
        RoomKind::Bedroom if usage == Usage::Apartments => F::Carpet,
        RoomKind::SalesFloor => F::Tile,
        _ => F::Oak,
    };
    const PAINT: [[f32; 3]; 8] = [
        [0.80, 0.77, 0.71],
        [0.70, 0.74, 0.72],
        [0.55, 0.63, 0.66],
        [0.78, 0.68, 0.56],
        [0.62, 0.66, 0.54],
        [0.83, 0.82, 0.80],
        [0.72, 0.58, 0.54],
        [0.80, 0.79, 0.74],
    ];
    let private = matches!(kind, RoomKind::Bedroom | RoomKind::Living | RoomKind::Office | RoomKind::Dining | RoomKind::HotelRoom);
    let wall = if private { PAINT[(mix(seed) % 8) as usize] } else { PAINT[5] };
    Finishes { floor, wall, ..Default::default() }
}

/// Axis-aligned box on the floor plan.
#[derive(Clone, Copy, Debug)]
struct Spot {
    lo: P2,
    hi: P2,
}

impl Spot {
    fn hits(&self, o: &Self) -> bool {
        self.lo[0] < o.hi[0] - 1e-6
            && o.lo[0] < self.hi[0] - 1e-6
            && self.lo[1] < o.hi[1] - 1e-6
            && o.lo[1] < self.hi[1] - 1e-6
    }
}

struct Decorator<'a> {
    room: &'a Room,
    seed: u64,
    n: u64,
    /// Things and the space they need in front; door swings.
    solid: Vec<Spot>,
    keep_clear: Vec<Spot>,
    /// Inside faces of the walls: start, end, inward normal, has window.
    edges: Vec<(P2, P2, P2, Vec<(f64, f64)>)>,
    items: Vec<Item>,
    ceiling: f64,
}

/// Height of a hanging ceiling or drywall below the floor above.
pub(crate) fn ceiling_height(b: &Building, s: usize) -> f64 {
    let f = b.construction.floor();
    let board = if f.ceiling == Some(crate::assembly::Material::CeilingTile) { 0.016 } else { crate::assembly::DRYWALL };
    if s + 1 == b.storeys.len() && b.construction == Construction::TimberFrame {
        b.storeys[s].height - 0.001 - board
    } else {
        b.storeys[s].height - f.depth - board
    }
}

/// Furnishes every room of a storey that is not locked.
pub fn furnish_storey(b: &mut Building, s: usize) {
    let ids: Vec<Id> = b.storeys[s].rooms.iter().filter(|r| !r.locked).map(|r| r.id).collect();
    for id in ids {
        furnish_room(b, s, id);
    }
}

/// Replaces the contents of one room with new furniture for its kind.
pub fn furnish_room(b: &mut Building, s: usize, id: Id) {
    let ceiling = ceiling_height(b, s);
    let st = &b.storeys[s];
    let Some(ri) = st.rooms.iter().position(|r| r.id == id) else { return };
    let room = &st.rooms[ri];
    let mut d = Decorator {
        room,
        seed: mix(b.seed ^ id.0),
        n: 0,
        solid: Vec::new(),
        keep_clear: Vec::new(),
        edges: Vec::new(),
        items: Vec::new(),
        ceiling,
    };
    let half = |w: &Wall| w.assembly.thickness() / 2.0 + 0.01;
    let n = room.outline.len();
    for e in 0..n {
        let (p, q) = (room.outline[e], room.outline[(e + 1) % n]);
        let len = (q[0] - p[0]).hypot(q[1] - p[1]);
        if len < 0.3 {
            continue;
        }
        let dir = [(q[0] - p[0]) / len, (q[1] - p[1]) / len];
        let inward = [-dir[1], dir[0]];
        let mut windows = Vec::new();
        let mut t: f64 = 0.06;
        for w in st.walls.iter().filter(|w| w.sides.contains(&id)) {
            let on = |c: P2| {
                let v = [c[0] - p[0], c[1] - p[1]];
                ((v[0] * dir[1] - v[1] * dir[0]).abs() < 1e-3).then_some(v[0] * dir[0] + v[1] * dir[1])
            };
            let (Some(ta), Some(tb)) = (on(w.a), on(w.b)) else { continue };
            if ta.min(tb) < -1e-3 || ta.max(tb) > len + 1e-3 {
                continue;
            }
            t = t.max(half(w));
            for o in &w.openings {
                let c = ta + (tb - ta) * o.along / w.length();
                if o.style.is_window() {
                    windows.push((c - o.width / 2.0, c + o.width / 2.0));
                } else {
                    let reach = if o.style == OpeningStyle::CasedOpening { 0.7 } else { o.width.min(1.0) };
                    let a = [p[0] + dir[0] * (c - o.width / 2.0 - 0.05), p[1] + dir[1] * (c - o.width / 2.0 - 0.05)];
                    let z = [
                        p[0] + dir[0] * (c + o.width / 2.0 + 0.05) + inward[0] * (reach + t),
                        p[1] + dir[1] * (c + o.width / 2.0 + 0.05) + inward[1] * (reach + t),
                    ];
                    d.keep_clear.push(spot(a, z));
                }
            }
        }
        // glass walls count as windows: tall things stay away
        if st.walls.iter().any(|w| {
            w.sides.contains(&id)
                && matches!(w.assembly, WallAssembly::CurtainWall | WallAssembly::GlassPartition)
                && on_edge(w, p, dir, len)
        }) {
            windows = vec![(0.0, len)];
        }
        let shift = |c: P2| [c[0] + inward[0] * t, c[1] + inward[1] * t];
        d.edges.push((shift(p), shift(q), inward, windows));
    }
    for stair in &st.stairs {
        let (lo, hi) = bounds(&stair.hole);
        d.solid.push(Spot { lo, hi });
        // the lower steps lie outside the hole, and people need room to turn at both ends
        for f in &stair.flights {
            let (lo, hi) = bounds(f);
            let r = stair.width / 2.0;
            let k = usize::from(hi[1] - lo[1] > hi[0] - lo[0]);
            let (mut a, mut b) = ([lo[0] - r, lo[1] - r], [hi[0] + r, hi[1] + r]);
            (a[k], b[k]) = (lo[k], hi[k]);
            d.solid.push(Spot { lo: a, hi: b });
            (a[k], b[k]) = (lo[k] - 0.8, hi[k] + 0.8);
            d.keep_clear.push(Spot { lo: a, hi: b });
        }
    }
    // a chimney stays where it was built
    for i in room.items.iter().filter(|i| i.kind == ItemKind::Fireplace) {
        let c = [i.position[0], i.position[1]];
        d.solid.push(Decorator::foot(c, i.yaw, i.size, 0.0).0);
        d.keep_clear.push(Decorator::foot(c, i.yaw, i.size, 0.9).1);
        d.items.push(*i);
    }
    d.fill(b.usage);
    let items = d.items;
    b.storeys[s].rooms[ri].items = items;
}

fn on_edge(w: &Wall, p: P2, dir: P2, len: f64) -> bool {
    [w.a, w.b].iter().all(|c| {
        let v = [c[0] - p[0], c[1] - p[1]];
        let t = v[0] * dir[0] + v[1] * dir[1];
        (v[0] * dir[1] - v[1] * dir[0]).abs() < 1e-3 && t > -1e-3 && t < len + 1e-3
    })
}

fn spot(a: P2, b: P2) -> Spot {
    Spot { lo: [a[0].min(b[0]), a[1].min(b[1])], hi: [a[0].max(b[0]), a[1].max(b[1])] }
}

impl Decorator<'_> {
    fn rand(&mut self) -> f64 {
        self.n += 1;
        (mix(self.seed.wrapping_add(self.n)) >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Everything of the footprint inside the room and off the walls.
    fn inside(&self, s: &Spot) -> bool {
        let c = [s.lo, [s.hi[0], s.lo[1]], s.hi, [s.lo[0], s.hi[1]]];
        c.iter().all(|&p| self.room.contains(p))
            && self.edges.iter().all(|(a, _, n, _)| {
                self.edges.len() > 4
                    || c.iter().all(|p| (p[0] - a[0]) * n[0] + (p[1] - a[1]) * n[1] > -1e-3)
            })
    }

    fn free(&self, s: &Spot) -> bool {
        self.inside(s) && !self.solid.iter().any(|o| o.hits(s))
    }

    fn put(&mut self, kind: ItemKind, at: [f64; 3], yaw: f64, size: [f64; 3], parent: Id) -> Id {
        let id = Id::of(&[self.room.id.0, self.items.len() as u64, kind as u64]);
        self.items.push(Item { id, kind, position: at, yaw, size, parent, variant: mix(id.0) });
        id
    }

    /// Footprint of a thing with its centre at `c`, turned by quarter turns.
    fn foot(c: P2, yaw: f64, size: [f64; 3], front: f64) -> (Spot, Spot) {
        let (s, k) = yaw.sin_cos();
        let turn = |x: f64, y: f64| [c[0] + x * k - y * s, c[1] + x * s + y * k];
        let (w, d) = (size[0] / 2.0, size[1] / 2.0);
        (spot(turn(-w, -d), turn(w, d)), spot(turn(-w, -d - front), turn(w, d)))
    }

    /// Back against a wall. `tall` things avoid windows. Tries every wall and position.
    fn wall(&mut self, kind: ItemKind, size: [f64; 3], front: f64, tall: bool) -> Option<Id> {
        let start = (self.rand() * self.edges.len() as f64) as usize;
        let from_a = self.rand() < 0.5;
        for e in 0..self.edges.len() {
            let i = (start + e) % self.edges.len();
            if let Some(id) = self.on_wall(i, kind, size, front, tall, from_a, 0.0) {
                return Some(id);
            }
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn on_wall(&mut self, edge: usize, kind: ItemKind, size: [f64; 3], front: f64, tall: bool, from_a: bool, z: f64) -> Option<Id> {
        let (a, b, n, windows) = self.edges[edge].clone();
        let len = (b[0] - a[0]).hypot(b[1] - a[1]);
        let dir = [(b[0] - a[0]) / len, (b[1] - a[1]) / len];
        // front (-Y at yaw 0) looks along the inward normal
        let yaw = (n[0]).atan2(-n[1]);
        let steps = ((len - size[0]) / 0.05).floor() as i64;
        for k in 0..=steps.max(-1) {
            let t = size[0] / 2.0 + k as f64 * 0.05;
            let t = if from_a { t } else { len - t };
            if tall && windows.iter().any(|w| t + size[0] / 2.0 > w.0 && t - size[0] / 2.0 < w.1) {
                continue;
            }
            let off = size[1] / 2.0 + 0.005;
            let c = [a[0] + dir[0] * t + n[0] * off, a[1] + dir[1] * t + n[1] * off];
            let (body, with_front) = Self::foot(c, yaw, size, front);
            if self.free(&body)
                && !self.keep_clear.iter().any(|o| o.hits(&body))
                && self.room.contains([(with_front.lo[0] + with_front.hi[0]) / 2.0, (with_front.lo[1] + with_front.hi[1]) / 2.0])
                && !self.solid.iter().any(|o| o.hits(&with_front))
            {
                self.solid.push(body);
                self.keep_clear.push(with_front);
                return Some(self.put(kind, [c[0], c[1], z], yaw, size, Id::NONE));
            }
        }
        None
    }

    /// In the open, if free there.
    fn stand(&mut self, kind: ItemKind, c: P2, yaw: f64, size: [f64; 3]) -> Option<Id> {
        let (body, _) = Self::foot(c, yaw, size, 0.0);
        if !self.free(&body) || self.keep_clear.iter().any(|o| o.hits(&body)) && kind != ItemKind::Chair && kind != ItemKind::OfficeChair {
            return None;
        }
        self.solid.push(body);
        Some(self.put(kind, [c[0], c[1], 0.0], yaw, size, Id::NONE))
    }

    /// On top of another item, offset in that item's own axes.
    fn on(&mut self, parent: Option<Id>, kind: ItemKind, x: f64, y: f64, size: [f64; 3], turn: f64) -> Option<Id> {
        let p = *self.items.iter().find(|i| Some(i.id) == parent)?;
        let (s, k) = p.yaw.sin_cos();
        let at = [p.position[0] + x * k - y * s, p.position[1] + x * s + y * k, p.position[2] + p.size[2]];
        Some(self.put(kind, at, p.yaw + turn, size, p.id))
    }

    /// In front of an item, facing it.
    fn facing(&mut self, of: Option<Id>, kind: ItemKind, x: f64, gap: f64, size: [f64; 3]) -> Option<Id> {
        let p = *self.items.iter().find(|i| Some(i.id) == of)?;
        let (s, k) = p.yaw.sin_cos();
        let y = -p.size[1] / 2.0 - gap - size[1] / 2.0;
        let c = [p.position[0] + x * k - y * s, p.position[1] + x * s + y * k];
        self.stand(kind, c, p.yaw + std::f64::consts::PI, size)
    }

    fn desk(&mut self, id: Option<Id>, laptop: bool) {
        use ItemKind as I;
        if laptop {
            self.on(id, I::Laptop, 0.0, -0.05, [0.33, 0.23, 0.22], 0.0);
        } else {
            self.on(id, I::Monitor, 0.0, 0.14, [0.58, 0.18, 0.46], 0.0);
            self.on(id, I::Keyboard, 0.0, -0.16, [0.44, 0.14, 0.02], 0.0);
        }
        if self.rand() < 0.6 {
            self.on(id, I::Mug, 0.38, -0.1, [0.09, 0.09, 0.1], 0.4);
        }
        if self.rand() < 0.7 {
            let t = self.rand() * 0.5 - 0.25;
            self.on(id, I::Papers, -0.45, -0.05, [0.21, 0.3, 0.03], t);
        }
        self.facing(id, I::OfficeChair, 0.0, -0.18, [0.6, 0.6, 1.0]);
    }

    fn centre(&self) -> (P2, P2) {
        let (lo, hi) = self.room.bounds();
        ([(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0], [hi[0] - lo[0], hi[1] - lo[1]])
    }

    fn shelf_of_books(&mut self) {
        use ItemKind as I;
        let id = self.wall(I::Bookcase, [0.9, 0.32, 1.95], 0.5, true);
        self.on(id, I::Books, -0.2, 0.0, [0.3, 0.2, 0.24], 0.0);
    }

    fn pictures(&mut self, n: usize) {
        for _ in 0..n {
            let e = (self.rand() * self.edges.len() as f64) as usize;
            if let Some((a, b, normal, windows)) = self.edges.get(e).cloned() {
                let len = (b[0] - a[0]).hypot(b[1] - a[1]);
                let size = [0.5 + 0.4 * self.rand(), 0.03, 0.4 + 0.3 * self.rand()];
                let t = len * (0.3 + 0.4 * self.rand());
                let dir = [(b[0] - a[0]) / len, (b[1] - a[1]) / len];
                let c = [a[0] + dir[0] * t + normal[0] * 0.016, a[1] + dir[1] * t + normal[1] * 0.016];
                let tall = |i: &Item| {
                    i.position[2] + i.size[2] > 1.3 && (i.position[0] - c[0]).hypot(i.position[1] - c[1]) < 0.9
                };
                let door = Spot { lo: [c[0] - 0.4, c[1] - 0.4], hi: [c[0] + 0.4, c[1] + 0.4] };
                if len > 1.6
                    && !windows.iter().any(|w| t + 0.5 > w.0 && t - 0.5 < w.1)
                    && !self.items.iter().any(tall)
                    && !self.keep_clear.iter().take(4).any(|k| k.hits(&door) && k.hi[0] - k.lo[0] < 1.6 && k.hi[1] - k.lo[1] < 1.6)
                {
                    self.put(ItemKind::Picture, [c[0], c[1], 1.35], normal[0].atan2(-normal[1]), size, Id::NONE);
                }
            }
        }
    }

    fn lights(&mut self, pitch: f64, size: [f64; 3]) {
        let (c, s) = self.centre();
        let n = [(s[0] / pitch).round().max(1.0) as i32, (s[1] / pitch).round().max(1.0) as i32];
        for i in 0..n[0] {
            for j in 0..n[1] {
                let p = [
                    c[0] + s[0] * ((f64::from(i) + 0.5) / f64::from(n[0]) - 0.5),
                    c[1] + s[1] * ((f64::from(j) + 0.5) / f64::from(n[1]) - 0.5),
                ];
                if self.room.contains(p) {
                    self.put(ItemKind::CeilingLight, [p[0], p[1], self.ceiling - size[2]], 0.0, size, Id::NONE);
                }
            }
        }
    }

    fn kitchen(&mut self) {
        use ItemKind as I;
        // longest wall without a door in the way gets the run of cabinets
        let mut order: Vec<usize> = (0..self.edges.len()).collect();
        let len = |e: &(P2, P2, P2, Vec<(f64, f64)>)| (e.1[0] - e.0[0]).hypot(e.1[1] - e.0[1]);
        order.sort_by(|&a, &b| len(&self.edges[b]).total_cmp(&len(&self.edges[a])));
        for e in order {
            if self.on_wall(e, I::Fridge, [0.8, 0.7, 1.78], 0.6, true, true, 0.0).is_none() {
                continue;
            }
            let count = ((len(&self.edges[e]) - 0.9) / 0.61) as usize;
            let mut made = 0;
            for k in 0..count {
                let kind = if k == count / 3 { I::Stove } else { I::BaseCabinet };
                let Some(id) = self.on_wall(e, kind, [0.605, 0.62, 0.91], 0.6, false, true, 0.0) else { break };
                made += 1;
                if k == (2 * count) / 3 {
                    self.on(Some(id), I::Sink, 0.0, 0.0, [0.52, 0.42, 0.22], 0.0);
                } else if k == 1 {
                    self.on(Some(id), I::Microwave, 0.0, 0.08, [0.48, 0.36, 0.28], 0.0);
                } else if k % 2 == 1 && kind == I::BaseCabinet {
                    self.on(Some(id), I::Plate, 0.0, 0.0, [0.26, 0.26, 0.08], 0.0);
                }
                // wall cabinet above, where there is no window
                let below = self.items[self.items.iter().position(|i| i.id == id).unwrap_or(0)];
                let (a, _, n, windows) = self.edges[e].clone();
                let b = self.edges[e].1;
                let l = (b[0] - a[0]).hypot(b[1] - a[1]);
                let t = ((below.position[0] - a[0]) * (b[0] - a[0]) + (below.position[1] - a[1]) * (b[1] - a[1])) / l;
                if kind != I::Stove && !windows.iter().any(|w| t + 0.31 > w.0 && t - 0.31 < w.1) {
                    let c = [a[0] + (b[0] - a[0]) * t / l + n[0] * 0.17, a[1] + (b[1] - a[1]) * t / l + n[1] * 0.17];
                    self.put(I::WallCabinet, [c[0], c[1], 1.42], below.yaw, [0.605, 0.33, 0.72], Id::NONE);
                }
            }
            if made > 0 {
                break;
            }
        }
    }

    fn table(&mut self, kind: ItemKind, size: [f64; 3], chair: ItemKind) -> Option<Id> {
        let (m, s) = self.centre();
        let yaw = if s[0] >= s[1] { 0.0 } else { std::f64::consts::FRAC_PI_2 };
        // in the middle, or as near to it as a fireplace or a door lets it stand
        let mut spots: Vec<P2> = (0..121).map(|i| [f64::from(i % 11 - 5) * 0.15, f64::from(i / 11 - 5) * 0.15]).collect();
        spots.sort_by(|a, b| a[0].hypot(a[1]).total_cmp(&b[0].hypot(b[1])));
        let (id, c) = spots.into_iter().find_map(|d| {
            let c = [m[0] + d[0], m[1] + d[1]];
            self.stand(kind, c, yaw, size).map(|id| (id, c))
        })?;
        let n = (size[0] / 0.7).floor().max(1.0) as usize;
        for k in 0..n {
            let x = size[0] * ((k as f64 + 0.5) / n as f64 - 0.5);
            let (sy, ky) = yaw.sin_cos();
            for side in [-1.0, 1.0] {
                let y = side * (size[1] / 2.0 + 0.16);
                let p = [c[0] + x * ky - y * sy, c[1] + x * sy + y * ky];
                // pushed under the table a little, so do not test against it
                self.put(chair, [p[0], p[1], 0.0], yaw + if side < 0.0 { std::f64::consts::PI } else { 0.0 }, [0.46, 0.48, 0.9], Id::NONE);
            }
        }
        Some(id)
    }

    fn fill(&mut self, usage: Usage) {
        use ItemKind as I;
        let (c, s) = self.centre();
        let area = self.room.area();
        match self.room.kind {
            RoomKind::Empty | RoomKind::Lift => {}
            RoomKind::Living => {
                let unit = self.wall(I::MediaUnit, [1.6, 0.42, 0.5], 1.4, false);
                self.on(unit, I::Television, 0.0, 0.05, [1.23, 0.22, 0.75], 0.0);
                let sofa = self.wall(I::Sofa, [2.1, 0.92, 0.82], 0.9, false);
                // a small room takes a sofa for two
                let sofa = sofa.or_else(|| self.wall(I::Sofa, [1.45, 0.85, 0.82], 0.5, false));
                self.facing(sofa, I::CoffeeTable, 0.0, 0.4, [1.1, 0.55, 0.42]);
                let table = self.items.iter().rev().find(|i| i.kind == I::CoffeeTable).map(|i| i.id);
                self.on(table, I::Books, 0.2, 0.0, [0.26, 0.2, 0.09], 0.3);
                self.on(table, I::Mug, -0.3, 0.05, [0.09, 0.09, 0.1], 0.0);
                self.wall(I::Armchair, [0.85, 0.85, 0.85], 0.5, false);
                self.shelf_of_books();
                self.wall(I::Plant, [0.45, 0.45, 1.3], 0.0, false);
                self.wall(I::Lamp, [0.35, 0.35, 1.55], 0.0, false);
                self.put(I::Rug, [c[0], c[1], 0.0], 0.0, [(s[0] * 0.55).min(3.0), (s[1] * 0.5).min(2.2), 0.012], Id::NONE);
                self.pictures(3);
                self.lights(5.0, [0.4, 0.4, 0.1]);
            }
            RoomKind::Dining => {
                let long = s[0].max(s[1]);
                let t = self.table(I::DiningTable, [(long - 2.0).clamp(1.2, 2.2), 0.9, 0.75], I::Chair);
                for k in [-0.4, 0.0, 0.4] {
                    self.on(t, I::Plate, k, 0.25, [0.26, 0.26, 0.03], 0.0);
                }
                self.wall(I::Dresser, [1.3, 0.45, 0.9], 0.5, false);
                self.wall(I::Plant, [0.4, 0.4, 1.1], 0.0, false);
                self.pictures(2);
                self.lights(5.0, [0.5, 0.5, 0.2]);
            }
            RoomKind::Kitchen => {
                self.kitchen();
                if area > 11.0 {
                    self.table(I::DiningTable, [1.2, 0.8, 0.75], I::Chair);
                }
                self.lights(3.0, [0.3, 0.3, 0.06]);
            }
            RoomKind::Bedroom | RoomKind::HotelRoom => {
                let wide = area > 10.0;
                let bed = self.wall(I::Bed, [if wide { 1.6 } else { 1.0 }, 2.05, 0.6], 0.6, false);
                if let Some(b) = bed.and_then(|id| self.items.iter().find(|i| i.id == id)).copied() {
                    for side in [-1.0, 1.0] {
                        let (sy, ky) = b.yaw.sin_cos();
                        let (x, y) = (side * (b.size[0] / 2.0 + 0.27), b.size[1] / 2.0 - 0.22);
                        let p = [b.position[0] + x * ky - y * sy, b.position[1] + x * sy + y * ky];
                        let night = self.stand(I::Nightstand, p, b.yaw, [0.45, 0.4, 0.55]);
                        self.on(night, I::Lamp, 0.0, 0.05, [0.24, 0.24, 0.42], 0.0);
                    }
                }
                self.wall(I::Wardrobe, [1.3, 0.6, 2.05], 0.7, true);
                if usage == Usage::Hotel {
                    let desk = self.wall(I::Desk, [1.2, 0.55, 0.74], 0.7, false);
                    self.on(desk, I::Television, 0.0, 0.1, [0.95, 0.2, 0.6], 0.0);
                    self.facing(desk, I::Chair, 0.0, -0.15, [0.46, 0.48, 0.9]);
                } else {
                    self.wall(I::Dresser, [1.1, 0.45, 0.8], 0.5, false);
                    let desk = self.wall(I::Desk, [1.1, 0.55, 0.74], 0.7, false);
                    self.desk(desk, true);
                }
                self.pictures(2);
                self.lights(5.0, [0.35, 0.35, 0.1]);
            }
            RoomKind::Bathroom => {
                self.wall(I::Toilet, [0.4, 0.7, 0.78], 0.45, false);
                self.wall(I::Basin, [0.7, 0.48, 0.86], 0.5, false);
                if s[0].max(s[1]) > 2.2 {
                    self.wall(I::Bathtub, [1.6, 0.74, 0.56], 0.3, false);
                }
                if area > 7.0 || !self.items.iter().any(|i| i.kind == I::Bathtub) {
                    self.wall(I::Shower, [0.9, 0.9, 2.05], 0.4, true);
                }
                self.lights(3.0, [0.3, 0.3, 0.08]);
            }
            RoomKind::Toilets => {
                while self.items.len() < 6 && self.wall(I::ToiletStall, [0.95, 1.5, 2.05], 0.7, true).is_some() {
                    let stall = self.items[self.items.len() - 1];
                    let (sy, ky) = stall.yaw.sin_cos();
                    let y = 0.35;
                    self.put(
                        I::Toilet,
                        [stall.position[0] - y * sy, stall.position[1] + y * ky, 0.0],
                        stall.yaw,
                        [0.4, 0.7, 0.78],
                        Id::NONE,
                    );
                }
                self.wall(I::Basin, [0.6, 0.48, 0.86], 0.5, false);
                self.wall(I::Basin, [0.6, 0.48, 0.86], 0.5, false);
                self.lights(2.4, [0.6, 0.6, 0.06]);
            }
            RoomKind::Closet | RoomKind::Storage => {
                while self.items.len() < 8 && self.wall(I::Shelving, [1.2, 0.45, 2.0], 0.8, true).is_some() {
                    let id = self.items.last().map(|i| i.id);
                    self.on(id, I::Box, -0.2, 0.0, [0.45, 0.35, 0.3], 0.1);
                }
                self.lights(4.0, [1.2, 0.15, 0.08]);
            }
            RoomKind::Laundry => {
                self.wall(I::Washer, [0.62, 0.65, 0.88], 0.7, false);
                self.wall(I::Washer, [0.62, 0.65, 0.88], 0.7, false);
                self.wall(I::WaterHeater, [0.55, 0.55, 1.5], 0.3, true);
                self.lights(3.0, [0.3, 0.3, 0.08]);
            }
            RoomKind::Garage => {
                self.stand(I::Car, c, if s[1] >= s[0] { 0.0 } else { std::f64::consts::FRAC_PI_2 }, [1.8, 4.4, 1.45]);
                self.wall(I::WorkBench, [1.8, 0.6, 0.9], 0.3, false);
                self.wall(I::Shelving, [1.2, 0.45, 2.0], 0.3, true);
                self.lights(3.5, [1.2, 0.15, 0.08]);
            }
            RoomKind::Hall => {
                if usage.is_house() {
                    self.wall(I::Dresser, [0.8, 0.3, 0.8], 0.6, false);
                    self.pictures(2);
                } else if usage != Usage::School {
                    self.wall(I::Plant, [0.4, 0.4, 1.2], 0.6, false);
                    self.wall(I::Plant, [0.4, 0.4, 1.2], 0.6, false);
                }
                self.lights(3.0, [0.6, 0.6, 0.06]);
            }
            RoomKind::StairHall if self.solid.is_empty() => self.lights(3.0, [0.4, 0.4, 0.08]),
            // open to the storey above: nothing to hang a light from
            RoomKind::StairHall => {}
            RoomKind::Office => {
                let desk = self.wall(I::Desk, [1.6, 0.75, 0.74], 1.0, false);
                self.desk(desk, false);
                self.facing(desk, I::Chair, 0.55, 0.9, [0.46, 0.48, 0.9]);
                self.wall(I::FilingCabinet, [0.46, 0.6, 1.32], 0.5, true);
                self.shelf_of_books();
                if area > 14.0 {
                    let d2 = self.wall(I::Desk, [1.4, 0.7, 0.74], 1.0, false);
                    self.desk(d2, true);
                }
                self.wall(I::Plant, [0.4, 0.4, 1.2], 0.0, false);
                self.pictures(2);
                self.lights(2.4, [0.6, 0.6, 0.06]);
            }
            RoomKind::OpenOffice => {
                // back-to-back desks in rows
                let (dx, dy) = (1.65, 3.7);
                let nx = ((s[0] - 1.6) / dx).floor() as i32;
                let ny = ((s[1] - 0.8) / dy).floor().max(1.0) as i32;
                for j in 0..ny {
                    for i in 0..nx {
                        if nx > 6 && i % 6 == 5 {
                            continue;
                        }
                        let x = c[0] + dx * (f64::from(i) - f64::from(nx - 1) / 2.0);
                        let y = c[1] + dy * (f64::from(j) - f64::from(ny - 1) / 2.0);
                        for (side, yaw) in [(-1.0, 0.0), (1.0, std::f64::consts::PI)] {
                            let d = self.stand(I::Desk, [x, y + side * 0.385], yaw, [1.6, 0.75, 0.74]);
                            if d.is_some() {
                                let laptop = self.rand() < 0.2;
                                self.desk(d, laptop);
                            }
                        }
                    }
                }
                self.wall(I::FilingCabinet, [0.46, 0.6, 1.32], 0.4, true);
                self.wall(I::Plant, [0.5, 0.5, 1.5], 0.0, false);
                self.wall(I::Plant, [0.5, 0.5, 1.5], 0.0, false);
                self.lights(2.4, [1.2, 0.3, 0.06]);
            }
            RoomKind::Meeting => {
                let long = s[0].max(s[1]);
                let short = s[0].min(s[1]);
                let t = self.table(I::MeetingTable, [(long - 2.0).clamp(1.4, 4.2), (short - 2.2).clamp(0.8, 1.3), 0.74], I::Chair);
                self.on(t, I::Laptop, 0.3, -0.2, [0.33, 0.23, 0.22], 0.0);
                self.on(t, I::Papers, -0.3, 0.1, [0.21, 0.3, 0.02], 0.2);
                self.wall(I::MediaUnit, [1.4, 0.4, 0.7], 0.0, false);
                let u = self.items.last().filter(|i| i.kind == I::MediaUnit).map(|i| i.id);
                self.on(u, I::Television, 0.0, 0.05, [1.45, 0.22, 0.88], 0.0);
                self.lights(2.4, [1.2, 0.3, 0.06]);
            }
            RoomKind::Reception => {
                let desk = self.stand(I::ReceptionDesk, [c[0], c[1] + s[1] * 0.22], 0.0, [2.6, 0.8, 1.1]);
                self.on(desk, I::Monitor, 0.6, 0.1, [0.55, 0.18, 0.44], std::f64::consts::PI);
                self.on(desk, I::Plant, -0.9, 0.0, [0.25, 0.25, 0.4], 0.0);
                self.wall(I::Sofa, [1.9, 0.85, 0.8], 0.6, false);
                self.wall(I::Armchair, [0.8, 0.8, 0.8], 0.5, false);
                self.wall(I::Armchair, [0.8, 0.8, 0.8], 0.5, false);
                self.wall(I::Plant, [0.5, 0.5, 1.6], 0.0, false);
                self.wall(I::Plant, [0.5, 0.5, 1.6], 0.0, false);
                self.lights(2.4, [0.6, 0.6, 0.06]);
            }
            RoomKind::BreakRoom => {
                self.kitchen();
                self.table(I::DiningTable, [1.5, 0.85, 0.75], I::Chair);
                self.wall(I::Plant, [0.4, 0.4, 1.2], 0.0, false);
                self.lights(2.4, [0.6, 0.6, 0.06]);
            }
            RoomKind::Server => {
                while self.items.len() < 5 && self.wall(I::ServerRack, [0.6, 0.95, 2.0], 0.9, true).is_some() {}
                self.lights(2.4, [0.6, 0.6, 0.06]);
            }
            RoomKind::SalesFloor => {
                let desk = self.wall(I::CashDesk, [1.8, 0.7, 1.0], 0.9, false);
                self.on(desk, I::Monitor, 0.0, 0.1, [0.4, 0.18, 0.34], 0.0);
                let nx = ((s[0] - 2.4) / 2.1).floor().max(0.0) as i32;
                let ny = ((s[1] - 1.8) / 1.7).floor().max(0.0) as i32;
                for j in 0..ny {
                    for i in 0..nx {
                        let p = [
                            c[0] + 1.25 * (f64::from(i) - f64::from(nx - 1) / 2.0) * 1.5,
                            c[1] + 1.7 * (f64::from(j) - f64::from(ny - 1) / 2.0),
                        ];
                        let id = self.stand(I::Shelving, p, 0.0, [1.25, 0.55, 1.5]);
                        self.on(id, I::Box, -0.3, 0.0, [0.4, 0.35, 0.3], 0.1);
                        self.on(id, I::Books, 0.25, 0.0, [0.35, 0.25, 0.22], 0.0);
                    }
                }
                self.lights(2.6, [1.2, 0.3, 0.06]);
            }
            RoomKind::Classroom => {
                let board = self.edges.iter().position(|e| e.2[0] > 0.9).unwrap_or(0);
                self.on_wall(board, I::Whiteboard, [2.6, 0.05, 1.2], 0.0, false, true, 0.9);
                let nx = ((s[0] - 3.2) / 1.45).floor().max(0.0) as i32;
                let ny = ((s[1] - 1.2) / 1.35).floor().max(0.0) as i32;
                for i in 0..nx {
                    for j in 0..ny {
                        let p = [
                            c[0] + 1.0 + 1.45 * (f64::from(i) - f64::from(nx - 1) / 2.0),
                            c[1] + 1.35 * (f64::from(j) - f64::from(ny - 1) / 2.0),
                        ];
                        let d = self.stand(I::Desk, p, std::f64::consts::FRAC_PI_2, [1.1, 0.5, 0.72]);
                        self.on(d, I::Books, 0.2, 0.0, [0.24, 0.18, 0.06], 0.1);
                        self.facing(d, I::Chair, 0.0, -0.15, [0.42, 0.44, 0.82]);
                    }
                }
                self.shelf_of_books();
                self.lights(2.8, [1.2, 0.3, 0.06]);
            }
        }
    }
}
