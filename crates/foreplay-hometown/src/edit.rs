// SPDX-License-Identifier: MPL-2.0
//! Changing a building by pointing at it.
//!
//! [`pick`] finds what a ray hits, [`Target::ladder`] says what that could mean (the desk, its
//! room, the floor, the building), and a [`Project`] carries out an [`Edit`]: walls, doors,
//! furniture and structure follow by themselves, every edit can be undone, and one that makes no
//! sense is refused in plain words. [`Project::controls`] lists the sliders and choices that fit
//! the selection, so any tool can show them without knowing about buildings.

use crate::furnish;
use crate::layout::{self, Brief, FloorLayout};
use crate::model::*;
use crate::parts::Part;
use bevy_math::Vec3;
use serde::{Deserialize, Serialize};

/// Something that can be selected.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Target {
    #[default]
    Building,
    Storey(usize),
    Room(Id),
    Wall(Id),
    Item(Id),
}

/// Where a ray meets a part.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    pub part: usize,
    pub at: Vec3,
    pub distance: f32,
}

/// First part a ray meets; `skip` leaves parts out, such as hidden ones or glass.
#[must_use]
pub fn pick(parts: &[Part], from: Vec3, way: Vec3, skip: impl Fn(usize) -> bool) -> Option<Hit> {
    let way = way.normalize_or_zero();
    let mut best: Option<Hit> = None;
    for (i, p) in parts.iter().enumerate() {
        // a ball around the part first
        let c = p.center - from;
        let along = c.dot(way);
        let r2 = p.half.length_squared();
        if c.length_squared() - along * along > r2 || along < -r2.sqrt() || skip(i) {
            continue;
        }
        let inv = p.rotation.inverse();
        let (o, d) = (inv * -c, inv * way);
        let (mut t0, mut t1) = (0.0f32, f32::MAX);
        for k in 0..3 {
            if d[k].abs() < 1e-7 {
                if o[k].abs() > p.half[k] {
                    t1 = -1.0;
                }
                continue;
            }
            let (a, b) = ((-p.half[k] - o[k]) / d[k], (p.half[k] - o[k]) / d[k]);
            t0 = t0.max(a.min(b));
            t1 = t1.min(a.max(b));
        }
        if t0 <= t1 && best.is_none_or(|b| t0 < b.distance) {
            best = Some(Hit { part: i, at: from + way * t0, distance: t0 });
        }
    }
    best
}

impl Target {
    /// What a hit could mean, smallest first: click again to take the next larger thing.
    #[must_use]
    pub fn ladder(b: &Building, parts: &[Part], hit: &Hit, way: Vec3) -> Vec<Self> {
        let p = &parts[hit.part];
        let mut out = Vec::new();
        let s = (p.owner.storey as usize).min(b.storeys.len().saturating_sub(1));
        if p.owner.item.is_some() && b.item(p.owner.item).is_some() {
            out.push(Self::Item(p.owner.item));
        }
        // a wall or a floor means the room on the side that was clicked, or behind the front
        let room = if p.owner.room.is_some() {
            b.room(p.owner.room).map(|r| r.1.id)
        } else {
            [-0.35, 0.35, 0.8].into_iter().find_map(|d| {
                let q = hit.at + way.normalize_or_zero() * d;
                b.room_at(s, [f64::from(q.x), f64::from(q.y)]).map(|r| r.id)
            })
        };
        out.extend(room.map(Self::Room));
        if p.owner.wall.is_some() && b.wall(p.owner.wall).is_some() {
            out.push(Self::Wall(p.owner.wall));
        }
        if (p.owner.storey as usize) < b.storeys.len() {
            out.push(Self::Storey(s));
        }
        out.push(Self::Building);
        out
    }

    /// Whether a part belongs to it, for lighting it up.
    #[must_use]
    pub fn holds(&self, b: &Building, p: &Part) -> bool {
        match *self {
            Self::Building => true,
            Self::Storey(s) => p.owner.storey as usize == s,
            Self::Item(id) => p.owner.item == id,
            Self::Wall(id) => p.owner.wall == id,
            Self::Room(id) => {
                p.owner.room == id
                    || p.owner.wall.is_some()
                        && p.kind == crate::parts::PartKind::Drywall
                        && b.room(id).is_some_and(|(s, r)| {
                            s == p.owner.storey as usize && r.contains([f64::from(p.center.x), f64::from(p.center.y)])
                        })
            }
        }
    }
}

/// One change.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Edit {
    /// Takes all things out.
    Empty(Target),
    /// New furniture for what the room is.
    Furnish(Target),
    /// Another kind of room, with furniture, floor and paint to match.
    RoomKind(Id, RoomKind),
    Paint(Id, [f32; 3]),
    Floor(Id, FloorFinish),
    /// A new wall across a room, `at` 0 to 1 of its length; `across` puts it across Y.
    Split { room: Id, across: bool, at: f64 },
    /// Takes the walls between two rooms out; the first keeps its kind.
    Merge(Id, Id),
    /// Moves an inside wall to its left, metres.
    MoveWall(Id, f64),
    /// Moves a thing and what stands on it, metres in X and Y.
    MoveItem(Id, P2),
    TurnItem(Id, f64),
    /// Takes a thing out, with what stands on it.
    Remove(Id),
    /// Another kind of building in the same shell.
    Usage(Usage),
    Storeys(u32),
    StoreyHeight(f64),
    Size(f64, f64),
    /// Rooms on each floor; `None` lets the usage decide.
    Rooms(Option<u32>),
    Layout(FloorLayout),
    Construction(Construction),
    Seed(u64),
}

/// A slider, a choice or a button for the selection.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Control {
    pub name: String,
    pub kind: ControlKind,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ControlKind {
    Slider { value: f64, min: f64, max: f64, step: f64, unit: String },
    Choice { options: Vec<String>, chosen: Option<usize> },
    Button,
}

/// A building being designed: the brief it came from, and every state before this one.
#[derive(Clone, Debug, Default)]
pub struct Project {
    pub brief: Brief,
    pub building: Building,
    before: Vec<(Brief, Building)>,
    after: Vec<(Brief, Building)>,
}

impl Default for Brief {
    fn default() -> Self {
        Self::new(Usage::House)
    }
}

impl Building {
    #[must_use]
    pub fn item(&self, id: Id) -> Option<(usize, &Room, &Item)> {
        self.storeys
            .iter()
            .enumerate()
            .flat_map(|(s, st)| st.rooms.iter().map(move |r| (s, r)))
            .find_map(|(s, r)| r.items.iter().find(|i| i.id == id).map(|i| (s, r, i)))
    }

    #[must_use]
    pub fn wall(&self, id: Id) -> Option<(usize, &Wall)> {
        self.storeys.iter().enumerate().find_map(|(s, st)| st.walls.iter().find(|w| w.id == id).map(|w| (s, w)))
    }
}

/// `OpenOffice` as "open office".
fn words(name: &str) -> String {
    let mut out = String::new();
    for c in name.chars() {
        if c.is_uppercase() && !out.is_empty() {
            out.push(' ');
        }
        out.extend(c.to_lowercase());
    }
    out
}

const PAINTS: [(&str, [f32; 3]); 8] = [
    ("white", [0.80, 0.79, 0.76]),
    ("cream", [0.78, 0.70, 0.55]),
    ("sage", [0.44, 0.52, 0.40]),
    ("sky", [0.42, 0.56, 0.68]),
    ("rose", [0.72, 0.42, 0.42]),
    ("mustard", [0.66, 0.46, 0.13]),
    ("navy", [0.06, 0.09, 0.18]),
    ("charcoal", [0.09, 0.09, 0.10]),
];
const FLOORS: [FloorFinish; 4] = [FloorFinish::Oak, FloorFinish::Carpet, FloorFinish::Tile, FloorFinish::Vinyl];
const LAYOUTS: [FloorLayout; 2] = [FloorLayout::Cellular, FloorLayout::Open];
const FRAMES: [Construction; 3] = [Construction::TimberFrame, Construction::SteelFrame, Construction::ConcreteFrame];

/// Points of `edge` that other outlines touch, so shared walls match end to end.
fn cut(edge: (P2, P2), points: &[P2]) -> Vec<P2> {
    let (p, q) = edge;
    let len = (q[0] - p[0]).hypot(q[1] - p[1]);
    let d = [(q[0] - p[0]) / len, (q[1] - p[1]) / len];
    let mut t: Vec<f64> = points
        .iter()
        .filter_map(|c| {
            let v = [c[0] - p[0], c[1] - p[1]];
            let t = v[0] * d[0] + v[1] * d[1];
            ((v[0] * d[1] - v[1] * d[0]).abs() < 1e-4 && t > 1e-4 && t < len - 1e-4).then_some(t)
        })
        .collect();
    t.sort_by(f64::total_cmp);
    t.dedup_by(|a, b| (*a - *b).abs() < 1e-4);
    let mut out = vec![p];
    out.extend(t.into_iter().map(|t| [p[0] + d[0] * t, p[1] + d[1] * t]));
    out
}

const fn near(a: P2, b: P2) -> bool {
    (a[0] - b[0]).abs() < 1e-3 && (a[1] - b[1]).abs() < 1e-3
}

/// Drops points in the middle of straight edges.
fn tidy(p: &[P2]) -> Vec<P2> {
    let n = p.len();
    (0..n)
        .filter(|&i| {
            let (a, b, c) = (p[(i + n - 1) % n], p[i], p[(i + 1) % n]);
            !near(a, b) && ((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])).abs() > 1e-6
        })
        .map(|i| p[i])
        .collect()
}

/// The outline around two rooms that share a wall.
fn join(a: &[P2], b: &[P2]) -> Option<Vec<P2>> {
    let edges = |p: &[P2], other: &[P2]| -> Vec<(P2, P2)> {
        let points: Vec<P2> = (0..p.len()).flat_map(|i| cut((p[i], p[(i + 1) % p.len()]), other)).collect();
        (0..points.len()).map(|i| (points[i], points[(i + 1) % points.len()])).collect()
    };
    let (ea, eb) = (edges(a, b), edges(b, a));
    let back = |e: &(P2, P2), l: &[(P2, P2)]| l.iter().any(|f| near(e.0, f.1) && near(e.1, f.0));
    let mut rest: Vec<(P2, P2)> = ea.iter().filter(|e| !back(e, &eb)).chain(eb.iter().filter(|e| !back(e, &ea))).copied().collect();
    if rest.len() == ea.len() + eb.len() {
        return None;
    }
    let first = rest.pop()?;
    let mut out = vec![first.0];
    let mut end = first.1;
    while !near(end, first.0) {
        let k = rest.iter().position(|e| near(e.0, end))?;
        let e = rest.swap_remove(k);
        out.push(e.0);
        end = e.1;
    }
    // what is left would be a hole
    rest.is_empty().then(|| tidy(&out))
}

/// The part of an outline where `keep` is not negative.
fn side_of(p: &[P2], keep: impl Fn(P2) -> f64) -> Vec<P2> {
    let mut out = Vec::new();
    for i in 0..p.len() {
        let (a, b) = (p[i], p[(i + 1) % p.len()]);
        let (ka, kb) = (keep(a), keep(b));
        if ka >= 0.0 {
            out.push(a);
        }
        if ka * kb < 0.0 {
            let t = ka / (ka - kb);
            out.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
        }
    }
    tidy(&out)
}

impl Project {
    #[must_use]
    pub fn new(brief: Brief) -> Self {
        let brief = layout::settled(&brief);
        Self { brief, building: layout::plan(&brief), before: Vec::new(), after: Vec::new() }
    }

    /// Carries out an edit, or says why it cannot be done and leaves everything as it was.
    ///
    /// # Errors
    /// In words meant for the person who clicked.
    pub fn apply(&mut self, edit: &Edit) -> Result<(), String> {
        let old = (self.brief, self.building.clone());
        let done = self.change(edit).and_then(|()| self.check());
        if done.is_err() {
            (self.brief, self.building) = old;
        } else {
            self.before.push(old);
            self.after.clear();
        }
        done
    }

    /// Takes the last edit back. Says whether there was one.
    pub fn undo(&mut self) -> bool {
        let Some(old) = self.before.pop() else { return false };
        self.after.push((self.brief, std::mem::replace(&mut self.building, old.1)));
        self.brief = old.0;
        true
    }

    pub fn redo(&mut self) -> bool {
        let Some(new) = self.after.pop() else { return false };
        self.before.push((self.brief, std::mem::replace(&mut self.building, new.1)));
        self.brief = new.0;
        true
    }

    fn check(&self) -> Result<(), String> {
        if let Some(p) = self.building.problems().first() {
            return Err(format!("That does not fit: {p}."));
        }
        for st in &self.building.storeys {
            if !layout::unreachable(st).is_empty() {
                return Err("One of the rooms would have no way in.".into());
            }
        }
        Ok(())
    }

    fn rooms_of(&self, t: Target) -> Vec<(usize, Id)> {
        let all = self.building.storeys.iter().enumerate().flat_map(|(s, st)| st.rooms.iter().map(move |r| (s, r.id)));
        match t {
            Target::Building => all.collect(),
            Target::Storey(n) => all.filter(|r| r.0 == n).collect(),
            Target::Room(id) => all.filter(|r| r.1 == id).collect(),
            Target::Wall(_) | Target::Item(_) => Vec::new(),
        }
    }

    fn change(&mut self, edit: &Edit) -> Result<(), String> {
        let gone = || "That is no longer there.".to_string();
        let b = &mut self.building;
        match *edit {
            Edit::Empty(Target::Item(id)) => return self.change(&Edit::Remove(id)),
            Edit::Empty(t) => {
                let rooms = self.rooms_of(t);
                if rooms.is_empty() {
                    return Err("Pick a room, a floor or the building to empty it.".into());
                }
                for (s, id) in rooms {
                    if let Some(r) = self.building.storeys[s].rooms.iter_mut().find(|r| r.id == id) {
                        // lights belong to the building
                        r.items.retain(|i| matches!(i.kind, ItemKind::CeilingLight));
                        r.locked = true;
                    }
                }
            }
            Edit::Furnish(t) => {
                for (s, id) in self.rooms_of(t) {
                    furnish::furnish_room(&mut self.building, s, id);
                    if let Some((_, r)) = self.building.room_mut(id) {
                        r.locked = false;
                    }
                }
            }
            Edit::RoomKind(id, kind) => {
                let (usage, seed) = (b.usage, b.seed);
                let (s, r) = b.room_mut(id).ok_or_else(gone)?;
                if matches!(r.kind, RoomKind::StairHall | RoomKind::Lift) {
                    return Err("Stairs and lifts run through every floor, so this room has to stay what it is.".into());
                }
                if matches!(kind, RoomKind::StairHall | RoomKind::Lift) {
                    return Err("Stairs and lifts are placed with the building, not with a room.".into());
                }
                r.kind = kind;
                r.finishes = furnish::finishes(kind, usage, seed ^ id.0);
                r.locked = true;
                // even an emptied room gets the furniture of what it becomes
                r.items.clear();
                self.renew(s, &[id]);
            }
            Edit::Paint(id, c) => {
                let r = b.room_mut(id).ok_or_else(gone)?.1;
                r.finishes.wall = c;
                r.locked = true;
            }
            Edit::Floor(id, f) => {
                let r = b.room_mut(id).ok_or_else(gone)?.1;
                r.finishes.floor = f;
                r.locked = true;
            }
            Edit::Split { room, across, at } => {
                let (s, r) = b.room(room).ok_or_else(gone)?;
                if r.kind.is_circulation() || r.kind == RoomKind::Lift {
                    return Err("A hall or a stairwell cannot be divided.".into());
                }
                let (lo, hi) = r.bounds();
                let k = usize::from(across);
                let line = lo[k] + (hi[k] - lo[k]) * at.clamp(0.0, 1.0);
                let (one, two) = (side_of(&r.outline, |p| line - p[k]), side_of(&r.outline, |p| p[k] - line));
                if [&one, &two].into_iter().any(|p| p.len() < 3 || signed_area(p).abs() < 2.0) || (line - lo[k]).min(hi[k] - line) < 1.3 {
                    return Err("One side would be too small for a room.".into());
                }
                let mut new = r.clone();
                new.id = Id::of(&[room.0, mm(line), across as u64, 0x5911]);
                new.outline = two;
                new.items.clear();
                new.locked = true;
                let id = new.id;
                let st = &mut b.storeys[s];
                if let Some(r) = st.rooms.iter_mut().find(|r| r.id == room) {
                    r.outline = one;
                    r.locked = true;
                }
                st.rooms.push(new);
                self.renew(s, &[room, id]);
            }
            Edit::Merge(one, two) => {
                let (s, a) = b.room(one).ok_or_else(gone)?;
                let (s2, c) = b.room(two).ok_or_else(gone)?;
                if s != s2 {
                    return Err("Those rooms are on different floors.".into());
                }
                if [a, c].iter().any(|r| matches!(r.kind, RoomKind::StairHall | RoomKind::Lift)) {
                    return Err("A stairwell or lift shaft has to keep its walls.".into());
                }
                let outline = join(&a.outline, &c.outline).ok_or("Those rooms do not share a wall.")?;
                let st = &mut b.storeys[s];
                st.rooms.retain(|r| r.id != two);
                if let Some(r) = st.rooms.iter_mut().find(|r| r.id == one) {
                    r.outline = outline;
                    r.locked = true;
                }
                self.renew(s, &[one]);
            }
            Edit::MoveWall(id, by) => {
                let (s, w) = b.wall(id).ok_or_else(gone)?;
                if w.is_exterior() {
                    return Err("Outside walls move with the size of the building.".into());
                }
                let w = w.clone();
                let to = |p: P2| {
                    let l = w.length();
                    let d = [(w.b[0] - w.a[0]) / l, (w.b[1] - w.a[1]) / l];
                    [p[0] - d[1] * by, p[1] + d[0] * by]
                };
                for r in &b.storeys[s].rooms {
                    let own = w.sides.contains(&r.id);
                    let corner = r.outline.iter().any(|&p| near(p, w.a) || near(p, w.b));
                    let ends = r.outline.iter().filter(|&&p| near(p, w.a) || near(p, w.b)).count();
                    if own && matches!(r.kind, RoomKind::StairHall | RoomKind::Lift) {
                        return Err("A stairwell or lift shaft has to keep its walls.".into());
                    }
                    if own && ends < 2 || !own && corner && {
                        // another room may touch the ends only where its own wall runs on straight
                        let on = |p: P2| {
                            let q = to(p);
                            (0..r.outline.len()).any(|i| cut((r.outline[i], r.outline[(i + 1) % r.outline.len()]), &[q]).len() > 1)
                        };
                        !(on(w.a) || on(w.b))
                    } {
                        return Err("Other walls end on this one, so it cannot slide.".into());
                    }
                }
                let sides = w.sides;
                for r in b.storeys[s].rooms.iter_mut().filter(|r| sides.contains(&r.id)) {
                    for p in &mut r.outline {
                        if near(*p, w.a) || near(*p, w.b) {
                            *p = to(*p);
                        }
                    }
                    r.locked = true;
                    let (lo, hi) = r.bounds();
                    if signed_area(&r.outline) < 1.5 || (hi[0] - lo[0]).min(hi[1] - lo[1]) < 1.0 {
                        return Err("A room would get too small.".into());
                    }
                }
                self.renew(s, &sides);
            }
            Edit::MoveItem(id, by) => {
                let (room, kids) = self.with_kids(id).ok_or_else(gone)?;
                let (_, r) = self.building.room_mut(room).ok_or_else(gone)?;
                for i in r.items.iter_mut().filter(|i| kids.contains(&i.id)) {
                    i.position[0] += by[0];
                    i.position[1] += by[1];
                }
                r.locked = true;
                if r.items.iter().any(|i| i.id == id && !r.contains([i.position[0], i.position[1]])) {
                    return Err("That would put it inside a wall.".into());
                }
            }
            Edit::TurnItem(id, by) => {
                let (room, kids) = self.with_kids(id).ok_or_else(gone)?;
                let (_, r) = self.building.room_mut(room).ok_or_else(gone)?;
                let c = r.items.iter().find(|i| i.id == id).map_or([0.0; 3], |i| i.position);
                let (sin, cos) = by.sin_cos();
                for i in r.items.iter_mut().filter(|i| kids.contains(&i.id)) {
                    let v = [i.position[0] - c[0], i.position[1] - c[1]];
                    i.position[0] = c[0] + v[0] * cos - v[1] * sin;
                    i.position[1] = c[1] + v[0] * sin + v[1] * cos;
                    i.yaw += by;
                }
                r.locked = true;
            }
            Edit::Remove(id) => {
                let (room, kids) = self.with_kids(id).ok_or_else(gone)?;
                let (_, r) = self.building.room_mut(room).ok_or_else(gone)?;
                r.items.retain(|i| !kids.contains(&i.id));
                r.locked = true;
            }
            Edit::Usage(u) => {
                let own = Brief::new(u);
                let fits = u.is_house() || !self.brief.usage.is_house();
                self.brief = layout::settled(&Brief {
                    width: if fits { self.brief.width } else { self.brief.width.max(14.0) },
                    depth: if fits { self.brief.depth } else { self.brief.depth.max(12.0) },
                    storeys: self.brief.storeys,
                    seed: self.brief.seed,
                    ..own
                });
                self.building = layout::plan(&self.brief);
            }
            Edit::Storeys(_) | Edit::StoreyHeight(_) | Edit::Layout(_) | Edit::Construction(_) if self.brief.usage == Usage::Townhouse => {
                return Err("A town house always has three brick floors and an attic. Choose another kind first.".into());
            }
            Edit::Storeys(n) => {
                if self.brief.construction == Construction::TimberFrame && n > 4 {
                    return Err("A wooden frame carries four floors at most. Choose steel or concrete first.".into());
                }
                self.replan(Brief { storeys: n, ..self.brief });
            }
            Edit::StoreyHeight(h) => self.replan(Brief { storey_height: h, ..self.brief }),
            Edit::Size(width, depth) => self.replan(Brief { width, depth, ..self.brief }),
            Edit::Rooms(rooms) => self.replan(Brief { rooms, ..self.brief }),
            Edit::Layout(layout) => self.replan(Brief { layout, ..self.brief }),
            Edit::Construction(construction) => {
                if construction == Construction::TimberFrame && self.brief.storeys > 4 {
                    return Err("A wooden frame carries four floors at most. Take some floors off first.".into());
                }
                self.replan(Brief { construction, ..self.brief });
            }
            Edit::Seed(seed) => {
                self.brief.seed = seed;
                self.building = layout::plan(&self.brief);
            }
        }
        Ok(())
    }

    /// An item's room, and the item with everything standing on it.
    fn with_kids(&self, id: Id) -> Option<(Id, Vec<Id>)> {
        let (_, r, _) = self.building.item(id)?;
        let mut all = vec![id];
        let mut k = 0;
        while k < all.len() {
            let on = all[k];
            all.extend(r.items.iter().filter(|i| i.parent == on).map(|i| i.id));
            k += 1;
        }
        Some((r.id, all))
    }

    /// New walls on a storey, and new furniture in the rooms that changed shape. A room that was
    /// emptied on purpose stays empty.
    fn renew(&mut self, s: usize, rooms: &[Id]) {
        layout::rewall(&mut self.building, s);
        for &id in rooms {
            let bare = self.building.room(id).is_some_and(|(_, r)| {
                r.kind != RoomKind::Empty && r.locked && !r.items.is_empty() && r.items.iter().all(|i| i.kind == ItemKind::CeilingLight)
            });
            furnish::furnish_room(&mut self.building, s, id);
            if bare && let Some((_, r)) = self.building.room_mut(id) {
                r.items.retain(|i| i.kind == ItemKind::CeilingLight);
            }
        }
    }

    /// Plans again with another brief. Floors and rooms changed by hand come along where they
    /// still fit.
    fn replan(&mut self, brief: Brief) {
        let brief = layout::settled(&brief);
        let old = std::mem::replace(&mut self.building, layout::plan(&brief));
        let same = brief.width == self.brief.width
            && brief.depth == self.brief.depth
            && brief.rooms == self.brief.rooms
            && brief.layout == self.brief.layout;
        self.brief = brief;
        for s in 0..self.building.storeys.len().min(old.storeys.len()) {
            let was = &old.storeys[s];
            if !was.rooms.iter().any(|r| r.locked) {
                continue;
            }
            if same {
                let taller = (was.height - self.building.storeys[s].height).abs() > 1e-6;
                self.building.storeys[s].rooms.clone_from(&was.rooms);
                self.building.storeys[s].walls.clone_from(&was.walls);
                layout::rewall(&mut self.building, s);
                if taller {
                    // lights hang from the new ceiling
                    let new = furnish::ceiling_height(&self.building, s) - furnish::ceiling_height(&old, s);
                    for i in self.building.storeys[s].rooms.iter_mut().flat_map(|r| &mut r.items) {
                        if i.kind == ItemKind::CeilingLight {
                            i.position[2] += new;
                        }
                    }
                }
                continue;
            }
            for r in was.rooms.iter().filter(|r| r.locked) {
                let empty = r.items.iter().all(|i| i.kind == ItemKind::CeilingLight);
                let Some((_, n)) = self.building.room_mut(r.id) else { continue };
                if matches!(n.kind, RoomKind::StairHall | RoomKind::Lift) {
                    continue;
                }
                (n.kind, n.finishes, n.locked) = (r.kind, r.finishes, true);
                furnish::furnish_room(&mut self.building, s, r.id);
                if empty && let Some((_, n)) = self.building.room_mut(r.id) {
                    n.items.retain(|i| i.kind == ItemKind::CeilingLight);
                }
            }
        }
    }

    /// Rooms that can be joined to this one.
    #[must_use]
    pub fn neighbours(&self, room: Id) -> Vec<Id> {
        let Some((s, _)) = self.building.room(room) else { return Vec::new() };
        let mut out: Vec<Id> = Vec::new();
        for w in &self.building.storeys[s].walls {
            for k in 0..2 {
                let other = w.sides[1 - k];
                if w.sides[k] == room && other.is_some() && !out.contains(&other) {
                    out.push(other);
                }
            }
        }
        out.retain(|&id| self.building.room(id).is_some_and(|(_, r)| !matches!(r.kind, RoomKind::StairHall | RoomKind::Lift)));
        out
    }

    /// The name to show for a selection.
    #[must_use]
    pub fn title(&self, t: Target) -> String {
        let floor = |s: usize| if s == 0 { "ground floor".to_string() } else { format!("floor {s}") };
        match t {
            Target::Building => self.building.usage.name().into(),
            Target::Storey(s) => floor(s),
            Target::Room(id) => self.building.room(id).map_or(String::new(), |(s, r)| {
                format!("{}, {}, {:.0} m²", words(&format!("{:?}", r.kind)), floor(s), r.area())
            }),
            Target::Wall(id) => self.building.wall(id).map_or(String::new(), |(_, w)| {
                format!("{} wall, {:.1} m", if w.is_exterior() { "outside" } else { "inside" }, w.length())
            }),
            Target::Item(id) => self.building.item(id).map_or(String::new(), |(_, _, i)| words(&format!("{:?}", i.kind))),
        }
    }

    /// What can be done with a selection.
    #[must_use]
    pub fn controls(&self, t: Target) -> Vec<Control> {
        let slider = |name: &str, value: f64, min: f64, max: f64, step: f64, unit: &str| Control {
            name: name.into(),
            kind: ControlKind::Slider { value, min, max, step, unit: unit.into() },
        };
        let choice = |name: &str, options: Vec<String>, chosen: Option<usize>| Control { name: name.into(), kind: ControlKind::Choice { options, chosen } };
        let button = |name: &str| Control { name: name.into(), kind: ControlKind::Button };
        let b = &self.brief;
        let kind = choice("Kind", Usage::ALL.map(|u| u.name().to_string()).to_vec(), Usage::ALL.iter().position(|&u| u == b.usage));
        match t {
            Target::Building if b.usage == Usage::Townhouse => vec![
                kind,
                slider("Width", b.width, crate::townhouse::WIDTHS[0], crate::townhouse::WIDTHS[1], crate::townhouse::MODULE, "m"),
                slider("Rooms per floor", f64::from(b.rooms.unwrap_or(0)), 0.0, 8.0, 1.0, ""),
                button("Another plan"),
                button("Empty"),
                button("Furnish"),
            ],
            Target::Building => vec![
                kind,
                slider("Floors", f64::from(b.storeys), 1.0, if b.construction == Construction::TimberFrame { 4.0 } else { 40.0 }, 1.0, ""),
                slider("Floor height", b.storey_height, 2.4, 6.0, 0.05, "m"),
                slider("Width", b.width, 8.0, 80.0, 0.5, "m"),
                slider("Depth", b.depth, 8.0, 40.0, 0.5, "m"),
                slider("Rooms per floor", f64::from(b.rooms.unwrap_or(0)), 0.0, 24.0, 1.0, ""),
                choice("Layout", vec!["rooms along a hall".into(), "open".into()], LAYOUTS.iter().position(|&l| l == b.layout)),
                choice("Frame", vec!["wood".into(), "steel".into(), "concrete".into()], FRAMES.iter().position(|&c| c == b.construction)),
                button("Another plan"),
                button("Empty"),
                button("Furnish"),
            ],
            Target::Storey(_) => vec![button("Empty"), button("Furnish")],
            Target::Room(id) => {
                let Some((_, r)) = self.building.room(id) else { return Vec::new() };
                let kinds: Vec<RoomKind> = Self::kinds().collect();
                let paint = PAINTS.iter().position(|p| p.1 == r.finishes.wall);
                let near = self.neighbours(id);
                vec![
                    choice("Room", kinds.iter().map(|k| words(&format!("{k:?}"))).collect(), kinds.iter().position(|&k| k == r.kind)),
                    choice("Walls", PAINTS.iter().map(|p| p.0.to_string()).collect(), paint),
                    choice("Floor", FLOORS.iter().map(|f| words(&format!("{f:?}"))).collect(), FLOORS.iter().position(|&f| f == r.finishes.floor)),
                    button("Empty"),
                    button("Furnish"),
                    button("Divide"),
                    choice("Join with", near.iter().map(|&n| self.title(Target::Room(n))).collect(), None),
                ]
            }
            Target::Wall(id) => match self.building.wall(id) {
                Some((_, w)) if !w.is_exterior() => vec![slider("Move", 0.0, -4.0, 4.0, 0.1, "m")],
                _ => Vec::new(),
            },
            Target::Item(_) => vec![
                slider("Move along X", 0.0, -3.0, 3.0, 0.05, "m"),
                slider("Move along Y", 0.0, -3.0, 3.0, 0.05, "m"),
                slider("Turn", 0.0, -180.0, 180.0, 5.0, "°"),
                button("Remove"),
            ],
        }
    }

    fn kinds() -> impl Iterator<Item = RoomKind> {
        RoomKind::ALL.into_iter().filter(|k| !matches!(k, RoomKind::StairHall | RoomKind::Lift))
    }

    /// The edit behind a control: `value` is the slider's value or the number of the choice, and
    /// is not used by buttons.
    #[must_use]
    pub fn turn(&self, t: Target, name: &str, value: f64) -> Option<Edit> {
        let b = &self.brief;
        let n = value.max(0.0).round() as usize;
        Some(match (t, name) {
            (Target::Building, "Kind") => Edit::Usage(*Usage::ALL.get(n)?),
            (Target::Building, "Floors") => Edit::Storeys(n.max(1) as u32),
            (Target::Building, "Floor height") => Edit::StoreyHeight(value),
            (Target::Building, "Width") => Edit::Size(value, b.depth),
            (Target::Building, "Depth") => Edit::Size(b.width, value),
            (Target::Building, "Rooms per floor") => Edit::Rooms((n > 0).then_some(n as u32)),
            (Target::Building, "Layout") => Edit::Layout(*LAYOUTS.get(n)?),
            (Target::Building, "Frame") => Edit::Construction(*FRAMES.get(n)?),
            (Target::Building, "Another plan") => Edit::Seed(b.seed + 1),
            (Target::Room(id), "Room") => Edit::RoomKind(id, Self::kinds().nth(n)?),
            (Target::Room(id), "Walls") => Edit::Paint(id, PAINTS.get(n)?.1),
            (Target::Room(id), "Floor") => Edit::Floor(id, *FLOORS.get(n)?),
            (Target::Room(id), "Divide") => {
                let (lo, hi) = self.building.room(id)?.1.bounds();
                Edit::Split { room: id, across: hi[1] - lo[1] > hi[0] - lo[0], at: 0.5 }
            }
            (Target::Room(id), "Join with") => Edit::Merge(id, *self.neighbours(id).get(n)?),
            (Target::Wall(id), "Move") => Edit::MoveWall(id, value),
            (Target::Item(id), "Move along X") => Edit::MoveItem(id, [value, 0.0]),
            (Target::Item(id), "Move along Y") => Edit::MoveItem(id, [0.0, value]),
            (Target::Item(id), "Turn") => Edit::TurnItem(id, value.to_radians()),
            (Target::Item(id), "Remove") => Edit::Remove(id),
            (_, "Empty") => Edit::Empty(t),
            (_, "Furnish") => Edit::Furnish(t),
            _ => return None,
        })
    }
}
