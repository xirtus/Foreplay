// SPDX-License-Identifier: MPL-2.0
//! Floor plans of suburban houses.
//!
//! Real suburbs repeat a few good plans, so these are plans with proportions that stretch, not
//! rooms cut at random: every width keeps the hall wide enough for its stair, wet rooms near
//! each other, bedrooms off a hall and the garage next to the laundry. Dimensions are common
//! US practice (1.0 m stairs, 0.19 m risers, 0.27 m treads, 0.76 to 0.91 m doors).

use foreplay_hometown::assembly::DRYWALL;
use foreplay_hometown::furnish::{finishes, furnish_storey};
use foreplay_hometown::layout::rewall;
use foreplay_hometown::model::*;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HouseForm {
    /// Two storeys around a middle hall with a straight stair, four bedrooms.
    #[default]
    Colonial,
    /// One long storey: living side, then a bedroom wing off a corridor.
    Ranch,
}

/// What a person decides about a house.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HouseBrief {
    pub form: HouseForm,
    /// Main body along the street and away from it, metres. Kept inside what the plan can carry.
    pub width: f64,
    pub depth: f64,
    /// 0 to 3 cars.
    pub garage: u32,
    /// Garage on the right instead of the left.
    pub mirror: bool,
    pub furnished: bool,
    pub seed: u64,
}

impl HouseBrief {
    #[must_use]
    pub fn new(form: HouseForm) -> Self {
        let (width, depth) = match form {
            HouseForm::Colonial => (12.2, 10.6),
            HouseForm::Ranch => (17.4, 8.8),
        };
        Self {
            form,
            width,
            depth,
            garage: 2,
            mirror: false,
            furnished: true,
            seed: 1,
        }
    }
}

/// First floor above the ground outside.
const PLINTH: f64 = 0.45;

struct Draft {
    seed: u64,
    b: Building,
}

/// Plans, walls and furnishes a house. The front faces -Y.
#[must_use]
pub fn house(brief: &HouseBrief) -> Building {
    let mut d = Draft {
        seed: brief.seed,
        b: Building {
            name: format!("{:?} {}", brief.form, brief.seed),
            usage: Usage::House,
            construction: Construction::TimberFrame,
            seed: brief.seed,
            ..Default::default()
        },
    };
    match brief.form {
        HouseForm::Colonial => d.colonial(brief),
        HouseForm::Ranch => d.ranch(brief),
    }
    if brief.furnished {
        for s in 0..d.b.storeys.len() {
            furnish_storey(&mut d.b, s);
            fit_kitchens(&mut d.b, s);
            fit_living(&mut d.b, s);
            park(&mut d.b, s);
        }
    }
    if brief.mirror {
        mirror(&mut d.b);
    }
    d.b
}

const FRONT: P2 = [0.0, -1.0];
const BACK: P2 = [0.0, 1.0];
const LEFT: P2 = [-1.0, 0.0];
const RIGHT: P2 = [1.0, 0.0];

/// Window sizes: width, sill, height.
type Size = [f64; 3];
const TALL: Size = [0.95, 0.60, 1.55];
const BED: Size = [0.95, 0.75, 1.40];
const WIDE: Size = [1.60, 0.60, 1.55];
const SINK: Size = [1.15, 1.10, 1.05];
const SMALL: Size = [0.65, 1.25, 0.90];

impl Draft {
    fn storey(&mut self, elevation: f64, height: f64, outlines: Vec<Vec<P2>>) -> usize {
        self.b.storeys.push(Storey {
            elevation,
            height,
            outlines,
            ..Default::default()
        });
        self.b.storeys.len() - 1
    }

    fn room(&mut self, s: usize, kind: RoomKind, x0: f64, y0: f64, x1: f64, y1: f64) -> Id {
        let n = self.b.storeys[s].rooms.len() as u64;
        let id = Id::of(&[self.seed, s as u64, n]);
        let mut f = finishes(kind, Usage::House, self.seed ^ (n * 7 + s as u64 * 31));
        if kind == RoomKind::Bedroom {
            f.floor = FloorFinish::Carpet;
        }
        self.b.storeys[s].rooms.push(Room {
            id,
            kind,
            outline: rect(x0, y0, x1, y1),
            finishes: f,
            ..Default::default()
        });
        id
    }

    /// Walls from the rooms, without the openings the general planner would guess.
    fn walls(&mut self, s: usize) {
        rewall(&mut self.b, s);
        for w in &mut self.b.storeys[s].walls {
            w.openings.clear();
        }
    }

    fn opening(
        &mut self,
        s: usize,
        wall: usize,
        style: OpeningStyle,
        along: f64,
        size: Size,
        into: Id,
    ) {
        let w = &mut self.b.storeys[s].walls[wall];
        let half = size[0] / 2.0 + 0.10;
        let along = along.clamp(half, (w.length() - half).max(half));
        w.openings.push(Opening {
            id: Id::of(&[w.id.0, w.openings.len() as u64, 0x0be3]),
            style,
            along,
            width: size[0].min(w.length() - 0.16),
            sill: size[1],
            height: size[2],
            hinge_at_a: along < w.length() / 2.0,
            opens_into: into,
        });
        w.openings.sort_by(|a, b| a.along.total_cmp(&b.along));
    }

    /// Door or cased opening between two rooms. `at` is where along the wall, in the plan
    /// coordinate that changes along it.
    fn door(&mut self, s: usize, from: Id, to: Id, style: OpeningStyle, width: f64, at: f64) {
        let walls = &self.b.storeys[s].walls;
        let far = |w: &Wall| {
            let k = usize::from((w.a[1] - w.b[1]).abs() > 1e-6);
            let (lo, hi) = (w.a[k].min(w.b[k]), w.a[k].max(w.b[k]));
            (lo - at).max(at - hi).max(0.0)
        };
        let found = (0..walls.len())
            .filter(|&i| walls[i].sides.contains(&from) && walls[i].sides.contains(&to))
            .min_by(|&a, &b| far(&walls[a]).total_cmp(&far(&walls[b])));
        let Some(i) = found else { return };
        let k = usize::from((walls[i].a[1] - walls[i].b[1]).abs() > 1e-6);
        let along = (at - walls[i].a[k]).abs();
        let height = if style == OpeningStyle::CasedOpening {
            2.25
        } else {
            2.05
        };
        self.opening(s, i, style, along, [width, 0.0, height], to);
    }

    /// Window or outside door of a room, in the wall that faces `out`.
    fn outside(&mut self, s: usize, room: Id, out: P2, style: OpeningStyle, at: f64, size: Size) {
        let walls = &self.b.storeys[s].walls;
        let found = walls.iter().position(|w| {
            let l = w.length();
            let (dx, dy) = ((w.b[0] - w.a[0]) / l, (w.b[1] - w.a[1]) / l);
            let k = usize::from(dy.abs() > 0.5);
            // exterior walls keep the room on the left, so outside is on the right
            w.sides == [room, Id::NONE]
                && dy * out[0] - dx * out[1] > 0.9
                && at > w.a[k].min(w.b[k])
                && at < w.a[k].max(w.b[k])
        });
        let Some(i) = found else { return };
        let k = usize::from((walls[i].a[1] - walls[i].b[1]).abs() > 1e-6);
        let along = (at - walls[i].a[k]).abs();
        let into = if style.is_window() { Id::NONE } else { room };
        self.opening(s, i, style, along, size, into);
    }

    fn window(&mut self, s: usize, room: Id, out: P2, at: f64, size: Size) {
        self.outside(s, room, out, OpeningStyle::DoubleHung, at, size);
    }

    fn roof(&mut self, outline: Vec<P2>, base: f64, pitch: f64) {
        let id = Id::of(&[self.seed, 0x700f, self.b.roofs.len() as u64]);
        self.b.roofs.push(Roof {
            id,
            outline,
            base,
            shape: RoofShape::Gable,
            pitch,
            eaves: 0.42,
        });
    }

    /// Garage to the left of x = 0 and its doors; returns the room and its outline.
    fn garage(&mut self, s: usize, cars: u32, y0: f64) -> Option<(Id, [f64; 4])> {
        if cars == 0 {
            return None;
        }
        let w = [0.0, 3.9, 6.6, 9.4][cars.min(3) as usize];
        let g = [-w, y0, 0.0, y0 + 6.4];
        self.b.storeys[s]
            .outlines
            .push(rect(g[0], g[1], g[2], g[3]));
        Some((self.room(s, RoomKind::Garage, g[0], g[1], g[2], g[3]), g))
    }

    fn garage_openings(&mut self, s: usize, g: Option<(Id, [f64; 4])>, cars: u32) {
        let Some((id, r)) = g else { return };
        let w = r[2] - r[0];
        let gd = OpeningStyle::GarageDoor;
        match cars.min(3) {
            1 => self.outside(s, id, FRONT, gd, r[0] + w / 2.0, [2.74, 0.0, 2.13]),
            2 => self.outside(s, id, FRONT, gd, r[0] + w / 2.0, [4.88, 0.0, 2.13]),
            _ => {
                self.outside(s, id, FRONT, gd, r[0] + 3.1, [4.88, 0.0, 2.13]);
                self.outside(s, id, FRONT, gd, r[0] + 7.5, [2.74, 0.0, 2.13]);
            }
        }
        self.window(s, id, LEFT, r[1] + 3.4, SMALL);
        self.outside(
            s,
            id,
            BACK,
            OpeningStyle::ExteriorDoor,
            r[0] + 0.9,
            [0.91, 0.0, 2.08],
        );
    }

    fn colonial(&mut self, brief: &HouseBrief) {
        use OpeningStyle::{CasedOpening, ExteriorDoor, InteriorDoor, SlidingGlassDoor};
        use RoomKind as K;
        let w = brief.width.clamp(11.2, 15.0);
        let d = brief.depth.clamp(10.2, 13.0);
        let (h0, h1) = (3.0, 2.75);
        // hall column in the middle, wide enough for a stair and a way past it
        let hall = 2.45;
        let xa = ((w - hall) * 0.48 * 20.0).round() / 20.0;
        let xb = xa + hall;
        let (mid, back) = (d * 0.40, d * 0.60);
        let body = rect(0.0, 0.0, w, d);

        let g = self.storey(PLINTH, h0, vec![body.clone()]);
        let foyer = self.room(g, K::Hall, xa, 0.0, xb, back);
        let dining = self.room(g, K::Dining, 0.0, 0.0, xa, mid);
        let study = self.room(g, K::Office, xb, 0.0, w, d * 0.36);
        let living = self.room(g, K::Living, xb, d * 0.36, w, d);
        let kitchen = self.room(g, K::Kitchen, 0.0, back, xb, d);
        let laundry = self.room(g, K::Laundry, 0.0, mid, xa - 1.9, back);
        let powder = self.room(g, K::Bathroom, xa - 1.9, mid, xa, back);
        let garage = self.garage(g, brief.garage, 0.9);

        // sixteen risers up along the right side of the hall
        let (rise, run, foot, wide) = (h0 / 16.0, 0.27, 1.75, 1.0);
        let x = xb - 0.075 - wide / 2.0;
        let head = foot + 15.0 * run;
        self.b.storeys[g].stairs.push(Stair {
            id: Id::of(&[self.seed, 0x57a1]),
            width: wide,
            flights: vec![vec![[x, foot], [x, head]]],
            rise,
            run,
            hole: rect(x - wide / 2.0 - 0.02, foot + 3.0 * run, xb - 0.06, head),
        });
        self.walls(g);
        let (l1, l2) = (xa * 0.27, xa * 0.73);
        let (r1, r2) = (xb + (w - xb) * 0.27, xb + (w - xb) * 0.73);
        let xm = (xa + xb) / 2.0;
        self.outside(g, foyer, FRONT, ExteriorDoor, xm, [0.95, 0.0, 2.08]);
        for x in [l1, l2] {
            self.window(g, dining, FRONT, x, TALL);
        }
        for x in [r1, r2] {
            self.window(g, study, FRONT, x, TALL);
        }
        self.door(g, foyer, dining, CasedOpening, 1.5, mid * 0.36);
        self.door(g, foyer, study, InteriorDoor, 0.86, 0.75);
        self.door(g, foyer, kitchen, CasedOpening, 1.05, xa + 0.68);
        self.door(g, foyer, powder, InteriorDoor, 0.71, back - 0.95);
        self.door(g, kitchen, laundry, InteriorDoor, 0.81, (xa - 1.9) * 0.5);
        self.door(
            g,
            kitchen,
            living,
            CasedOpening,
            2.6,
            back + (d - back) * 0.5,
        );
        self.door(g, living, study, InteriorDoor, 0.81, w - 0.9);
        if let Some((gid, _)) = garage {
            self.door(g, laundry, gid, InteriorDoor, 0.86, back - 0.75);
            self.garage_openings(g, garage, brief.garage);
        } else {
            self.window(g, laundry, LEFT, (mid + back) / 2.0, SMALL);
            self.window(g, dining, LEFT, mid * 0.5, TALL);
        }
        self.window(g, kitchen, BACK, xa * 0.42, SINK);
        self.outside(
            g,
            kitchen,
            BACK,
            SlidingGlassDoor,
            xa + 0.9,
            [1.83, 0.0, 2.05],
        );
        for x in [r1, r2] {
            self.window(g, living, BACK, x, WIDE);
        }
        self.window(g, living, RIGHT, d * 0.36 + 1.4, TALL);
        self.window(g, living, RIGHT, d - 1.4, TALL);
        self.window(g, study, RIGHT, d * 0.18, TALL);

        // upstairs
        let u = self.storey(PLINTH + h0, h1, vec![body.clone()]);
        let turn = (head + 1.55).max(d * 0.68);
        let landing = self.room(u, K::Hall, xa, 0.0, xb, turn);
        let bed2 = self.room(u, K::Bedroom, 0.0, 0.0, xa, d * 0.36);
        let bath = self.room(u, K::Bathroom, 1.75, d * 0.36, xa, d * 0.59);
        let clo2 = self.room(u, K::Closet, 0.0, d * 0.36, 1.75, d * 0.59);
        let bed3 = self.room(u, K::Bedroom, 0.0, d * 0.59, xa, d);
        let ensuite = self.room(u, K::Bathroom, xa, turn, xb, d);
        let bed4 = self.room(u, K::Bedroom, xb, 0.0, w, d * 0.32);
        let clo4 = self.room(u, K::Closet, xb, d * 0.32, xb + 1.6, d * 0.47);
        let walk = self.room(u, K::Closet, xb + 1.6, d * 0.32, w, d * 0.47);
        let master = self.room(u, K::Bedroom, xb, d * 0.47, w, d);
        self.walls(u);
        self.window(u, landing, FRONT, xm, BED);
        for (room, out, at) in [
            (bed2, FRONT, l1),
            (bed2, FRONT, l2),
            (bed4, FRONT, r1),
            (bed4, FRONT, r2),
            (bed3, BACK, l1),
            (bed3, BACK, l2),
            (master, BACK, r1),
            (master, BACK, r2),
            (bed2, LEFT, d * 0.18),
            (bed3, LEFT, d * 0.80),
            (bed4, RIGHT, d * 0.16),
            (master, RIGHT, d * 0.76),
        ] {
            self.window(u, room, out, at, BED);
        }
        self.window(u, ensuite, BACK, xm, SMALL);
        self.door(u, landing, bed2, InteriorDoor, 0.81, d * 0.36 - 0.75);
        self.door(u, landing, bath, InteriorDoor, 0.76, d * 0.59 - 0.70);
        self.door(u, bed2, clo2, InteriorDoor, 0.76, 0.9);
        self.door(u, landing, bed3, InteriorDoor, 0.81, d * 0.59 + 0.55);
        self.door(u, landing, bed4, InteriorDoor, 0.81, 0.85);
        self.door(u, bed4, clo4, InteriorDoor, 0.76, xb + 0.8);
        self.door(u, landing, master, InteriorDoor, 0.86, head + 0.75);
        self.door(u, master, walk, InteriorDoor, 0.76, xb + 2.4);
        self.door(u, master, ensuite, InteriorDoor, 0.76, turn + 1.0);

        self.roof(body, PLINTH + h0 + h1, 0.62);
        if let Some((_, r)) = garage {
            self.roof(rect(r[0], r[1], r[2], r[3]), PLINTH + h0, 0.5);
        }
    }

    fn ranch(&mut self, brief: &HouseBrief) {
        use OpeningStyle::{CasedOpening, ExteriorDoor, InteriorDoor, SlidingGlassDoor};
        use RoomKind as K;
        let w = brief.width.clamp(15.4, 21.0);
        let d = brief.depth.clamp(8.2, 10.5);
        let h = 2.75;
        // living side, then the bedroom wing from x = b
        let a = w * 0.27;
        let b = w * 0.445;
        let (c, e) = (b + (w - b) * 0.40, b + (w - b) * 0.62);
        let hall = d * 0.46;
        let hall1 = hall + 1.1;
        let body = rect(0.0, 0.0, w, d);
        let g = self.storey(PLINTH, h, vec![body.clone()]);
        let living = self.room(g, K::Living, 0.0, 0.0, a, d * 0.53);
        let foyer = self.room(g, K::Hall, a, 0.0, b, hall);
        let kitchen = self.room(g, K::Kitchen, 1.9, d * 0.53, a, d);
        let laundry = self.room(g, K::Laundry, 0.0, d * 0.53, 1.9, d);
        let dining = self.room(g, K::Dining, a, hall, b, d);
        let corridor = self.room(g, K::Hall, b, hall, e, hall1);
        let bed2 = self.room(g, K::Bedroom, b, 0.0, c, hall);
        let bed3 = self.room(g, K::Bedroom, c, 0.0, w, d * 0.38);
        let clo = self.room(g, K::Closet, c, d * 0.38, e, hall);
        let bath = self.room(g, K::Bathroom, b, hall1, b + 2.7, d);
        let ensuite = self.room(g, K::Bathroom, b + 2.7, hall1, e, d);
        let master = self.room(g, K::Bedroom, e, d * 0.38, w, d);
        let garage = self.garage(g, brief.garage, 0.6);
        self.walls(g);
        self.outside(
            g,
            foyer,
            FRONT,
            ExteriorDoor,
            (a + b) / 2.0,
            [0.95, 0.0, 2.08],
        );
        self.window(g, living, FRONT, a * 0.5, [2.4, 0.55, 1.55]);
        self.window(g, bed2, FRONT, (b + c) / 2.0, WIDE);
        self.window(g, bed3, FRONT, c + (w - c) * 0.3, BED);
        self.window(g, bed3, FRONT, c + (w - c) * 0.7, BED);
        self.window(g, bed3, RIGHT, d * 0.19, BED);
        self.window(g, master, RIGHT, d * 0.6, BED);
        self.window(g, master, RIGHT, d * 0.82, BED);
        self.window(g, master, BACK, (e + w) / 2.0, WIDE);
        self.window(g, bath, BACK, b + 1.35, SMALL);
        self.window(g, ensuite, BACK, (b + 2.7 + e) / 2.0, SMALL);
        self.window(g, kitchen, BACK, (1.9 + a) / 2.0, SINK);
        self.outside(
            g,
            dining,
            BACK,
            SlidingGlassDoor,
            (a + b) / 2.0,
            [1.75, 0.0, 2.05],
        );
        self.window(g, laundry, BACK, 0.95, SMALL);
        self.door(g, foyer, living, CasedOpening, 1.7, d * 0.27);
        self.door(g, foyer, dining, CasedOpening, 1.3, (a + b) / 2.0);
        self.door(g, dining, kitchen, CasedOpening, 2.0, d * 0.77);
        self.door(g, living, kitchen, CasedOpening, 1.2, 1.9 + 0.9);
        self.door(g, kitchen, laundry, InteriorDoor, 0.81, d * 0.53 + 0.6);
        self.door(g, dining, corridor, CasedOpening, 0.86, hall + 0.55);
        self.door(g, corridor, bed2, InteriorDoor, 0.81, b + 0.8);
        self.door(g, corridor, bath, InteriorDoor, 0.76, b + 1.9);
        self.door(g, corridor, master, InteriorDoor, 0.86, hall + 0.55);
        self.door(g, corridor, clo, InteriorDoor, 0.76, (c + e) / 2.0);
        self.door(g, master, ensuite, InteriorDoor, 0.76, hall1 + 0.9);
        // the corridor closet is a passage to the third bedroom
        self.door(g, clo, bed3, InteriorDoor, 0.76, (c + e) / 2.0);
        if let Some((gid, _)) = garage {
            self.door(g, laundry, gid, InteriorDoor, 0.86, d * 0.53 + 0.65);
            self.garage_openings(g, garage, brief.garage);
        } else {
            self.window(g, living, LEFT, d * 0.27, WIDE);
        }
        self.roof(body, PLINTH + h, 0.42);
        if let Some((_, r)) = garage {
            self.roof(rect(r[0], r[1], r[2], r[3]), PLINTH + h, 0.42);
        }
    }
}

/// Flips a building left to right in place.
pub fn mirror(b: &mut Building) {
    let (lo, hi, _) = b.extent();
    let m = lo[0] + hi[0];
    let turn = |l: &mut Vec<P2>| {
        for p in l.iter_mut() {
            p[0] = m - p[0];
        }
        l.reverse();
    };
    for st in &mut b.storeys {
        st.outlines.iter_mut().for_each(turn);
        for r in &mut st.rooms {
            turn(&mut r.outline);
            for i in &mut r.items {
                i.position[0] = m - i.position[0];
                i.yaw = -i.yaw;
            }
        }
        for w in &mut st.walls {
            let l = w.length();
            // ends swap, so the room stays on the left
            (w.a, w.b) = ([m - w.b[0], w.b[1]], [m - w.a[0], w.a[1]]);
            for o in &mut w.openings {
                o.along = l - o.along;
                o.hinge_at_a = !o.hinge_at_a;
            }
            w.openings.reverse();
        }
        for s in &mut st.stairs {
            for p in s.flights.iter_mut().flatten() {
                p[0] = m - p[0];
            }
            turn(&mut s.hole);
        }
    }
    for r in &mut b.roofs {
        turn(&mut r.outline);
    }
}

/// People sit around something: the sofa faces the television across a rug and a low table,
/// armchairs close the circle, and doors stay free.
fn fit_living(b: &mut Building, s: usize) {
    use ItemKind as I;
    let st = &mut b.storeys[s];
    let walls = &st.walls;
    for room in st
        .rooms
        .iter_mut()
        .filter(|r| r.kind == RoomKind::Living && !r.locked)
    {
        let (lo, hi) = room.bounds();
        let id = room.id;
        // floor to keep free in front of every door
        let doors: Vec<P2> = walls
            .iter()
            .filter(|w| w.sides.contains(&id))
            .flat_map(|w| {
                w.openings
                    .iter()
                    .filter(|o| !o.style.is_window())
                    .map(|o| w.at(o.along, 0.0))
            })
            .collect();
        // sides of the room: middle of the longest stretch without openings, way into the room
        let mut best: Option<(f64, P2, P2, f64)> = None;
        for (k, at, n) in [
            (0, lo[0], [1.0, 0.0]),
            (0, hi[0], [-1.0, 0.0]),
            (1, lo[1], [0.0, 1.0]),
            (1, hi[1], [0.0, -1.0]),
        ] {
            let along = 1 - k;
            let mut cuts = vec![(lo[along], lo[along]), (hi[along], hi[along])];
            for w in walls.iter().filter(|w| {
                w.sides.contains(&id) && (w.a[k] - at).abs() < 1e-6 && (w.b[k] - at).abs() < 1e-6
            }) {
                for o in &w.openings {
                    let c = w.at(o.along, 0.0)[along];
                    cuts.push((c - o.width / 2.0 - 0.12, c + o.width / 2.0 + 0.12));
                }
            }
            cuts.sort_by(|a, b| a.0.total_cmp(&b.0));
            let deep = hi[k] - lo[k];
            for c in cuts.windows(2) {
                let span = c[1].0 - c[0].1;
                if span < 1.95 || deep < 3.3 {
                    continue;
                }
                // the seats stay in the middle of the room as far as the free wall allows
                let room_mid = (lo[along] + hi[along]) / 2.0;
                let u = room_mid.clamp(c[0].1 + 0.95, c[1].0 - 0.95);
                let mut p = [at, at];
                p[along] = u;
                let sofa = (deep - 0.55).min(3.55);
                let q = [p[0] + n[0] * sofa, p[1] + n[1] * sofa];
                let blocked = doors
                    .iter()
                    .filter(|d| (d[0] - q[0]).abs() < 1.45 && (d[1] - q[1]).abs() < 1.45)
                    .count();
                let score =
                    3.0 - (u - room_mid).abs() - 2.0 * blocked as f64 - (deep - 4.2).abs() * 0.3;
                if best.is_none_or(|b| score > b.0) {
                    best = Some((score, p, n, deep));
                }
            }
        }
        let Some((_, p, n, deep)) = best else {
            continue;
        };
        let side = [-n[1], n[0]];
        let wide = if n[0].abs() > 0.5 {
            hi[1] - lo[1]
        } else {
            hi[0] - lo[0]
        };
        // yaw that turns an item's front towards a direction
        let face = |d: P2| d[0].atan2(-d[1]);
        let at = |u: f64, v: f64| [p[0] + side[0] * u + n[0] * v, p[1] + side[1] * u + n[1] * v];
        let mut new: Vec<Item> = Vec::new();
        let mut put = |kind: I, q: P2, z: f64, yaw: f64, size: [f64; 3], parent: Id| {
            let i = Id::of(&[id.0, new.len() as u64, kind as u64, 0x11f1]);
            new.push(Item {
                id: i,
                kind,
                position: [q[0], q[1], z],
                yaw,
                size,
                parent,
                variant: i.0,
            });
            i
        };
        let tv = face(n);
        let unit = put(
            I::MediaUnit,
            at(0.0, 0.30),
            0.0,
            tv,
            [1.80, 0.42, 0.50],
            Id::NONE,
        );
        put(
            I::Television,
            at(0.0, 0.30),
            0.50,
            tv,
            [1.45, 0.22, 0.88],
            unit,
        );
        let v = (deep - 0.55).min(3.55);
        let back = face([-n[0], -n[1]]);
        put(I::Sofa, at(0.0, v), 0.0, back, [2.20, 0.95, 0.84], Id::NONE);
        put(
            I::Rug,
            at(0.0, v - 1.05),
            0.0,
            tv,
            [3.0, 2.1, 0.012],
            Id::NONE,
        );
        let table = put(
            I::CoffeeTable,
            at(0.0, v - 0.475 - 0.45 - 0.30),
            0.012,
            tv,
            [1.20, 0.60, 0.42],
            Id::NONE,
        );
        let t = at(0.0, v - 1.225);
        put(
            I::Books,
            [t[0] + side[0] * 0.28, t[1] + side[1] * 0.28],
            0.432,
            tv + 0.3,
            [0.28, 0.21, 0.09],
            table,
        );
        put(
            I::Mug,
            [t[0] - side[0] * 0.30, t[1] - side[1] * 0.30],
            0.432,
            0.4,
            [0.09, 0.09, 0.10],
            table,
        );
        for sign in [1.0f64, -1.0] {
            let u = sign * 1.78;
            let q = at(u, v - 1.45);
            let fits = q[0] - 0.52 > lo[0]
                && q[0] + 0.52 < hi[0]
                && q[1] - 0.52 > lo[1]
                && q[1] + 0.52 < hi[1];
            if fits
                && !doors
                    .iter()
                    .any(|d| (d[0] - q[0]).abs() < 1.0 && (d[1] - q[1]).abs() < 1.0)
            {
                let to = [t[0] - q[0], t[1] - q[1]];
                put(I::Armchair, q, 0.0, face(to), [0.82, 0.84, 0.84], Id::NONE);
            }
            let e = at(sign * 1.38, v + 0.12);
            if wide / 2.0 > 1.7
                && !doors
                    .iter()
                    .any(|d| (d[0] - e[0]).abs() < 0.8 && (d[1] - e[1]).abs() < 0.8)
                && e[0] - 0.24 > lo[0]
                && e[0] + 0.24 < hi[0]
                && e[1] - 0.24 > lo[1]
                && e[1] + 0.24 < hi[1]
            {
                let n = put(I::Nightstand, e, 0.0, back, [0.45, 0.42, 0.55], Id::NONE);
                put(I::Lamp, e, 0.55, 0.0, [0.38, 0.38, 0.60], n);
            }
        }
        // keep what else stood here if it is not in the way
        let reach = |i: &Item| i.size[0].hypot(i.size[1]) / 2.0;
        let mut keep: Vec<Item> = Vec::new();
        for i in &room.items {
            let seats = matches!(
                i.kind,
                I::MediaUnit
                    | I::Television
                    | I::Sofa
                    | I::Rug
                    | I::CoffeeTable
                    | I::Books
                    | I::Mug
                    | I::Armchair
            );
            let high = i.position[2] > 1.0;
            let q = [i.position[0], i.position[1]];
            let hits = new.iter().any(|j| {
                let d = (q[0] - j.position[0]).hypot(q[1] - j.position[1]);
                j.kind != I::Rug
                    && d < if high {
                        1.2 * f64::from(u8::from(j.kind == I::Television))
                    } else {
                        (reach(i) + reach(j)) * 0.86
                    }
            });
            if !(seats || hits && i.kind != I::CeilingLight) {
                keep.push(*i);
            }
        }
        new.extend(keep);
        room.items = new;
    }
}

/// Cars stand nose out in the bays of the garage.
fn park(b: &mut Building, s: usize) {
    for r in b.storeys[s]
        .rooms
        .iter_mut()
        .filter(|r| r.kind == RoomKind::Garage)
    {
        let (lo, hi) = r.bounds();
        if let Some(c) = r.items.iter_mut().find(|i| i.kind == ItemKind::Car) {
            c.yaw = 0.0;
            c.position[0] = lo[0] + ((hi[0] - lo[0]) / 2.0).min(1.85);
            c.position[1] = lo[1] + 0.75 + c.size[1] / 2.0;
        }
    }
}

/// Height of counters, and depth of the cabinets under them.
const COUNTER: f64 = 0.915;
const DEEP: f64 = 0.62;

/// Lays out a fitted kitchen in every kitchen of a storey: an L of cabinets from the corner of
/// the left and back walls, sink under the window, stove with its hood on the other leg, fridge
/// at the end, and an island if people can still pass it.
fn fit_kitchens(b: &mut Building, s: usize) {
    use ItemKind as I;
    use std::f64::consts::{FRAC_PI_2, PI};
    let ceiling = ceiling(b, s);
    let st = &mut b.storeys[s];
    let walls = &st.walls;
    for room in st
        .rooms
        .iter_mut()
        .filter(|r| r.kind == RoomKind::Kitchen && !r.locked)
    {
        let (lo, hi) = room.bounds();
        // openings along a side of the room, as spans in room coordinates
        let spans = |k: usize, at: f64, windows: bool| -> Vec<(f64, f64)> {
            let mut v: Vec<(f64, f64)> = walls
                .iter()
                .filter(|w| {
                    w.sides.contains(&room.id)
                        && (w.a[k] - at).abs() < 1e-6
                        && (w.b[k] - at).abs() < 1e-6
                })
                .flat_map(|w| {
                    let (a, z) = (w.a[1 - k], w.b[1 - k]);
                    let dir = (z - a).signum();
                    w.openings
                        .iter()
                        .filter(move |o| o.style.is_window() == windows)
                        .map(move |o| {
                            (
                                a + dir * o.along - o.width / 2.0,
                                a + dir * o.along + o.width / 2.0,
                            )
                        })
                })
                .collect();
            v.sort_by(|a, b| a.0.total_cmp(&b.0));
            v
        };
        let (x0, y1) = (lo[0] + 0.09, hi[1] - 0.09);
        let x_end = spans(1, hi[1], false)
            .first()
            .map_or(hi[0] - 0.07, |d| d.0 - 0.14);
        let y_end = spans(0, lo[0], false)
            .last()
            .map_or(lo[1] + 0.9, |d| d.1 + 0.14)
            .max(lo[1] + 0.75);
        let window = spans(1, hi[1], true).first().copied();
        let mut items: Vec<Item> = Vec::new();
        let id = room.id;
        let mut put = |kind: I, position: [f64; 3], yaw: f64, size: [f64; 3], parent: Id| {
            let n = Id::of(&[id.0, items.len() as u64, kind as u64, 0xf17]);
            items.push(Item {
                id: n,
                kind,
                position,
                yaw,
                size,
                parent,
                variant: n.0,
            });
            n
        };
        // one leg of the L: a list of widths filled from the corner
        let mut corner = |leg: usize, from: f64, kind: I, w: f64, h: f64, d: f64, z: f64| {
            let c = from + w / 2.0;
            let (p, yaw) = if leg == 0 {
                ([x0 + c, y1 - d / 2.0], 0.0)
            } else {
                ([x0 + d / 2.0, y1 - c], FRAC_PI_2)
            };
            put(kind, [p[0], p[1], z], yaw, [w, d, h], Id::NONE)
        };
        let (back, side) = (x_end - x0, y1 - y_end);
        let glazed =
            |a: f64, z: f64| window.is_some_and(|w| x0 + z > w.0 - 0.09 && x0 + a < w.1 + 0.09);
        // back leg, fridge at its end if the side leg is short
        let fridge_back = side < DEEP + 2.5;
        let back_len = back - if fridge_back { 0.95 } else { 0.0 };
        corner(0, 0.0, I::BaseCabinet, DEEP, COUNTER, DEEP, 0.0);
        let sink_c = window
            .map_or(back_len / 2.0, |w| (w.0 + w.1) / 2.0 - x0)
            .clamp(DEEP + 0.42, (back_len - 0.42).max(DEEP + 0.42));
        let (sa, sz) = (sink_c - 0.42, sink_c + 0.42);
        let sink = corner(0, sa, I::BaseCabinet, 0.84, COUNTER, DEEP, 0.0);
        let mut top: Vec<(usize, f64, f64)> = Vec::new();
        let mut fill = |corner: &mut dyn FnMut(usize, f64, I, f64, f64, f64, f64) -> Id,
                        leg: usize,
                        a: f64,
                        z: f64,
                        first: Option<I>| {
            let mut a = a;
            if let Some(k) = first.filter(|_| z - a > 0.6) {
                corner(leg, a, k, 0.60, COUNTER, DEEP, 0.0);
                top.push((leg, a, a + 0.60));
                a += 0.60;
            }
            let n = ((z - a) / 0.62).round().max(1.0);
            let w = (z - a) / n;
            for k in 0..n as usize {
                if w > 0.14 {
                    let from = a + w * k as f64;
                    corner(leg, from, I::BaseCabinet, w, COUNTER, DEEP, 0.0);
                    top.push((leg, from, from + w));
                }
            }
        };
        fill(&mut corner, 0, DEEP, sa, None);
        fill(&mut corner, 0, sz, back_len, Some(I::Dishwasher));
        let fridge = [0.91, 0.76, 1.78];
        if fridge_back {
            corner(
                0,
                back - 0.93,
                I::Fridge,
                fridge[0],
                fridge[2],
                fridge[1],
                0.0,
            );
        }
        // side leg
        let side_len = side - if fridge_back { 0.0 } else { 0.95 };
        let stove = (DEEP + side_len) / 2.0;
        fill(&mut corner, 1, DEEP, stove - 0.38, None);
        corner(1, stove - 0.38, I::Stove, 0.76, COUNTER, 0.66, 0.0);
        corner(1, stove - 0.38, I::RangeHood, 0.76, 0.80, 0.50, 1.62);
        fill(&mut corner, 1, stove + 0.38, side_len, None);
        if !fridge_back {
            corner(
                1,
                side - 0.93,
                I::Fridge,
                fridge[0],
                fridge[2],
                fridge[1],
                0.0,
            );
        }
        // wall cabinets above the counters, not in front of the window
        let (wall_z, wall_h, wall_d) = (1.40, 0.99, 0.33);
        corner(0, 0.0, I::WallCabinet, DEEP, wall_h, wall_d, wall_z);
        corner(
            1,
            wall_d,
            I::WallCabinet,
            DEEP - wall_d,
            wall_h,
            wall_d,
            wall_z,
        );
        for (leg, a, z) in top {
            if leg == 1 || !glazed(a, z) {
                corner(leg, a, I::WallCabinet, z - a, wall_h, wall_d, wall_z);
            }
        }
        // things on the counters
        let on = |items: &[Item], id: Id| items.iter().find(|i| i.id == id).copied();
        put(
            I::Sink,
            [x0 + sink_c, y1 - DEEP / 2.0 - 0.02, COUNTER],
            0.0,
            [0.76, 0.48, 0.24],
            sink,
        );
        let place = |items: &mut Vec<Item>, kind: I, x: f64, y: f64, size: [f64; 3], yaw: f64| {
            let n = Id::of(&[id.0, items.len() as u64, kind as u64, 0xf18]);
            let parent = items
                .iter()
                .find(|i| {
                    i.kind == I::BaseCabinet
                        && (i.position[0] - x).abs() < 0.32
                        && (i.position[1] - y).abs() < 0.32
                })
                .map(|i| i.id);
            if let Some(p) = parent.and_then(|p| on(items, p)) {
                items.push(Item {
                    id: n,
                    kind,
                    position: [x, y, p.size[2]],
                    yaw,
                    size,
                    parent: p.id,
                    variant: n.0,
                });
            }
        };
        place(
            &mut items,
            I::Microwave,
            x0 + 0.33,
            y1 - 0.33,
            [0.50, 0.38, 0.29],
            FRAC_PI_2 / 2.0,
        );
        place(
            &mut items,
            I::Plate,
            x0 + sz + 0.9,
            y1 - 0.3,
            [0.27, 0.27, 0.09],
            0.0,
        );
        place(
            &mut items,
            I::Mug,
            x0 + sa - 0.2,
            y1 - 0.22,
            [0.09, 0.09, 0.10],
            0.5,
        );
        // what is left of the floor
        let (free_x, free_y) = (hi[0] - 0.07 - (x0 + DEEP), y1 - DEEP - lo[1] - 0.07);
        let mut table_x = (lo[0] + hi[0]) / 2.0 + 0.4;
        let mut table_y = lo[1] + free_y / 2.0;
        let island = free_y > 1.06 + 0.95 + 0.95 && free_x > 1.06 + 1.5 + 0.9;
        if island {
            let w = (free_x - 1.06 - if free_x > 5.0 { 2.9 } else { 0.9 }).clamp(1.5, 2.4);
            let c = [x0 + DEEP + 1.06 + w / 2.0, y1 - DEEP - 1.06 - 0.475];
            let n = Id::of(&[id.0, 0x151a]);
            items.push(Item {
                id: n,
                kind: I::KitchenIsland,
                position: [c[0], c[1], 0.0],
                yaw: 0.0,
                size: [w, 0.95, COUNTER],
                parent: Id::NONE,
                variant: n.0,
            });
            let stools = (w / 0.68).floor() as usize;
            for k in 0..stools {
                let x = c[0] + w * ((k as f64 + 0.5) / stools as f64 - 0.5);
                let m = Id::of(&[id.0, 0x570, k as u64]);
                items.push(Item {
                    id: m,
                    kind: I::Stool,
                    position: [x, c[1] - 0.52, 0.0],
                    yaw: PI,
                    size: [0.40, 0.40, 0.66],
                    parent: Id::NONE,
                    variant: 7,
                });
            }
            let f = Id::of(&[id.0, 0xf2]);
            items.push(Item {
                id: f,
                kind: I::Plate,
                position: [c[0] + w * 0.22, c[1] + 0.1, COUNTER],
                yaw: 0.0,
                size: [0.34, 0.34, 0.12],
                parent: n,
                variant: 1,
            });
            for k in 0..2 {
                let m = Id::of(&[id.0, 0x9e4d, k]);
                let x = c[0] + w * (k as f64 * 0.5 - 0.25);
                items.push(Item {
                    id: m,
                    kind: I::CeilingLight,
                    position: [x, c[1], 1.62],
                    yaw: 0.0,
                    size: [0.30, 0.30, ceiling - 1.62],
                    parent: Id::NONE,
                    variant: 1,
                });
            }
            table_x = (c[0] + w / 2.0 + hi[0]) / 2.0 + 0.1;
            table_y = lo[1] + (hi[1] - lo[1]) * 0.5;
        }
        // breakfast table, clear of the cabinets and the island
        let size = [1.05, 1.05, 0.75];
        let r = 0.525 + 0.45;
        let clear = |c: P2| {
            c[0] - r > lo[0]
                && c[0] + r < hi[0]
                && c[1] - r > lo[1]
                && c[1] + r < hi[1]
                && !items.iter().any(|i| {
                    let (a, d) = if i.yaw.abs() > 1.0 && i.yaw.abs() < 2.0 {
                        (i.size[1], i.size[0])
                    } else {
                        (i.size[0], i.size[1])
                    };
                    i.position[2] < 1.0
                        && (i.position[0] - c[0]).abs() < a / 2.0 + r
                        && (i.position[1] - c[1]).abs() < d / 2.0 + r
                })
        };
        if clear([table_x, table_y]) {
            let n = Id::of(&[id.0, 0x7ab]);
            items.push(Item {
                id: n,
                kind: I::DiningTable,
                position: [table_x, table_y, 0.0],
                yaw: 0.0,
                size,
                parent: Id::NONE,
                variant: 2,
            });
            for k in 0..4 {
                let a = f64::from(k) * FRAC_PI_2;
                let m = Id::of(&[id.0, 0xc4a, k as u64]);
                // a chair's front looks at the table
                let p = [table_x + a.sin() * 0.62, table_y + a.cos() * 0.62, 0.0];
                items.push(Item {
                    id: m,
                    kind: I::Chair,
                    position: p,
                    yaw: -a,
                    size: [0.46, 0.50, 0.92],
                    parent: Id::NONE,
                    variant: 2,
                });
            }
            let f = Id::of(&[id.0, 0xf3]);
            items.push(Item {
                id: f,
                kind: I::Plant,
                position: [table_x, table_y, 0.75],
                yaw: 0.0,
                size: [0.26, 0.26, 0.34],
                parent: n,
                variant: 3,
            });
        }
        for k in 0..3 {
            let x = lo[0] + (hi[0] - lo[0]) * (f64::from(k) + 0.5) / 3.0;
            let n = Id::of(&[id.0, 0x11e, k as u64]);
            items.push(Item {
                id: n,
                kind: I::CeilingLight,
                position: [x, y1 - 1.15, ceiling - 0.02],
                yaw: 0.0,
                size: [0.16, 0.16, 0.02],
                parent: Id::NONE,
                variant: 0,
            });
        }
        room.items = items;
    }
}

/// Finished ceiling above the finished floor.
#[must_use]
pub fn ceiling(b: &Building, s: usize) -> f64 {
    let above = if s + 1 == b.storeys.len() {
        0.001
    } else {
        b.construction.floor().depth
    };
    b.storeys[s].height - above - DRYWALL
}
