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
    /// Queen Anne of about 1890: a corner tower in the parlor, a porch around it, a library wing
    /// under its own gable, a dining room bay and open fires back to back on two chimneys.
    Victorian,
    /// Two-storey brick shop of a main street with a flat above it, between two party walls. The
    /// seed picks the trade, see [`crate::mainstreet::Trade`].
    Shop,
}

impl HouseForm {
    /// Built between 1880 and 1905.
    #[must_use]
    pub fn is_old(self) -> bool {
        matches!(self, Self::Victorian | Self::Shop)
    }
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
            HouseForm::Victorian => (10.4, 12.2),
            HouseForm::Shop => (7.4, 14.6),
        };
        Self {
            form,
            width,
            depth,
            // its stable stood at the back of the lot
            garage: if form.is_old() { 0 } else { 2 },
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
    /// Height of doors and of cased openings.
    head: [f64; 2],
}

/// Plans, walls and furnishes a house. The front faces -Y.
#[must_use]
pub fn house(brief: &HouseBrief) -> Building {
    let mut d = Draft {
        seed: brief.seed,
        b: Building {
            name: format!("{:?} {}", brief.form, brief.seed),
            usage: if brief.form == HouseForm::Shop {
                Usage::Shop
            } else {
                Usage::House
            },
            construction: Construction::TimberFrame,
            seed: brief.seed,
            era: if brief.form.is_old() {
                Era::Victorian
            } else {
                Era::Modern
            },
            ..Default::default()
        },
        head: if brief.form.is_old() {
            [2.30, 2.55]
        } else {
            [2.05, 2.25]
        },
    };
    match brief.form {
        HouseForm::Colonial => d.colonial(brief),
        HouseForm::Ranch => d.ranch(brief),
        HouseForm::Victorian => d.victorian(brief),
        HouseForm::Shop => d.shop(brief),
    }
    if brief.furnished {
        for s in 0..d.b.storeys.len() {
            furnish_storey(&mut d.b, s);
            fit_kitchens(&mut d.b, s);
            fit_living(&mut d.b, s);
            fit_parlor(&mut d.b, s);
            park(&mut d.b, s);
            fit_shop(&mut d.b, s);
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
        let height = self.head[usize::from(style == OpeningStyle::CasedOpening)];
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

    /// Window in the middle of the outermost wall that faces `out`, for bays and towers.
    fn pane(&mut self, s: usize, room: Id, out: P2, size: Size) {
        let facing = |w: &Wall| {
            let l = w.length();
            ((w.b[1] - w.a[1]) * out[0] - (w.b[0] - w.a[0]) * out[1]) / l / out[0].hypot(out[1])
        };
        let walls = &self.b.storeys[s].walls;
        let found = (0..walls.len())
            .filter(|&i| walls[i].sides == [room, Id::NONE] && facing(&walls[i]) > 0.95)
            .max_by(|&a, &b| {
                let far = |w: &Wall| w.a[0] * out[0] + w.a[1] * out[1];
                far(&walls[a]).total_cmp(&far(&walls[b]))
            });
        if let Some(i) = found {
            let along = walls[i].length() / 2.0;
            self.opening(s, i, OpeningStyle::DoubleHung, along, size, Id::NONE);
        }
    }

    /// Fireplace against a level wall at `y`, in the room on the side `up` of it.
    fn hearth(&mut self, s: usize, room: Id, x: f64, y: f64, up: bool) {
        let ceiling = ceiling(&self.b, s);
        let deep = 0.42;
        let off = foreplay_hometown::model::WallAssembly::TimberInterior.thickness() / 2.0;
        let side = if up { 1.0 } else { -1.0 };
        let id = Id::of(&[room.0, 0xf17e]);
        let Some((_, r)) = self.b.room_mut(room) else {
            return;
        };
        r.items.push(Item {
            id,
            kind: ItemKind::Fireplace,
            position: [x, y + side * (off + 0.001 + deep / 2.0), 0.0],
            yaw: if up { std::f64::consts::PI } else { 0.0 },
            size: [1.50, deep, ceiling - 0.001],
            parent: Id::NONE,
            variant: id.0,
        });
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

    fn victorian(&mut self, brief: &HouseBrief) {
        use OpeningStyle::{CasedOpening, ExteriorDoor, InteriorDoor};
        use RoomKind as K;
        const LONG: Size = [0.86, 0.50, 2.10];
        const UP: Size = [0.80, 0.62, 1.85];
        const SLIM: Size = [0.62, 0.62, 1.70];
        const LAMP: Size = [0.72, 0.72, 1.45];
        let w = brief.width.clamp(9.9, 12.4);
        let d = brief.depth.clamp(11.6, 14.4);
        let plinth = 0.86;
        let (h0, h1, h2) = (3.65, 3.35, 2.85);
        // tower: an octagon this far from its middle to its sides, so set that the front and
        // left walls meet it at its corners
        let r = 1.70;
        let k = r * (std::f64::consts::SQRT_2 - 1.0);
        let round = [
            [0.0, k + r],
            [k - r, 2.0 * k],
            [k - r, 0.0],
            [0.0, k - r],
            [2.0 * k, k - r],
            [k + r, 0.0],
        ];
        let xa = (w * 0.355).max(k + r + 1.25);
        let xb = xa + 2.70;
        let wing = 2.30;
        let (yl, y1, y2) = (d * 0.33, d * 0.40, d * 0.72);
        // dining room bay
        let yb = (yl + y2) / 2.0;
        let bay = [
            [w, yb - 1.45],
            [w + 0.80, yb - 0.65],
            [w + 0.80, yb + 0.65],
            [w, yb + 1.45],
        ];
        let tower = |v: &mut Vec<P2>| v.extend(round);
        let body = |bayed: bool| {
            let mut v = vec![[xb, 0.0], [xb, -wing], [w, -wing]];
            if bayed {
                v.extend(bay);
            }
            v.extend([[w, d], [0.0, d]]);
            tower(&mut v);
            v
        };
        let parlor_like = |y0: f64| {
            let mut v = vec![[xa, y0], [xa, y1], [0.0, y1]];
            tower(&mut v);
            v
        };

        let g = self.storey(plinth, h0, vec![body(true)]);
        let hall = self.room(g, K::Hall, xa, 0.0, xb, y2);
        let parlor = self.room(g, K::Living, 0.0, 0.0, xa, y1);
        self.shape(g, parlor, parlor_like(0.0));
        let library = self.room(g, K::Office, xb, -wing, w, yl);
        let dining = self.room(g, K::Dining, xb, yl, w, y2);
        let mut round_table = vec![[xb, yl], [w, yl]];
        round_table.extend(bay);
        round_table.extend([[w, y2], [xb, y2]]);
        self.shape(g, dining, round_table);
        let sitting = self.room(g, K::Living, 0.0, y1, xa, y2);
        let bath = self.room(g, K::Bathroom, 0.0, y2, 1.70, d);
        let laundry = self.room(g, K::Laundry, 1.70, y2, xa, d);
        let kitchen = self.room(g, K::Kitchen, xa, y2, w, d);

        // twenty risers up along the right side of the hall
        let (rise, run, foot, wide) = (h0 / 20.0, 0.27, 1.95, 1.05);
        let x = xb - 0.075 - wide / 2.0;
        let head = foot + 19.0 * run;
        self.b.storeys[g].stairs.push(Stair {
            id: Id::of(&[self.seed, 0x57a1]),
            width: wide,
            flights: vec![vec![[x, foot], [x, head]]],
            rise,
            run,
            hole: rect(x - wide / 2.0 - 0.02, foot + 4.0 * run, xb - 0.06, head),
        });
        self.walls(g);
        let fronts: [P2; 5] = [
            [0.0, -1.0],
            [1.0, -1.0],
            [-1.0, -1.0],
            [-1.0, 0.0],
            [-1.0, 1.0],
        ];
        for out in fronts {
            self.pane(g, parlor, out, LONG);
        }
        let (r1, r2) = (xb + (w - xb) * 0.32, xb + (w - xb) * 0.68);
        self.outside(g, hall, FRONT, ExteriorDoor, xa + 0.86, [1.02, 0.0, 2.45]);
        for x in [r1, r2] {
            self.window(g, library, FRONT, x, LONG);
        }
        self.window(g, library, RIGHT, -wing * 0.35, LONG);
        self.window(g, library, RIGHT, yl * 0.45, LONG);
        for out in [[1.0, 0.0], [1.0, -1.0], [1.0, 1.0]] {
            self.pane(g, dining, out, LONG);
        }
        self.window(g, sitting, LEFT, (y1 + y2) / 2.0 - 0.85, LONG);
        self.window(g, sitting, LEFT, (y1 + y2) / 2.0 + 0.85, LONG);
        self.window(g, kitchen, BACK, xa + (w - xa) * 0.42, SINK);
        self.window(g, kitchen, RIGHT, (y2 + d) / 2.0, UP);
        self.window(g, bath, LEFT, (y2 + d) / 2.0, SMALL);
        let mud = (1.70 + xa) / 2.0;
        self.outside(g, laundry, BACK, ExteriorDoor, mud, [0.86, 0.0, 2.10]);
        // sliding doors stand open between hall, parlor and sitting room
        self.door(g, hall, parlor, CasedOpening, 1.65, 2.9);
        self.door(g, parlor, sitting, CasedOpening, 1.50, 0.98);
        self.door(g, hall, library, InteriorDoor, 0.86, 1.10);
        self.door(g, hall, dining, CasedOpening, 1.15, y2 - 0.82);
        self.door(g, hall, sitting, InteriorDoor, 0.86, y2 - 0.85);
        self.door(g, hall, kitchen, InteriorDoor, 0.81, xa + 0.75);
        self.door(g, kitchen, laundry, InteriorDoor, 0.81, y2 + 1.0);
        self.door(g, dining, kitchen, InteriorDoor, 0.81, w - 0.85);
        self.door(g, laundry, bath, InteriorDoor, 0.76, d - 0.75);

        let u = self.storey(plinth + h0, h1, vec![body(false)]);
        let landing = self.room(u, K::Hall, xa, 0.0, xb, y2);
        let tower_bed = self.room(u, K::Bedroom, 0.0, 0.0, xa, y1);
        self.shape(u, tower_bed, parlor_like(0.0));
        let front_bed = self.room(u, K::Bedroom, xb, -wing, w, yl);
        let side_bed = self.room(u, K::Bedroom, xb, yl, w, y2);
        let left_bed = self.room(u, K::Bedroom, 0.0, y1, xa, y2);
        let bath2 = self.room(u, K::Bathroom, xa, y2, xb, d);
        let robes = self.room(u, K::Closet, 0.0, y2, xa, d);
        let sewing = self.room(u, K::Office, xb, y2, w, d);
        self.walls(u);
        for out in fronts {
            self.pane(u, tower_bed, out, UP);
        }
        self.window(u, landing, FRONT, xa + 0.86, SLIM);
        self.window(u, landing, FRONT, xb - 0.75, SLIM);
        for x in [r1, r2] {
            self.window(u, front_bed, FRONT, x, UP);
        }
        self.window(u, front_bed, RIGHT, yl * 0.40, UP);
        self.window(u, side_bed, RIGHT, yb - 0.75, UP);
        self.window(u, side_bed, RIGHT, yb + 0.75, UP);
        self.window(u, left_bed, LEFT, (y1 + y2) / 2.0 - 0.8, UP);
        self.window(u, left_bed, LEFT, (y1 + y2) / 2.0 + 0.8, UP);
        self.window(u, bath2, BACK, (xa + xb) / 2.0, SMALL);
        self.window(u, robes, BACK, xa / 2.0, SMALL);
        self.window(u, sewing, BACK, (xb + w) / 2.0, UP);
        self.window(u, sewing, RIGHT, (y2 + d) / 2.0, UP);
        self.door(u, landing, tower_bed, InteriorDoor, 0.81, 2.9);
        self.door(u, landing, front_bed, InteriorDoor, 0.81, 1.10);
        self.door(u, landing, left_bed, InteriorDoor, 0.81, y1 + 0.8);
        self.door(u, landing, side_bed, InteriorDoor, 0.81, y2 - 0.70);
        self.door(u, landing, bath2, InteriorDoor, 0.76, xa + 0.75);
        self.door(u, left_bed, robes, InteriorDoor, 0.76, 0.85);
        self.door(u, side_bed, sewing, InteriorDoor, 0.81, w - 0.85);

        // two chimneys, each with four fires back to back
        let (c1, c2) = (2.72_f64.min(xa - 0.95), xb + (w - xb) * 0.5);
        for (s, a, b) in [(g, parlor, sitting), (u, tower_bed, left_bed)] {
            self.hearth(s, a, c1, y1, false);
            self.hearth(s, b, c1, y1, true);
        }
        for (s, a, b) in [(g, library, dining), (u, front_bed, side_bed)] {
            self.hearth(s, a, c2, yl, false);
            self.hearth(s, b, c2, yl, true);
        }

        // the lookout at the top of the tower
        let mut eight = round.to_vec();
        eight.extend([[k + r, 2.0 * k], [2.0 * k, k + r]]);
        let plate = plinth + h0 + h1;
        let t = self.storey(plate, h2, vec![eight.clone()]);
        let lookout = self.room(t, K::Office, 0.0, 0.0, 1.0, 1.0);
        self.shape(t, lookout, eight.clone());
        self.walls(t);
        for out in fronts {
            self.pane(t, lookout, out, LAMP);
        }
        for (s, id) in [(g, library), (u, sewing), (t, lookout)] {
            if let Some(room) = self.b.storeys[s].rooms.iter_mut().find(|q| q.id == id) {
                room.finishes.floor = FloorFinish::Oak;
            }
        }
        for st in &mut self.b.storeys {
            for room in st.rooms.iter_mut().filter(|q| q.kind == K::Bedroom) {
                room.finishes.floor = FloorFinish::Oak;
            }
        }

        self.old_colors();
        let (hip, gable) = (RoofShape::Hip, RoofShape::Gable);
        self.pitched(rect(0.0, 0.0, w, d), plate, 0.98, hip, 0.40);
        self.pitched(rect(xb, -wing, w, yl), plate, 0.98, gable, 0.40);
        self.pitched(
            rect(w - 4.6, yb - 1.9, w, yb + 1.9),
            plate,
            0.98,
            gable,
            0.40,
        );
        self.pitched(eight, plate + h2, 1.95, hip, 0.26);
        let mut low = vec![[w - 0.4, yb - 1.45]];
        low.extend(bay);
        low.push([w - 0.4, yb + 1.45]);
        self.pitched(low, plinth + h0, 0.62, hip, 0.26);
        // the porch follows the tower at one distance
        let bend = k - (wing + k) * (std::f64::consts::SQRT_2 - 1.0);
        let veranda = vec![
            [bend, -wing],
            [xb, -wing],
            [xb, y1 + 0.35],
            [-wing, y1 + 0.35],
            [-wing, bend],
        ];
        self.pitched(veranda, plinth + 2.92, 0.30, hip, 0.38);
    }

    /// Shop with a set-back door between show windows, a long stair beside it from the street to
    /// the flat, stock room behind; upstairs parlor to the street, kitchen and bedroom to the yard.
    fn shop(&mut self, brief: &HouseBrief) {
        use OpeningStyle::{ExteriorDoor, InteriorDoor, ShopWindow};
        use RoomKind as K;
        const SHOW: [f64; 2] = [0.56, 2.86];
        const TALL: Size = [1.02, 0.66, 2.05];
        const REAR: Size = [0.90, 0.80, 1.75];
        let w = brief.width.clamp(6.9, 9.2);
        let d = brief.depth.clamp(14.2, 18.5);
        let plinth = 0.17;
        // no two owners built to the same height
        let (h0, h1) = (4.32, 3.42 + 0.14 * (self.seed % 4) as f64);
        let xs = 1.38;
        let (y1, y2) = (8.30, d - 3.70);
        // the set-back door between splayed windows
        let mid = (xs + w) / 2.0;
        let (mouth, door, deep) = (((w - xs) * 0.20).clamp(1.05, 1.35), 0.62, 1.20);
        let recess = [
            [mid - mouth, 0.0],
            [mid - door, deep],
            [mid + door, deep],
            [mid + mouth, 0.0],
        ];
        let notched = |x0: f64, y: f64| {
            let mut v = vec![[x0, 0.0]];
            v.extend(recess);
            v.extend([[w, 0.0], [w, y], [x0, y]]);
            v
        };

        let g = self.storey(plinth, h0, vec![notched(0.0, d)]);
        let entry = self.room(g, K::Hall, 0.0, 0.0, xs, y1);
        let sales = self.room(g, K::SalesFloor, xs, 0.0, w, y2);
        self.shape(g, sales, notched(xs, y2));
        let wash = self.room(g, K::Bathroom, 0.0, y1, xs, y2);
        let stock = self.room(g, K::Storage, 0.0, y2, w, d);
        // twenty-four risers from the street door up along the party wall
        let (rise, run, foot, wide) = (h0 / 24.0, 0.26, 1.35, 1.06);
        let x = 0.122 + wide / 2.0;
        let head = foot + 23.0 * run;
        self.b.storeys[g].stairs.push(Stair {
            id: Id::of(&[self.seed, 0x57a1]),
            width: wide,
            flights: vec![vec![[x, foot], [x, head]]],
            rise,
            run,
            hole: rect(
                x - wide / 2.0,
                foot + 5.0 * run,
                x + wide / 2.0 + 0.01,
                head,
            ),
        });
        self.walls(g);
        self.outside(g, entry, FRONT, ExteriorDoor, 0.72, [0.92, 0.0, 2.40]);
        for (a, z) in [(xs, mid - mouth), (mid + mouth, w)] {
            let size = [z - a - 0.36, SHOW[0], SHOW[1]];
            self.outside(g, sales, FRONT, ShopWindow, (a + z) / 2.0, size);
        }
        let mut doored = false;
        for i in 0..self.b.storeys[g].walls.len() {
            let wall = &self.b.storeys[g].walls[i];
            if wall.sides != [sales, Id::NONE] {
                continue;
            }
            let (l, slant) = (
                wall.length(),
                (wall.a[0] - wall.b[0]) * (wall.a[1] - wall.b[1]),
            );
            if slant.abs() > 1e-6 {
                let size = [l - 0.36, SHOW[0], SHOW[1]];
                self.opening(g, i, ShopWindow, l / 2.0, size, Id::NONE);
            } else if (wall.a[1] - deep).abs() < 1e-6 && (wall.b[1] - deep).abs() < 1e-6 {
                self.opening(g, i, ExteriorDoor, l / 2.0, [0.98, 0.0, 2.45], sales);
                doored = true;
            }
        }
        debug_assert!(doored, "the shop has a door");
        self.window(g, stock, BACK, w * 0.30, SMALL);
        self.outside(g, stock, BACK, ExteriorDoor, w * 0.70, [0.98, 0.0, 2.20]);
        self.door(g, sales, stock, InteriorDoor, 0.86, w - 1.1);
        self.door(g, sales, wash, InteriorDoor, 0.71, y1 + 0.75);

        let u = self.storey(plinth + h0, h1, vec![rect(0.0, 0.0, w, d)]);
        let landing = self.room(u, K::Hall, 0.0, 0.0, xs, y2);
        let living = self.room(u, K::Living, xs, 0.0, w, y1);
        let bath = self.room(u, K::Bathroom, xs, y1, xs + 2.35, y2);
        let robes = self.room(u, K::Closet, xs + 2.35, y1, w, y2);
        let side = (w * 0.50).max(3.45);
        let kitchen = self.room(u, K::Kitchen, 0.0, y2, side, d);
        let bed = self.room(u, K::Bedroom, side, y2, w, d);
        self.walls(u);
        self.window(u, landing, FRONT, 0.72, TALL);
        let n = if w > 8.2 { 3 } else { 2 };
        for k in 0..n {
            let at = xs + 0.25 + (w - xs - 0.40) * (f64::from(k) + 0.5) / f64::from(n);
            self.window(u, living, FRONT, at, TALL);
        }
        self.window(u, kitchen, BACK, side * 0.55, SINK);
        self.window(u, bed, BACK, (side + w) / 2.0, REAR);
        self.door(u, landing, living, InteriorDoor, 0.81, y1 - 0.62);
        self.door(u, landing, bath, InteriorDoor, 0.71, y1 + 0.75);
        self.door(u, landing, kitchen, InteriorDoor, 0.81, 0.72);
        self.door(u, kitchen, bed, InteriorDoor, 0.76, y2 + 0.75);
        self.door(u, robes, bed, InteriorDoor, 0.76, w - 0.75);
        self.hearth(u, living, (xs + w) / 2.0 + 0.4, y1, false);

        for st in &mut self.b.storeys {
            for wall in st.walls.iter_mut().filter(|q| q.is_exterior()) {
                let shopfront = st.elevation < 1.0 && wall.a[1].max(wall.b[1]) < deep + 0.01;
                if !shopfront {
                    wall.assembly = WallAssembly::OldBrick;
                }
            }
            for room in &mut st.rooms {
                room.finishes.floor = match room.kind {
                    K::Bathroom => FloorFinish::Tile,
                    _ => FloorFinish::Oak,
                };
            }
        }
        self.old_colors();
        for room in &mut self.b.storeys[g].rooms {
            if room.kind == K::SalesFloor {
                room.finishes.wall = [0.58, 0.55, 0.44];
            }
        }
        let shape = RoofShape::Flat { parapet: 0.62 };
        self.pitched(rect(0.0, 0.0, w, d), plinth + h0 + h1, 0.0, shape, 0.0);
    }

    /// Deep wall colours downstairs and softer ones above, as houses wore them around 1890.
    fn old_colors(&mut self) {
        use RoomKind as K;
        const DEEP: [[f32; 3]; 5] = [
            [0.105, 0.185, 0.130],
            [0.300, 0.075, 0.060],
            [0.460, 0.285, 0.095],
            [0.110, 0.190, 0.225],
            [0.330, 0.190, 0.120],
        ];
        const SOFT: [[f32; 3]; 5] = [
            [0.480, 0.545, 0.440],
            [0.560, 0.385, 0.330],
            [0.640, 0.545, 0.330],
            [0.400, 0.480, 0.520],
            [0.500, 0.420, 0.500],
        ];
        let mut k = self.seed as usize;
        for (s, st) in self.b.storeys.iter_mut().enumerate() {
            for room in &mut st.rooms {
                let f = &mut room.finishes;
                f.ceiling = [0.80, 0.76, 0.66];
                match room.kind {
                    K::Hall => f.wall = [0.520, 0.390, 0.215],
                    K::Living | K::Dining | K::Office if s == 0 => {
                        f.wall = DEEP[k % 5];
                        k += 1;
                    }
                    K::Bedroom | K::Office => {
                        f.wall = SOFT[k % 5];
                        k += 1;
                    }
                    K::Kitchen | K::Laundry => f.wall = [0.590, 0.580, 0.440],
                    _ => {}
                }
            }
        }
    }

    /// Gives a room an outline that is not a rectangle.
    fn shape(&mut self, s: usize, room: Id, outline: Vec<P2>) {
        if let Some(r) = self.b.storeys[s].rooms.iter_mut().find(|r| r.id == room) {
            r.outline = outline;
        }
    }

    fn pitched(&mut self, outline: Vec<P2>, base: f64, pitch: f64, shape: RoofShape, eaves: f64) {
        self.roof(outline, base, pitch);
        if let Some(r) = self.b.roofs.last_mut() {
            (r.shape, r.eaves) = (shape, eaves);
        }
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
            for i in room.items.iter().filter(|i| i.kind == I::Fireplace) {
                if (i.position[k] - at).abs() < 0.6 {
                    let half = i.size[0] / 2.0 + 0.1;
                    cuts.push((i.position[along] - half, i.position[along] + half));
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
            if i.kind == I::Fireplace {
                keep.push(*i);
                continue;
            }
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

/// A Victorian front parlor: seats around the fire, a round table with a plant in the tower.
fn fit_parlor(b: &mut Building, s: usize) {
    use ItemKind as I;
    use std::f64::consts::PI;
    if b.era != Era::Victorian || s != 0 {
        return;
    }
    let ceiling = ceiling(b, s);
    let Some(room) = b.storeys[s]
        .rooms
        .iter_mut()
        .find(|r| r.kind == RoomKind::Living && r.outline.len() > 4 && !r.locked)
    else {
        return;
    };
    let Some(fire) = room.items.iter().find(|i| i.kind == I::Fireplace).copied() else {
        return;
    };
    let (lo, hi) = room.bounds();
    let id = room.id;
    let mut new = vec![fire];
    let mut put = |kind: I, p: [f64; 3], yaw: f64, size: [f64; 3], parent: Id| {
        let n = Id::of(&[id.0, new.len() as u64, kind as u64, 0x9a71]);
        new.push(Item {
            id: n,
            kind,
            position: p,
            yaw,
            size,
            parent,
            variant: n.0,
        });
        n
    };
    let (fx, fy) = (fire.position[0], fire.position[1] - 0.21);
    let none = Id::NONE;
    put(
        I::Rug,
        [fx - 0.35, fy - 1.55, 0.0],
        0.0,
        [2.7, 2.0, 0.012],
        none,
    );
    // the settee keeps its back to the front window
    put(
        I::Sofa,
        [fx - 0.30, fy - 2.70, 0.0],
        PI,
        [1.75, 0.82, 0.98],
        none,
    );
    let low = put(
        I::CoffeeTable,
        [fx - 0.30, fy - 1.72, 0.012],
        0.0,
        [0.95, 0.55, 0.46],
        none,
    );
    put(
        I::Books,
        [fx - 0.52, fy - 1.70, 0.472],
        0.4,
        [0.24, 0.18, 0.07],
        low,
    );
    put(
        I::Mug,
        [fx - 0.05, fy - 1.78, 0.472],
        1.0,
        [0.08, 0.08, 0.08],
        low,
    );
    put(
        I::Armchair,
        [fx - 1.55, fy - 1.25, 0.0],
        PI * 0.62,
        [0.76, 0.80, 1.00],
        none,
    );
    let end = put(
        I::Nightstand,
        [fx - 1.62, fy - 0.42, 0.0],
        0.0,
        [0.42, 0.40, 0.66],
        none,
    );
    put(
        I::Lamp,
        [fx - 1.62, fy - 0.42, 0.66],
        0.0,
        [0.36, 0.36, 0.58],
        end,
    );
    // in the tower
    let c = [lo[0] + 1.70, lo[1] + 1.70];
    let t = put(
        I::DiningTable,
        [c[0] - 0.25, c[1] - 0.25, 0.0],
        0.0,
        [0.86, 0.86, 0.74],
        none,
    );
    put(
        I::Plant,
        [c[0] - 0.25, c[1] - 0.25, 0.74],
        0.0,
        [0.55, 0.55, 0.80],
        t,
    );
    for a in [PI * 0.25, -PI * 0.75] {
        let p = [
            c[0] - 0.25 + a.sin() * 0.72,
            c[1] - 0.25 - a.cos() * 0.72,
            0.0,
        ];
        put(I::Chair, p, a + PI, [0.46, 0.50, 0.96], none);
    }
    put(
        I::CeilingLight,
        [(c[0] + hi[0]) / 2.0, fy - 1.7, ceiling - 0.9],
        0.0,
        [0.62, 0.62, 0.9],
        none,
    );
    room.items = new;
}

/// Fits out a shop: cases full of goods up both walls, a counter with its till in front of one,
/// show cases before the other, a table of things on offer in the middle.
fn fit_shop(b: &mut Building, s: usize) {
    use ItemKind as I;
    use std::f64::consts::FRAC_PI_2;
    if b.era != Era::Victorian {
        return;
    }
    let ceiling = ceiling(b, s);
    let holes: Vec<(P2, f64)> = b.storeys[s]
        .walls
        .iter()
        .flat_map(|w| {
            w.openings
                .iter()
                .filter(|o| !o.style.is_window())
                .map(|o| (w.at(o.along, 0.0), o.width))
        })
        .collect();
    for room in b.storeys[s]
        .rooms
        .iter_mut()
        .filter(|r| r.kind == RoomKind::SalesFloor && !r.locked)
    {
        let (lo, hi) = room.bounds();
        let id = room.id;
        let mut items: Vec<Item> = Vec::new();
        let mut put = |kind: I, p: [f64; 3], yaw: f64, size: [f64; 3], parent: Id| {
            let n = Id::of(&[id.0, items.len() as u64, kind as u64, 0x5409]);
            items.push(Item {
                id: n,
                kind,
                position: p,
                yaw,
                size,
                parent,
                variant: n.0,
            });
            n
        };
        let none = Id::NONE;
        // wall cases, 1.5 m each, not in front of a door
        let (from, to) = (lo[1] + 1.75, hi[1] - 0.16);
        let n = ((to - from) / 1.5).floor().max(1.0);
        let l = (to - from) / n;
        for (x, face, yaw) in [
            (lo[0] + 0.075, 1.0, FRAC_PI_2),
            (hi[0] - 0.125, -1.0, -FRAC_PI_2),
        ] {
            for k in 0..n as usize {
                let (a, z) = (from + l * k as f64, from + l * (k + 1) as f64);
                // what a door leaves free
                let mut spans = vec![(a, z)];
                for (p, width) in &holes {
                    if (p[0] - x).abs() < 0.3 {
                        let (c, e) = (p[1] - width / 2.0 - 0.10, p[1] + width / 2.0 + 0.10);
                        spans = spans
                            .into_iter()
                            .flat_map(|(a, z)| [(a, z.min(c)), (a.max(e), z)])
                            .collect();
                    }
                }
                for (a, z) in spans.into_iter().filter(|q| q.1 - q.0 > 0.45) {
                    let c = [x + face * 0.20, (a + z) / 2.0, 0.0];
                    put(I::Shelving, c, yaw, [z - a, 0.40, 2.75], none);
                }
            }
        }
        // the long counter stands clear of the left cases, its back to them
        let long = (to - from - 2.6).clamp(2.0, 5.2);
        let (cx, cy) = (lo[0] + 0.075 + 0.40 + 0.82 + 0.33, from + 0.35 + long / 2.0);
        let counter = put(
            I::CashDesk,
            [cx, cy, 0.0],
            FRAC_PI_2,
            [long, 0.66, 0.92],
            none,
        );
        put(
            I::Monitor,
            [cx - 0.04, cy + long * 0.28, 0.92],
            -FRAC_PI_2,
            [0.46, 0.42, 0.52],
            counter,
        );
        put(
            I::Box,
            [cx + 0.02, cy - long * 0.30, 0.92],
            0.3,
            [0.22, 0.22, 0.34],
            counter,
        );
        put(
            I::Papers,
            [cx + 0.05, cy + long * 0.04, 0.92],
            1.3,
            [0.24, 0.32, 0.01],
            counter,
        );
        // table in the middle of what is left
        let (a, z) = (cx + 0.33, hi[0] - 0.125 - 0.40);
        let free = z - a;
        if free > 2.35 {
            for (k, y) in [cy - 1.25, cy + 1.05].into_iter().enumerate() {
                let c = [(a + z) / 2.0, y, 0.0];
                let t = put(I::MeetingTable, c, FRAC_PI_2, [1.55, 0.72, 0.78], none);
                for (j, v) in [-0.48, 0.0, 0.48].into_iter().enumerate() {
                    put(
                        I::Box,
                        [c[0] + 0.05 * (j as f64 - 1.0), y + v, 0.78],
                        0.2 * (k + j) as f64,
                        [0.36, 0.34, 0.30],
                        t,
                    );
                }
            }
        } else if free > 1.75 {
            put(I::Stool, [a + 0.45, cy, 0.0], 0.0, [0.38, 0.38, 0.66], none);
        }
        // barrels by the door
        for (k, x) in [hi[0] - 0.55, hi[0] - 1.18].into_iter().enumerate() {
            let y = lo[1] + 1.38 - 0.16 * k as f64;
            put(I::Box, [x, y, 0.0], 0.5, [0.54, 0.54, 0.74], none);
        }
        let rows = ((hi[1] - lo[1] - 2.0) / 2.5).round().max(2.0) as usize;
        for k in 0..rows {
            let y = lo[1] + 1.9 + (hi[1] - lo[1] - 2.0) * (k as f64 + 0.35) / rows as f64;
            let x = (lo[0] + hi[0]) / 2.0;
            put(
                I::CeilingLight,
                [x, y, 2.95],
                0.0,
                [0.40, 0.40, ceiling - 2.95],
                none,
            );
        }
        room.items = items;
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
