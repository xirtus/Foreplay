// SPDX-License-Identifier: MPL-2.0
//! The whole place to ride through: two neighbourhoods at dusk, a station under each, and the
//! line between them. Says what stands where, and which part of the baked light belongs to it.

use crate::building::{BuildingSpec, far_building};
use crate::car::{CarSpec, parts};
use crate::line::{Line, LineSpec, ours};
use crate::parked::car_at_kerb;
use crate::rails::{TRUCK_CENTRES, both_tracks, third_rail_unit, track_along, truck_parts};
use crate::station::{COVER, INVERT, StationSpec, TUNNEL_WALL, station};
use crate::street::{CitySpec, Grade, House, Town, beyond, town};
use crate::tunnel::{UNIT, UNITS, unit};
use crate::works::{Finish, Works, coat};
use bevy_math::{DMat3, DVec3, Vec2};
use foreplay_terrain::landform::{MapConfig, MapPlace};
use rayon::prelude::*;
use std::f64::consts::FRAC_PI_2;

fn v(x: f64, y: f64, z: f64) -> DVec3 {
    DVec3::new(x, y, z)
}

/// The street's rise and fall, taken from land grown by TerrainForge.
#[must_use]
pub fn land(s: &StationSpec, half: f64, seed: u32) -> Grade {
    let size = half as f32 * 2.0 + 60.0;
    let map = MapConfig { seed: seed.into(), size_m: size, cells: 512, origin: Vec2::splat(-size * 0.5), roads: 0, plants: 0.0, ..MapConfig::new(MapPlace::Highland) }.grow();
    match map {
        Ok(m) => Grade::over(s, half, 0.04, |x| f64::from(m.height(x as f32, 0.0))),
        Err(e) => {
            println!("no land ({e}); using plain swells");
            Grade::rolling(s, half)
        }
    }
}

/// Where a thing stands: a point and a turn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Place {
    pub at: DVec3,
    pub turn: DMat3,
}

impl Place {
    pub const HOME: Self = Self { at: DVec3::ZERO, turn: DMat3::IDENTITY };
    #[must_use]
    pub fn new(at: DVec3, yaw: f64) -> Self {
        Self { at, turn: DMat3::from_rotation_y(yaw) }
    }
    /// Something placed at `o` within something placed here.
    #[must_use]
    pub fn of(&self, o: Self) -> Self {
        Self { at: self.at + self.turn * o.at, turn: self.turn * o.turn }
    }
    #[must_use]
    pub fn out(&self, p: DVec3) -> DVec3 {
        self.at + self.turn * p
    }
    #[must_use]
    pub fn inside(&self, p: DVec3) -> DVec3 {
        self.turn.transpose() * (p - self.at)
    }
}

/// A box filled with measured light: `size` from `corner` along the axes of `at`, within a scene.
#[derive(Clone, Copy, Debug)]
pub struct Gauge {
    pub scene: usize,
    pub at: Place,
    pub size: DVec3,
    pub step: DVec3,
}

impl Gauge {
    fn between(scene: usize, at: Place, lo: DVec3, hi: DVec3, step: DVec3) -> Self {
        Self { scene, at: at.of(Place { at: lo, turn: DMat3::IDENTITY }), size: hi - lo, step }
    }
    /// Points along each side.
    #[must_use]
    pub fn count(&self) -> [u32; 3] {
        ((self.size / self.step).ceil().max(DVec3::ONE) + 1.0).as_uvec3().to_array()
    }
    #[must_use]
    pub fn holds(&self, p: DVec3) -> bool {
        let q = self.at.inside(p);
        q.cmpge(DVec3::ZERO).all() && q.cmple(self.size).all()
    }
}

/// Measured light at work somewhere in the world.
#[derive(Clone, Copy, Debug)]
pub struct Volume {
    pub gauge: usize,
    /// Corner of the box in the world, or in the car for a car's own.
    pub at: Place,
    pub in_car: bool,
}

/// Where a mirror picture is taken, and the walls it is thrown back on.
#[derive(Clone, Copy, Debug)]
pub struct Mirror {
    pub scene: usize,
    /// Axes of what follows, within the scene.
    pub axes: Place,
    pub at: DVec3,
    pub lo: DVec3,
    pub hi: DVec3,
}

/// What a piece needs to know besides its shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Tag {
    /// Light volumes for the outside and the inside of what it belongs to; 0 is the open sky.
    pub outer: u16,
    pub inner: u16,
    /// Mirror picture.
    pub mirror: u16,
    /// Part of house number so and so; its far stand-in takes over when that is far away.
    pub house: u16,
    pub far: bool,
    /// Which places it can be seen from.
    pub zone: Zone,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Zone {
    /// Over ground.
    Street,
    /// Station or tunnel.
    Under,
}

/// Pieces that stand together, each with its tag.
#[derive(Clone, Debug)]
pub struct Block {
    pub works: Works,
    pub at: Place,
    pub tags: Vec<Tag>,
}

/// A place whose light is worked out in one go, in its own axes.
#[derive(Debug)]
pub struct Scene {
    pub works: Works,
    pub night: bool,
}

#[derive(Debug)]
pub struct Hood {
    pub station: StationSpec,
    pub city: CitySpec,
    pub grade: Grade,
    pub at: Place,
    pub houses: Vec<House>,
}

/// Parts of a car, drawn once for every car of every train.
#[derive(Debug)]
pub struct CarModel {
    pub stock: Stock,
    pub body: Works,
    pub leaves: [Works; 2],
    pub slide: f64,
    pub truck: Works,
    pub axle: Works,
}

/// The places there are to ride through.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Which {
    /// Two neighbourhoods and the line between them.
    #[default]
    City,
    /// The grand station of about 1904 on its loop, with a train of old wooden cars.
    Loop,
}

/// What must be known of the cars of a train besides how they look.
#[derive(Clone, Debug, PartialEq)]
pub struct Stock {
    /// Cars in a train.
    pub cars: usize,
    pub length: f64,
    pub width: f64,
    pub floor: f64,
    /// Clear height over the floor.
    pub high: f64,
    /// Between coupled cars.
    pub gap: f64,
    /// Between the middles of the trucks.
    pub trucks: f64,
    /// Middles of the doorways of a side, and how wide they are.
    pub doors: Vec<f64>,
    pub door_width: f64,
    /// How far the leaves slide apart.
    pub slide: f64,
    /// Metres a second at most.
    pub top: f64,
}

impl Stock {
    #[must_use]
    pub fn metro() -> Self {
        let s = car_model_spec();
        let pitch = (s.length - 0.36) / s.doors as f64;
        Self { cars: 3, length: s.length, width: s.width, floor: s.floor, high: 2.13, gap: 0.30, trucks: TRUCK_CENTRES, doors: (0..s.doors).map(|i| (i as f64 - (s.doors as f64 - 1.0) * 0.5) * pitch).collect(), door_width: s.door_width, slide: s.door_width * 0.5 - 0.035, top: 15.5 }
    }
    #[must_use]
    pub fn coach() -> Self {
        use crate::coach::{DOOR, DOOR_WIDE, FLOOR, LENGTH, TRUCKS, WIDTH};
        Self { cars: 3, length: LENGTH, width: WIDTH, floor: FLOOR, high: 2.36, gap: 0.42, trucks: TRUCKS, doors: vec![-DOOR, DOOR], door_width: DOOR_WIDE, slide: -(DOOR_WIDE - 0.05), top: 8.6 }
    }
    /// From car to car.
    #[must_use]
    pub fn pitch(&self) -> f64 {
        self.length + self.gap
    }
}

impl Which {
    #[must_use]
    pub fn stock(self) -> Stock {
        match self { Self::City => Stock::metro(), Self::Loop => Stock::coach() }
    }
    #[must_use]
    pub fn line(self) -> Line {
        match self { Self::City => Line::new(&LineSpec::default()), Self::Loop => Line::ring(crate::grand::BEND, crate::grand::half_length()) }
    }
    /// Trains at work, each on its own track.
    #[must_use]
    pub fn trains(self) -> usize {
        match self { Self::City => 2, Self::Loop => 1 }
    }
}

#[derive(Debug)]
pub struct Level {
    pub which: Which,
    pub line: Line,
    pub hoods: Vec<Hood>,
    pub blocks: Vec<Block>,
    pub scenes: Vec<Scene>,
    pub gauges: Vec<Gauge>,
    pub volumes: Vec<Volume>,
    pub mirrors: Vec<Mirror>,
    pub car: CarModel,
    /// Volume and mirror inside a car.
    pub car_light: (u16, u16),
    /// Volumes of the tunnel by distance along the line: where each begins, and which.
    pub bore: Vec<(f64, u16)>,
    pub middles: Vec<DVec3>,
}

/// Which neighbourhood is which.
fn cities() -> [CitySpec; 2] {
    [
        CitySpec::default(),
        CitySpec { name: "LANTERN ST".into(), cross_names: vec!["BROOK ST".into(), "ORCHARD ST".into()], seed: 23, ..CitySpec::default() },
    ]
}

/// Tunnel outside a station's ends that lends it light: units on each side.
const NEAR: usize = 8;

/// Kinds of car along the kerbs.
const KINDS: usize = 14;

impl Level {
    fn empty(which: Which, line: Line) -> Self {
        Self {
            which,
            line,
            hoods: Vec::new(),
            blocks: Vec::new(),
            scenes: Vec::new(),
            gauges: Vec::new(),
            volumes: vec![Volume { gauge: usize::MAX, at: Place::HOME, in_car: false }],
            mirrors: Vec::new(),
            car: car_model(which),
            car_light: (0, 0),
            bore: Vec::new(),
            middles: vec![DVec3::ZERO],
        }
    }

    /// Any of the places.
    #[must_use]
    pub fn of(which: Which) -> Self {
        match which { Which::City => Self::new(&LineSpec::default()), Which::Loop => Self::ring() }
    }

    /// The grand station and its ring of tunnel.
    #[must_use]
    pub fn ring() -> Self {
        use crate::grand::{ACROSS, BAY, BAYS, BEND, NAME, PLATFORM, WALL, bent, grand, half_length};
        use crate::mezzanine::{HALL, MIDDLE, SIDE};
        let line = Which::Loop.line();
        let mut l = Self::empty(Which::Loop, line);
        let mut works = grand(NAME);
        works.tidy();
        let half = half_length();
        // light: one box over the bend, one each for the stairs and the hall
        let step = DVec3::splat(0.38);
        let end = bent(half + 0.5, 0.0, ACROSS - 0.4);
        let boxes = [
            (v(-1.80, PLATFORM - 0.1, WALL + 0.35), v(1.80, HALL + 3.2, MIDDLE - SIDE - 0.30)),
            (v(-SIDE - 0.3, HALL - 0.1, MIDDLE - SIDE - 0.32), v(SIDE + 0.3, HALL + 6.2, MIDDLE + SIDE + 0.32)),
            (v(-1.80, HALL - 0.1, MIDDLE + SIDE + 0.30), v(1.80, HALL + 4.6, MIDDLE + SIDE + 4.3)),
            (v(-end.x - 1.4, INVERT - 0.1, end.z), v(end.x + 1.4, 6.6, WALL + 0.36)),
        ];
        let own: Vec<(u16, Gauge)> = boxes.iter().map(|(lo, hi)| {
            let g = Gauge::between(0, Place::HOME, *lo, *hi, step);
            (l.volume(g, Place::HOME, false), g)
        }).collect();
        for i in (0..BAYS).step_by(2) {
            let s = (i as f64 - (BAYS as f64 - 1.0) * 0.5) * BAY;
            let axes = Place::new(bent(s, 0.0, 0.0), s / BEND);
            l.mirrors.push(Mirror { scene: 0, axes, at: v(0.0, PLATFORM + 1.55, 4.2), lo: v(-14.0, PLATFORM, ACROSS), hi: v(14.0, 6.0, WALL) });
        }
        let halls = l.mirrors.len();
        l.mirrors.push(Mirror { scene: 0, axes: Place::HOME, at: v(0.7, HALL + 1.65, MIDDLE), lo: v(-SIDE, HALL, MIDDLE - SIDE), hi: v(SIDE, HALL + 5.0, MIDDLE + SIDE) });
        l.mirrors.push(Mirror { scene: 0, axes: Place::HOME, at: v(0.0, (PLATFORM + HALL) * 0.5 + 1.6, (WALL + MIDDLE - SIDE) * 0.5), lo: v(-1.45, PLATFORM, WALL), hi: v(1.45, HALL + 2.8, MIDDLE - SIDE) });
        let tags = works.model.pieces.par_iter().map(|p| {
            let s = &works.model.shapes[p.shape as usize];
            let m = (s.lo + s.hi) * 0.5;
            let row = |r: usize| f64::from(p.m[r][0]) * m.x + f64::from(p.m[r][1]) * m.y + f64::from(p.m[r][2]) * m.z + f64::from(p.m[r][3]);
            let c = v(row(0), row(1), row(2));
            let outer = own.iter().find(|o| o.1.holds(c)).map_or(own[3].0, |o| o.0);
            let mirror = if c.z > MIDDLE - SIDE - 0.35 && c.y > HALL - 0.4 { halls } else if c.z > WALL + 0.35 && c.x.abs() < 2.0 { halls + 1 } else {
                (0..halls).min_by(|a, b| l.mirrors[*a].axes.at.distance_squared(c).total_cmp(&l.mirrors[*b].axes.at.distance_squared(c))).unwrap_or(0)
            };
            Tag { outer, inner: 0, mirror: mirror as u16, house: 0, far: false, zone: Zone::Under }
        }).collect();
        // measured with its tracks and a little of the tunnel
        let mut scene = works.clone();
        let mid = l.line.stops[0];
        for (i, t) in l.line.tracks.iter().enumerate() {
            let k = f64::from(t.len()) / l.line.len();
            let (a, b) = ((mid - half - 25.0) * k, (mid + half + 25.0) * k);
            scene.append(&track_along(t, a as f32, b as f32), DVec3::ZERO, 0.0);
            let n = ((b - a) / UNIT) as usize;
            scene.set(&third_rail_unit(UNIT, if i == 0 { -1.0 } else { 1.0 }), (0..n).map(|k| ours(t.chord((a + (k as f64 + 0.5) * UNIT) as f32, (UNIT * 0.5) as f32))));
        }
        let close = half + 25.0;
        let units = l.line.units();
        for q in 0..UNITS {
            scene.set(&unit(q), units.iter().filter(|u| u.0 == q && u.1.z > -45.0 && u.1.length() < close).map(|u| (u.1, u.2)));
        }
        scene.tidy();
        l.scenes.push(Scene { works: scene, night: false });
        l.blocks.push(Block { works, at: Place::HOME, tags });
        l.tunnels(&[(mid - half, own[3].0)]);
        l.carriage();
        l
    }

    /// Builds everything. Takes some seconds; the light is measured elsewhere.
    #[must_use]
    pub fn new(spec: &LineSpec) -> Self {
        let line = Line::new(spec);
        let mut l = Self::empty(Which::City, line);
        let trees = crate::trees::street_trees();
        // the heaviest work of all, so not the whole garage: as many kinds as two streets show, spread over it
        let all = foreplay_crumple::CARS.len();
        let kinds = all.min(KINDS);
        let cars: Vec<Works> = (0..kinds).into_par_iter().with_max_len(1).map(|n| car_at_kerb(n * all / kinds, None)).collect();
        let second = Place { at: l.line.second.0, turn: l.line.second.1 };
        let [a, b] = cities();
        for (k, (city, stop, at)) in [(a, &spec.first, Place::HOME), (b, &spec.second, second)].into_iter().enumerate() {
            l.hood(k, city, stop, at, &trees, &cars);
        }
        l.far_city();
        let stations: Vec<(f64, u16)> = l.hoods.iter().enumerate().map(|(k, h)| (l.line.stops[k] - h.station.half_length(), l.outer_of(k))).collect();
        l.tunnels(&stations);
        l.carriage();
        l
    }

    fn volume(&mut self, g: Gauge, world: Place, in_car: bool) -> u16 {
        self.gauges.push(g);
        self.volumes.push(Volume { gauge: self.gauges.len() - 1, at: world.of(g.at), in_car });
        self.volumes.len() as u16 - 1
    }

    fn hood(&mut self, k: usize, city: CitySpec, stop: &StationSpec, at: Place, trees: &[Works], cars: &[Works]) {
        let grade = land(stop, city.half + 40.0, 11 + k as u32 * 6);
        let t = town(&city, stop, &grade);
        let mut works = t.works;
        let street = works.model.pieces.len();
        for (n, tree) in trees.iter().enumerate() {
            works.many(tree, t.trees.iter().skip(n).step_by(trees.len()).map(|p| (p.at, p.yaw)));
        }
        let first = k * 9;
        let n = cars.len();
        for q in 0..t.parking.len().min(n) {
            works.many(&cars[(first + q) % n], t.parking.iter().skip(q).step_by(n).map(|p| (p.at, p.yaw)));
        }
        let above = works.model.pieces.len();
        works.append(&station(stop), DVec3::ZERO, 0.0);
        let below = works.model.pieces.len();

        // boxes of light
        let (h, wall) = (stop.half_length(), stop.wall());
        let base = |x: f64| grade.at(x);
        let low = (-20..=20).map(|i| base(f64::from(i) * city.half / 20.0)).fold(f64::MAX, f64::min) - 0.9;
        let high = (-20..=20).map(|i| base(f64::from(i) * city.half / 20.0)).fold(f64::MIN, f64::max);
        let id = self.scenes.len();
        let st = stop.stairs();
        let mut own: Vec<(u16, Gauge)> = Vec::new();
        let mut add = |l: &mut Self, lo: DVec3, hi: DVec3, step: DVec3| {
            let g = Gauge::between(id, Place::HOME, lo, hi, step);
            own.push((l.volume(g, at, false), g));
        };
        let fine = DVec3::splat(0.36);
        for turn in [1.0, -1.0] {
            let (a, b) = (v(turn * (st.foot + 0.6), stop.platform + 0.4, turn * (st.near - 0.35)), v(turn * (st.top() + 0.5), stop.street + 0.6, turn * (st.far + 0.3)));
            add(self, a.min(b), a.max(b), fine);
        }
        add(self, v(-h - 0.4, INVERT - 0.1, -wall - 0.3), v(h + 0.4, COVER - 0.1, wall + 0.3), fine);
        let near = v(1.0, 0.8, 0.9);
        add(self, v(-city.half - 0.6, low, -city.line - 0.8), v(city.half + 0.6, high + 7.0, city.line + 0.8), near);
        for m in &city.crosses {
            for s in [-1.0, 1.0] {
                let (a, b) = (v(m - city.cross_line - 0.8, low - 1.5, s * city.line), v(m + city.cross_line + 0.8, high + 7.0, s * (city.cross_half + 0.8)));
                add(self, a.min(b), a.max(b), near);
            }
        }
        // over the lamps the light changes slowly
        add(self, v(-city.half - 0.6, high + 5.0, -city.line - 0.8), v(city.half + 0.6, high + 24.0, city.line + 0.8), v(3.0, 3.0, 2.0));
        let first_mirror = self.mirrors.len();
        for x in [-24.0, -8.0, 8.0, 24.0] {
            for s in [-1.0, 1.0] {
                self.mirrors.push(Mirror { scene: id, axes: Place::HOME, at: v(x, stop.platform + 1.55, s * (stop.edge() + 2.3)), lo: v(-h, stop.platform, if s > 0.0 { -1.9 } else { -wall }), hi: v(h, COVER - 0.9, if s > 0.0 { wall } else { 1.9 }) });
            }
        }
        let under = self.mirrors.len();
        for i in 0..9 {
            let x = -84.0 + 21.0 * f64::from(i);
            self.mirrors.push(Mirror { scene: id, axes: Place::HOME, at: v(x, base(x) + 1.7, 0.0), lo: v(-city.half, base(x) - 0.1, -city.line), hi: v(city.half, base(x) + 22.0, city.line) });
        }
        for m in &city.crosses {
            for s in [-1.0, 1.0] {
                self.mirrors.push(Mirror { scene: id, axes: Place::HOME, at: v(*m, base(*m) + 1.7, s * 34.0), lo: v(m - city.cross_line, base(*m) - 0.1, (s * city.line).min(s * city.cross_half)), hi: v(m + city.cross_line, base(*m) + 20.0, (s * city.line).max(s * city.cross_half)) });
            }
        }
        let last = self.mirrors.len();
        let mirror_at = |l: &Self, p: DVec3, r: std::ops::Range<usize>| r.min_by(|a, b| l.mirrors[*a].at.distance_squared(p).total_cmp(&l.mirrors[*b].at.distance_squared(p))).unwrap_or(0) as u16;

        let centre: Vec<DVec3> = works.model.pieces.iter().map(|p| {
            let s = &works.model.shapes[p.shape as usize];
            let m = (s.lo + s.hi) * 0.5;
            let row = |r: usize| f64::from(p.m[r][0]) * m.x + f64::from(p.m[r][1]) * m.y + f64::from(p.m[r][2]) * m.z + f64::from(p.m[r][3]);
            v(row(0), row(1), row(2))
        }).collect();
        let light = |p: DVec3| own.iter().find(|o| o.1.holds(p)).map_or(0, |o| o.0);
        let mut tags: Vec<Tag> = (0..works.model.pieces.len()).map(|i| {
            let zone = if i < above { Zone::Street } else { Zone::Under };
            let p = centre[i];
            Tag { outer: light(p), inner: 0, mirror: mirror_at(self, p, if i < above { under..last } else { first_mirror..under }), house: 0, far: false, zone }
        }).collect();
        debug_assert!(street <= above && above <= below);
        for house in &t.houses {
            let place = Place::new(house.at, house.yaw);
            let s = &house.spec;
            let top = s.height();
            let g = Gauge::between(id, place, v(0.32, 0.05, -(s.depth * 0.42).min(8.0) - 0.05), v(s.width - 0.32, top - 0.5, -0.24), v(0.9, 0.7, 0.8));
            let inner = self.volume(g, at, false);
            self.middles.push(at.out(place.out(v(s.width * 0.5, 0.0, -4.0))));
            let number = self.middles.len() as u16 - 1;
            // light falls on the front from the street before it
            let front = |x: f64, y: f64| light(place.out(v(x, y, 1.5)));
            for i in house.pieces.clone() {
                let q = place.inside(centre[i]);
                let out = [(q.x.clamp(0.5, s.width - 0.5), 1.2, q.y), (-1.2, q.z, q.y), (s.width + 1.2, q.z, q.y)];
                let on = if q.z > -1.0 { front(out[0].0, q.y.clamp(0.3, 60.0)) } else { light(place.out(v(out[if q.x < s.width * 0.5 { 1 } else { 2 }].0, q.y, q.z))) };
                tags[i] = Tag { outer: on, inner, house: number, ..tags[i] };
            }
        }
        // the light needs the city round it and a little of the tunnel
        let mut scene = works.clone();
        scene.append(&beyond(city.seed, &[Town { spec: &city, grade: &grade, at: DVec3::ZERO, yaw: 0.0 }]), DVec3::ZERO, 0.0);
        let long = NEAR as f64 * UNIT;
        scene.append(&both_tracks(-h - long, h + long), DVec3::ZERO, 0.0);
        for q in 0..UNITS {
            let at = (0..NEAR).filter(|i| i % UNITS == q).flat_map(|i| [v(h + i as f64 * UNIT, 0.0, 0.0), v(-h - (i + 1) as f64 * UNIT, 0.0, 0.0)]);
            scene.many(&unit(q), at.map(|p| (p, 0.0)));
        }
        scene.tidy();
        self.scenes.push(Scene { works: scene, night: true });
        self.blocks.push(Block { works, at, tags });
        self.hoods.push(Hood { station: stop.clone(), city, grade, at, houses: t.houses });
    }

    /// Light houses to the horizon, and light stand-ins for our own when they are far off.
    fn far_city(&mut self) {
        let towns: Vec<Town> = self.hoods.iter().map(|h| Town { spec: &h.city, grade: &h.grade, at: h.at.at, yaw: h.at.turn.x_axis.z.atan2(h.at.turn.x_axis.x) }).collect();
        let works = beyond(5, &towns);
        let plain = Tag { outer: 0, inner: 0, mirror: 8, house: 0, far: false, zone: Zone::Street };
        let tags = vec![plain; works.model.pieces.len()];
        self.blocks.push(Block { works, at: Place::HOME, tags });
        let mut number = 0;
        for k in 0..self.hoods.len() {
            let h = &self.hoods[k];
            let fars: Vec<Works> = h.houses.par_iter().map(|q| far_building(&q.spec as &BuildingSpec)).collect();
            let mut works = Works::default();
            let mut tags = Vec::new();
            for (f, q) in fars.iter().zip(&h.houses) {
                number += 1;
                works.append(f, q.at, q.yaw);
                let near = &self.blocks[k].tags[q.pieces.start];
                tags.resize(works.model.pieces.len(), Tag { outer: near.outer, inner: 0, house: number, far: true, ..*near });
            }
            works.tidy();
            self.blocks.push(Block { works, at: h.at, tags });
        }
    }

    /// Tunnels and tracks; `stations` says where along the line each begins, and its light.
    fn tunnels(&mut self, stations: &[(f64, u16)]) {
        // measured once, in a straight tunnel
        let id = self.scenes.len();
        let (around, long) = (5 * UNITS, UNIT * UNITS as f64);
        let mut w = crate::tunnel::tunnel(around * 2);
        w.append(&both_tracks(0.0, around as f64 * UNIT), DVec3::ZERO, 0.0);
        w.tidy();
        self.scenes.push(Scene { works: w, night: false });
        let from = 2.0 * long;
        let g = Gauge::between(id, Place::HOME, v(from - 0.4, INVERT - 0.1, -TUNNEL_WALL - 0.3), v(from + long + 0.4, COVER - 0.35, TUNNEL_WALL + 0.3), DVec3::splat(0.4));
        self.gauges.push(g);
        let gauge = self.gauges.len() - 1;
        self.mirrors.push(Mirror { scene: id, axes: Place::HOME, at: v(from + long * 0.5, 2.0, 1.98), lo: v(from - 60.0, 0.0, -TUNNEL_WALL), hi: v(from + 60.0, 3.8, TUNNEL_WALL) });
        let mirror = self.mirrors.len() as u16 - 1;
        let units = self.line.units();
        let mut works = Works::default();
        let mut tags = Vec::new();
        let kinds: Vec<Works> = (0..UNITS).map(unit).collect();
        let first = self.volumes.len();
        for (k, at, turn) in &units {
            let place = Place { at: *at, turn: *turn };
            let back = Place { at: g.at.at - v(from + *k as f64 * UNIT, 0.0, 0.0), turn: DMat3::IDENTITY };
            self.volumes.push(Volume { gauge, at: place.of(back), in_car: false });
        }
        for (q, kind) in kinds.iter().enumerate() {
            works.set(kind, units.iter().filter(|u| u.0 == q).map(|u| (u.1, u.2)));
            for i in (0..units.len()).filter(|i| units[*i].0 == q) {
                tags.resize(tags.len() + kind.model.pieces.len(), Tag { outer: (first + i) as u16, inner: 0, mirror, house: 0, far: false, zone: Zone::Under });
            }
        }
        // the ends, a long way from any passenger
        let ring = self.line.over > 0.0;
        for s in if ring { vec![] } else { vec![0.0, self.line.len()] } {
            let (at, turn) = self.line.at(s);
            works.block_turned(at + v(0.0, 2.0, 0.0), v(0.3, 7.0, 10.0), 0.0, coat(Finish::Concrete, 0.01, 0.01, 0.01), turn);
        }
        let laid = works.model.pieces.len();
        for (i, t) in self.line.tracks.iter().enumerate() {
            let a = self.line.over * f64::from(t.len()) / self.line.len();
            let b = f64::from(t.len()) - a;
            works.append(&track_along(t, a as f32, b as f32), DVec3::ZERO, 0.0);
            let long = UNIT;
            let n = ((b - a) / long) as usize;
            works.set(&third_rail_unit(long, if i == 0 { -1.0 } else { 1.0 }), (0..n).map(|k| ours(t.chord((a + (k as f64 + 0.5) * long) as f32, (long * 0.5) as f32))));
        }
        // where along the line each stretch of light begins
        let mut bore = Vec::new();
        let mut n = 0;
        for (a, b) in self.line.bores() {
            let count = self.line.units_in(b - a);
            for i in 0..count {
                bore.push((a + (b - a) * i as f64 / count as f64, (first + n) as u16));
                n += 1;
            }
        }
        bore.extend(stations);
        // where a ring lies over itself the light is that of the other end
        if self.line.over > 0.0 {
            let turn = self.line.round[1] - self.line.round[0];
            let all = bore.clone();
            bore.extend(all.iter().filter(|b| b.0 + turn < self.line.len()).map(|b| (b.0 + turn, b.1)));
            bore.extend(all.iter().filter(|b| b.0 >= turn).map(|b| (b.0 - turn, b.1)));
        }
        bore.sort_by(|a, b| a.0.total_cmp(&b.0));
        self.bore = bore;
        // track and rails take the light of the place they lie in
        let marks: Vec<(DVec3, u16)> = self.bore.iter().enumerate().flat_map(|(i, (s, id))| {
            let end = self.bore.get(i + 1).map_or(self.line.len(), |q| q.0);
            let n = ((end - s) / UNIT).round().max(1.0) as usize;
            (0..n).map(|k| (self.line.at(s + (k as f64 + 0.5) * (end - s) / n as f64).0, *id)).collect::<Vec<_>>()
        }).collect();
        let more: Vec<Tag> = works.model.pieces[laid - if ring { 0 } else { 2 }..].par_iter().map(|p| {
            let s = &works.model.shapes[p.shape as usize];
            let m = (s.lo + s.hi) * 0.5;
            let row = |r: usize| f64::from(p.m[r][0]) * m.x + f64::from(p.m[r][1]) * m.y + f64::from(p.m[r][2]) * m.z + f64::from(p.m[r][3]);
            let c = v(row(0), row(1), row(2));
            let outer = marks.iter().min_by(|a, b| a.0.distance_squared(c).total_cmp(&b.0.distance_squared(c))).map_or(0, |m| m.1);
            Tag { outer, inner: 0, mirror, house: 0, far: false, zone: Zone::Under }
        }).collect();
        tags.extend(more);
        assert_eq!(tags.len(), works.model.pieces.len());
        self.blocks.push(Block { works, at: Place::HOME, tags });
    }

    /// The volume of light in the middle of station `k`.
    fn outer_of(&self, k: usize) -> u16 {
        let h = &self.hoods[k];
        let p = v(0.0, 1.0, 0.0);
        self.gauges.iter().position(|g| g.scene == k && g.holds(p)).and_then(|g| self.volumes.iter().position(|q| q.gauge == g)).filter(|_| h.station.bays > 0).unwrap_or(0) as u16
    }

    fn carriage(&mut self) {
        let id = self.scenes.len();
        let mut w = self.car.body.clone();
        for yaw in [0.0, 2.0 * FRAC_PI_2] {
            self.car.leaves.iter().for_each(|q| w.append(q, DVec3::ZERO, yaw));
        }
        w.tidy();
        self.scenes.push(Scene { works: w, night: false });
        let s = &self.car.stock;
        let (l, f, z, high) = (s.length * 0.5 - 0.24, s.floor, s.width * 0.5 - 0.09, s.high);
        let g = Gauge::between(id, Place::HOME, v(-l, f - 0.02, -z), v(l, f + high, z), DVec3::splat(0.24));
        let volume = self.volume(g, Place::HOME, true);
        self.mirrors.push(Mirror { scene: id, axes: Place::HOME, at: v(0.6, f + 1.5, 0.0), lo: v(-l, f, 0.05 - z), hi: v(l, f + high, z - 0.05) });
        self.car_light = (volume, self.mirrors.len() as u16 - 1);
    }
}

/// The car of every train.
#[must_use]
pub fn car_model_spec() -> CarSpec {
    CarSpec::default()
}

fn car_model(which: Which) -> CarModel {
    let p = match which { Which::City => parts(&car_model_spec()), Which::Loop => crate::coach::coach_parts() };
    let mut body = p.body;
    body.tidy();
    let [truck, axle] = truck_parts();
    CarModel { stock: which.stock(), body, leaves: p.leaves, slide: p.slide, truck, axle }
}
