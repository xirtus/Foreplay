// SPDX-License-Identifier: MPL-2.0
//! The great wheel of the Chicago fair of 1893 (`foreplay-polyamour::fair_ferris_wheel`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Two wheels side by side on one forged axle, each an outer and an inner crown joined by a
//! riveted lattice, hung from a cast hub by slender tension rods like a bicycle wheel. Between
//! the wheels 36 wooden cars swing from pins at the rim. Lattice towers on each side carry the
//! axle in its bearings; boarding platforms stand under the wheel.
//!
//! Published figures (Chicago Historical Society, "The World's Columbian Exposition"; the
//! Smithsonian and the Linda Hall Library on G. W. G. Ferris): 264 ft high, 250 ft across,
//! towers 140 ft, axle 45 ft 6 in long and 33 in thick, hubs 16 ft across, 36 cars of 60 riders.
//! Estimated from photographs: the depth of the crown, the spacing of the wheels, the number of
//! rods, the size of a car (24 by 13 by 10 ft is the figure most often given) and the towers'
//! spread at the foot.
//!
//! Frame: metres, y up, the axle along z through (0, axle height, 0), the ground at y = 0.

use crate::building_model::{BuildingModel, Stuff};
use crate::building_trim::{join, lathe, soft_box, tube};
use crate::iron_glass::{lattice_field, part, part_one, within};
use crate::suspension_bridge::{BridgeError, levels, member, once, place, touch};
use bevy_math::{DMat3, DVec2, DVec3};
use std::f64::consts::{PI, TAU};

const FT: f64 = 0.3048;
const INCH: f64 = 0.0254;

/// Colour sets in `tint`.
pub mod tint {
    /// Iron painted in the fair's dark colour.
    pub const IRON: f32 = 2.0;
    /// Varnished wood and the cars' paint.
    pub const CAR: f32 = 0.0;
    pub const PLAIN: f32 = 0.0;
}

#[derive(Clone, Debug, PartialEq)]
pub struct FerrisSpec {
    /// Across the outer crown.
    pub diameter: f64,
    /// Top of the wheel above the ground.
    pub height: f64,
    /// Depth of the crown lattice between outer and inner crown.
    pub crown_depth: f64,
    /// Between the planes of the two wheels.
    pub wheel_gap: f64,
    pub axle_length: f64,
    pub axle_diameter: f64,
    pub hub_diameter: f64,
    /// Tension rods on each wheel.
    pub rods: usize,
    pub cars: usize,
    /// Car length (along the axle), width and height.
    pub car: [f64; 3],
    pub riders_per_car: usize,
    /// How far the foot of each tower spreads to either side of the axle.
    pub tower_spread: f64,
}

impl Default for FerrisSpec {
    fn default() -> Self {
        Self {
            diameter: 250.0 * FT,
            height: 264.0 * FT,
            crown_depth: 19.0 * FT,
            wheel_gap: 28.5 * FT,
            axle_length: 45.5 * FT,
            axle_diameter: 33.0 * INCH,
            hub_diameter: 16.0 * FT,
            rods: 72,
            cars: 36,
            car: [24.0 * FT, 13.0 * FT, 10.0 * FT],
            riders_per_car: 60,
            tower_spread: 50.0 * FT,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct FerrisFacts {
    pub height: f64,
    pub diameter: f64,
    pub axle_height: f64,
    pub cars: usize,
    pub riders: usize,
    pub rods: usize,
}

fn v2(x: f64, y: f64) -> DVec2 {
    DVec2::new(x, y)
}
fn v3(x: f64, y: f64, z: f64) -> DVec3 {
    DVec3::new(x, y, z)
}

impl FerrisSpec {
    fn check(&self) -> Result<(), BridgeError> {
        within("diameter", self.diameter, 10.0, 300.0)?;
        within("height", self.height, self.diameter * 0.6, self.diameter * 2.0)?;
        within("crown depth", self.crown_depth, 0.3, self.diameter * 0.2)?;
        within("wheel gap", self.wheel_gap, self.car[0] + 0.4, self.axle_length - 1.0)?;
        within("hub", self.hub_diameter, self.axle_diameter * 1.5, self.diameter * 0.4 - self.crown_depth)?;
        within("cars", self.cars as f64, 4.0, 200.0)?;
        within("rods", self.rods as f64, 6.0, 400.0)?;
        within("car height", self.car[2], 1.0, self.height - self.diameter - 0.2)?;
        within("car width", self.car[1], 1.0, self.diameter * TAU / self.cars as f64 - 0.3)?;
        Ok(())
    }

    pub fn axle_height(&self) -> f64 {
        self.height - self.diameter * 0.5
    }
}

/// Builds the wheel, its towers, cars and platforms.
pub fn ferris_wheel(s: &FerrisSpec) -> Result<(BuildingModel, FerrisFacts), BridgeError> {
    s.check()?;
    let mut m = BuildingModel::default();
    let r_out = s.diameter * 0.5;
    let r_in = r_out - s.crown_depth;
    let hub = s.hub_diameter * 0.5;
    let c = v3(0.0, s.axle_height(), 0.0);
    let zw = s.wheel_gap * 0.5;
    let iron = |m: &mut BuildingModel, mesh: crate::building_pieces::PieceMesh, bears: bool| once(m, mesh, Stuff::WroughtIron, tint::IRON, bears);

    // axle and the two hubs
    let axle = iron(&mut m, tube(&[c - DVec3::Z * s.axle_length * 0.5, c + DVec3::Z * s.axle_length * 0.5], s.axle_diameter * 0.5, 24), true);
    let mut hubs = [None, None];
    for (k, zs) in [-1.0, 1.0].into_iter().enumerate() {
        // a cast spider: a thick ring on the axle with flanges for the rods
        let w = 1.6;
        let mut h = lathe(&[v2(s.axle_diameter * 0.5, -w), v2(hub, -w), v2(hub, -w + 0.35), v2(hub * 0.55, -0.3), v2(hub * 0.55, 0.3), v2(hub, w - 0.35), v2(hub, w), v2(s.axle_diameter * 0.5, w)], DVec3::ZERO, 36);
        h = crate::suspension_bridge::placed(h, DMat3::from_rotation_x(PI * 0.5), c + DVec3::Z * zs * (zw + 0.4));
        let id = once(&mut m, h, Stuff::CastIron, tint::IRON, true);
        touch(&mut m, axle, id, c + DVec3::Z * zs * (zw + 0.4), DVec3::Z, PI * s.axle_diameter * 1.6);
        hubs[k] = id;
    }

    // the crown: one lattice field between two car pins, placed round both wheels
    let n = s.cars;
    let step = TAU / n as f64;
    let field = |level: u32| {
        let q = [v2(r_out, 0.0), v2(r_out * step.cos(), r_out * step.sin()), v2(r_in * step.cos(), r_in * step.sin()), v2(r_in, 0.0)];
        lattice_field(q, 0.55, [true, false], level)
    };
    let field = part(&mut m, levels(|l| field(l.min(1) * 2), [90.0, 0.0]), Stuff::WroughtIron);
    let mut crowns: [Vec<u32>; 2] = [Vec::new(), Vec::new()];
    for (k, zs) in [-1.0, 1.0].into_iter().enumerate() {
        for i in 0..n {
            let turn = DMat3::from_rotation_z(step * i as f64);
            let id = place(&mut m, field, c + DVec3::Z * zs * zw, turn, tint::IRON, true);
            if let Some(&prev) = crowns[k].last() {
                let a = step * i as f64;
                touch(&mut m, Some(prev), Some(id), c + v3(r_out * a.cos(), r_out * a.sin(), zs * zw), v3(-a.sin(), a.cos(), 0.0), 0.3);
            }
            crowns[k].push(id);
        }
        let (first, last) = (crowns[k][0], crowns[k][n - 1]);
        touch(&mut m, Some(last), Some(first), c + v3(r_out, 0.0, zs * zw), DVec3::Y, 0.3);
    }

    // tension rods from the hub flanges to the inner crown, crossing like a bicycle wheel's
    let rod_r = 2.5 * INCH * 0.5;
    let mut rods = 0;
    for (k, zs) in [-1.0, 1.0].into_iter().enumerate() {
        for i in 0..s.rods {
            let a = TAU * i as f64 / s.rods as f64;
            let lean = if i % 2 == 0 { 1.0 } else { -1.0 } * 0.35;
            let flange = zs * (zw + 0.4) + zs * if i % 2 == 0 { 1.2 } else { -1.2 };
            let from = c + v3(hub * (a + lean).cos(), hub * (a + lean).sin(), flange);
            let to = c + v3(r_in * a.cos(), r_in * a.sin(), zs * zw);
            let id = iron(&mut m, tube(&[from, to], rod_r, 6), true);
            touch(&mut m, hubs[k], id, from, (to - from).normalize(), PI * rod_r * rod_r);
            let field_of = ((a / step).floor() as usize).min(n - 1);
            touch(&mut m, Some(crowns[k][field_of]), id, to, (to - from).normalize(), PI * rod_r * rod_r);
            rods += 1;
        }
    }

    // pins across between the wheels at every car, struts and crossed rods between the crowns
    let pin_r = 0.16;
    let mut pins = Vec::new();
    for i in 0..n {
        let a = step * i as f64;
        let (ca, sa) = (a.cos(), a.sin());
        let at = |r: f64, z: f64| c + v3(r * ca, r * sa, z);
        let pin = iron(&mut m, tube(&[at(r_out, -zw - 0.3), at(r_out, zw + 0.3)], pin_r, 12), true);
        touch(&mut m, Some(crowns[0][i]), pin, at(r_out, -zw), DVec3::Z, 0.08);
        touch(&mut m, Some(crowns[1][i]), pin, at(r_out, zw), DVec3::Z, 0.08);
        pins.push(pin);
        let strut = iron(&mut m, member(at(r_in, -zw + 0.3), at(r_in, zw - 0.3), 0.35, 0.35, v3(ca, sa, 0.0)), true);
        touch(&mut m, Some(crowns[0][i]), strut, at(r_in, -zw + 0.3), DVec3::Z, 0.1);
        touch(&mut m, Some(crowns[1][i]), strut, at(r_in, zw - 0.3), DVec3::Z, 0.1);
        if i % 2 == 0 {
            let b = a + step;
            let at_b = |r: f64, z: f64| c + v3(r * b.cos(), r * b.sin(), z);
            for (p, q) in [(at(r_in, -zw + 0.3), at_b(r_in, zw - 0.3)), (at(r_in, zw - 0.3), at_b(r_in, -zw + 0.3))] {
                let x = iron(&mut m, tube(&[p, q], 0.04, 6), false);
                touch(&mut m, strut, x, p, (q - p).normalize(), 0.005);
            }
        }
    }

    // cars hang plumb under their pins
    let [cl, cw, ch] = s.car;
    let car = car_parts(&mut m, cl, cw, ch);
    for (i, &pin) in pins.iter().enumerate() {
        let a = step * i as f64;
        let p = c + v3(r_out * a.cos(), r_out * a.sin(), 0.0);
        hang_car(&mut m, &car, p, pin);
    }

    // towers: on each side two lattice legs lean in to the bearing, braced across
    let foot_z = s.axle_length * 0.5 - 1.0;
    for zs in [-1.0, 1.0] {
        let z = zs * foot_z;
        let top = c + DVec3::Z * z;
        let bearing = once(&mut m, soft_box(top + v3(-1.6, -1.4, -1.0), top + v3(1.6, s.axle_diameter * 0.5 + 0.4, 1.0), 0.1), Stuff::CastIron, tint::IRON, true);
        touch(&mut m, axle, bearing, top, DVec3::Y, 1.0);
        let mut legs = Vec::new();
        for xs in [-1.0, 1.0] {
            for dz in [-1.0, 1.0] {
                let foot = v3(xs * s.tower_spread * 0.5, 0.0, z + dz * 3.2);
                let head = top + v3(xs * 1.2, -1.4, dz * 0.9);
                let up = (head - foot).cross(DVec3::Z).normalize();
                let leg = once(&mut m, crate::suspension_bridge::laced(foot, head, 0.9, 1.5, up, 0), Stuff::WroughtIron, tint::IRON, true);
                touch(&mut m, leg, bearing, head, DVec3::Y, 1.0);
                let pier = once(&mut m, soft_box(foot + v3(-1.4, -2.0, -1.4), foot + v3(1.4, 0.4, 1.4), 0.08), Stuff::Granite, tint::PLAIN, true);
                touch(&mut m, pier, leg, foot, DVec3::Y, 1.5);
                legs.push((leg, foot, head));
            }
        }
        // horizontal ties and crossed bracing, every few metres up
        let levels_n = 5;
        for l in 1..levels_n {
            let t = l as f64 / levels_n as f64;
            let at = |k: usize| legs[k].1.lerp(legs[k].2, t);
            for (a, b) in [(0, 2), (1, 3), (0, 1), (2, 3)] {
                let tie = iron(&mut m, member(at(a), at(b), 0.35, 0.5, DVec3::Y), false);
                touch(&mut m, legs[a].0, tie, at(a), (at(b) - at(a)).normalize(), 0.1);
                touch(&mut m, legs[b].0, tie, at(b), (at(a) - at(b)).normalize(), 0.1);
            }
            let t0 = (l - 1) as f64 / levels_n as f64;
            let below = |k: usize| legs[k].1.lerp(legs[k].2, t0);
            for (a, b) in [(0, 2), (2, 0), (1, 3), (3, 1)] {
                let x = iron(&mut m, member(below(a), at(b), 0.18, 0.25, DVec3::Z), false);
                touch(&mut m, legs[a].0, x, below(a), DVec3::Y, 0.05);
            }
        }
    }

    // boarding platforms: six stepped decks under the wheel, as the cars stopped six at a time
    let bottom = c.y - r_out - ch - 0.4;
    for k in 0..6 {
        let y = (bottom - 0.25 - k as f64 * 0.0).max(0.4);
        let x = (k as f64 - 2.5) * (cw + 0.6);
        let deck_y = y + (x.abs() / r_out).powi(2) * r_out * 0.5;
        let deck = once(&mut m, soft_box(v3(x - cw * 0.5 - 0.3, deck_y - 0.3, -cl * 0.5 - 2.5), v3(x + cw * 0.5 + 0.3, deck_y, cl * 0.5 + 2.5), 0.03), Stuff::Timber, tint::PLAIN, true);
        for (px, pz) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
            let post = soft_box(v3(x + px * (cw * 0.5) - 0.15, 0.0, pz * (cl * 0.5 + 2.2) - 0.15), v3(x + px * (cw * 0.5) + 0.15, deck_y - 0.3, pz * (cl * 0.5 + 2.2) + 0.15), 0.02);
            let id = once(&mut m, post, Stuff::Timber, tint::PLAIN, true);
            touch(&mut m, id, deck, v3(x + px * cw * 0.5, deck_y - 0.3, pz * (cl * 0.5 + 2.2)), DVec3::Y, 0.09);
        }
    }

    let facts = FerrisFacts {
        height: c.y + r_out,
        diameter: s.diameter,
        axle_height: c.y,
        cars: n,
        riders: n * s.riders_per_car,
        rods,
    };
    Ok((m, facts))
}

/// Shapes of one car, in a frame with the pin at the origin and the car hanging down -y,
/// its length along z.
struct CarParts {
    body: [crate::iron_glass::Part; 6],
    pane_side: crate::iron_glass::Part,
    pane_end: crate::iron_glass::Part,
    windows: usize,
    size: [f64; 3],
}

fn car_parts(m: &mut BuildingModel, l: f64, w: f64, h: f64) -> CarParts {
    let drop = 0.9; // pin to roof
    let top = -drop;
    let floor = top - h;
    let (hl, hw) = (l * 0.5, w * 0.5);
    let post = 0.12;
    let windows = ((l - 1.0) / 1.05).floor().max(2.0) as usize;
    // floor and the frame of posts and rails
    let floor_mesh = soft_box(v3(-hw, floor - 0.25, -hl), v3(hw, floor, hl), 0.03);
    let mut frame = soft_box(v3(-hw, floor, -hl), v3(hw, floor + 1.0, -hl + 0.06), 0.01);
    join(&mut frame, &soft_box(v3(-hw, floor, hl - 0.06), v3(hw, floor + 1.0, hl), 0.01));
    for xs in [-1.0, 1.0] {
        let x = xs * (hw - 0.03);
        // panelled lower wall, rail under the windows and the cornice above them
        join(&mut frame, &soft_box(v3(x - 0.04, floor, -hl), v3(x + 0.04, floor + 1.0, hl), 0.01));
        join(&mut frame, &soft_box(v3(x - 0.08, floor + 1.0, -hl), v3(x + 0.08, floor + 1.12, hl), 0.02));
        join(&mut frame, &soft_box(v3(x - 0.08, top - 0.35, -hl), v3(x + 0.08, top, hl), 0.02));
        for i in 0..=windows {
            let z = -hl + l * i as f64 / windows as f64;
            join(&mut frame, &soft_box(v3(x - post * 0.5, floor + 1.12, z - post * 0.5), v3(x + post * 0.5, top - 0.35, z + post * 0.5), 0.01));
        }
    }
    for zs in [-1.0, 1.0] {
        let z = zs * (hl - 0.03);
        join(&mut frame, &soft_box(v3(-hw, top - 0.35, z - 0.08), v3(hw, top, z + 0.08), 0.02));
        for xs in [-1.0, 0.0, 1.0] {
            join(&mut frame, &soft_box(v3(xs * (hw - 0.06) - 0.06, floor + 1.0, z - 0.06), v3(xs * (hw - 0.06) + 0.06, top - 0.35, z + 0.06), 0.01));
        }
    }
    // roof: a shallow arch with a lantern along the top
    let mut roof = PieceMeshBuilder::arch(w + 0.3, l + 0.3, 0.45, top);
    join(&mut roof, &soft_box(v3(-0.5, top + 0.35, -hl * 0.8), v3(0.5, top + 0.75, hl * 0.8), 0.06));
    // iron hangers from the pin to the roof, and the pin's bushes
    let mut hanger = PieceMeshBuilder::empty();
    for zs in [-1.0, 1.0] {
        let z = zs * (hl - 0.4);
        join(&mut hanger, &tube(&[v3(0.0, 0.0, z), v3(-0.9, top + 0.2, z)], 0.05, 6));
        join(&mut hanger, &tube(&[v3(0.0, 0.0, z), v3(0.9, top + 0.2, z)], 0.05, 6));
        join(&mut hanger, &tube(&[v3(0.0, 0.0, z - 0.12), v3(0.0, 0.0, z + 0.12)], 0.24, 12));
    }
    // seats: two long benches inside
    let mut seats = PieceMeshBuilder::empty();
    for xs in [-1.0, 1.0] {
        join(&mut seats, &soft_box(v3(xs * (hw - 0.55) - 0.25, floor, -hl + 0.8), v3(xs * (hw - 0.55) + 0.25, floor + 0.45, hl - 0.8), 0.03));
    }
    let door = soft_box(v3(-0.45, floor + 0.05, hl - 0.02), v3(0.45, floor + 2.1, hl + 0.04), 0.02);
    let body = [
        part_one(m, floor_mesh, Stuff::Timber),
        part_one(m, frame, Stuff::PaintedWood),
        part_one(m, roof, Stuff::Zinc),
        part_one(m, hanger, Stuff::WroughtIron),
        part_one(m, seats, Stuff::Timber),
        part_one(m, door, Stuff::PaintedWood),
    ];
    let pane_h = (top - 0.35) - (floor + 1.12);
    let pane_w = l / windows as f64 - post;
    let pane_side = part_one(m, soft_box(v3(-0.006, 0.0, -pane_w * 0.5), v3(0.006, pane_h, pane_w * 0.5), 0.0), Stuff::Glass);
    let pane_end = part_one(m, soft_box(v3(0.0, 0.0, -0.006), v3(hw - 0.12, pane_h, 0.006), 0.0), Stuff::Glass);
    CarParts { body, pane_side, pane_end, windows, size: [l, w, h] }
}

/// Small mesh helpers for the car.
struct PieceMeshBuilder;
impl PieceMeshBuilder {
    fn empty() -> crate::building_pieces::PieceMesh {
        crate::building_pieces::PieceMesh::default()
    }
    /// A shallow arched roof over `w` by `l`, its eaves at `y`.
    fn arch(w: f64, l: f64, rise: f64, y: f64) -> crate::building_pieces::PieceMesh {
        let n = 10;
        let mut m = Self::empty();
        for i in 0..n {
            let x0 = -w * 0.5 + w * i as f64 / n as f64;
            let x1 = x0 + w / n as f64;
            let yy = |x: f64| y + rise * (1.0 - (2.0 * x / w).powi(2));
            let (y0, y1) = (yy(x0), yy(x1));
            let mid = 0.5 * (x0 + x1);
            let ang = (y1 - y0).atan2(x1 - x0);
            let piece = soft_box(v3(-(x1 - x0) * 0.5 - 0.01, -0.04, -l * 0.5), v3((x1 - x0) * 0.5 + 0.01, 0.04, l * 0.5), 0.0);
            join(&mut m, &crate::suspension_bridge::placed(piece, DMat3::from_rotation_z(ang), v3(mid, 0.5 * (y0 + y1), 0.0)));
        }
        m
    }
}

fn hang_car(m: &mut BuildingModel, car: &CarParts, pin_at: DVec3, pin: Option<u32>) {
    let id = |m: &mut BuildingModel, p, at| Some(place(m, p, at, DMat3::IDENTITY, tint::CAR, false));
    let [l, w, h] = car.size;
    let top = pin_at.y - 0.9;
    let floor = top - h;
    let ids: Vec<Option<u32>> = car.body.iter().map(|&p| id(m, p, pin_at)).collect();
    let (fl, frame, roof, hanger, seats, door) = (ids[0], ids[1], ids[2], ids[3], ids[4], ids[5]);
    touch(m, pin, hanger, pin_at + v3(0.0, 0.0, l * 0.5 - 0.4), DVec3::Y, 0.05);
    touch(m, hanger, roof, pin_at + v3(0.9, -0.7, l * 0.5 - 0.4), DVec3::Y, 0.01);
    touch(m, roof, frame, v3(pin_at.x + w * 0.5 - 0.03, top, pin_at.z), DVec3::Y, 2.0);
    touch(m, frame, fl, v3(pin_at.x + w * 0.5 - 0.1, floor, pin_at.z), DVec3::Y, 2.0);
    touch(m, fl, seats, v3(pin_at.x + w * 0.5 - 0.55, floor, pin_at.z), DVec3::Y, 1.0);
    touch(m, frame, door, v3(pin_at.x, floor + 1.0, pin_at.z + l * 0.5), DVec3::Z, 0.1);
    let pane_w = l / car.windows as f64;
    for xs in [-1.0, 1.0] {
        for i in 0..car.windows {
            let z = pin_at.z - l * 0.5 + pane_w * (i as f64 + 0.5);
            let p = id(m, car.pane_side, v3(pin_at.x + xs * (w * 0.5 - 0.03), floor + 1.12, z));
            touch(m, frame, p, v3(pin_at.x + xs * (w * 0.5 - 0.03), floor + 1.12, z), DVec3::Y, 0.01);
        }
    }
    for zs in [-1.0, 1.0] {
        for xs in [-1.0, 1.0] {
            let at = v3(pin_at.x + if xs < 0.0 { -(w * 0.5 - 0.06) } else { 0.06 }, floor + 1.12, pin_at.z + zs * (l * 0.5 - 0.03));
            let p = id(m, car.pane_end, at);
            touch(m, frame, p, at, DVec3::Y, 0.01);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iron_glass_landmarks::loose_contacts;

    fn near(what: &str, got: f64, want: f64, share: f64) {
        assert!((got / want - 1.0).abs() <= share, "{what}: {got:.2}, wanted {want:.2}");
    }

    #[test]
    fn ferris_wheel_holds_to_published_numbers() {
        let (m, f) = ferris_wheel(&FerrisSpec::default()).unwrap();
        println!("ferris wheel: {} pieces, {} shapes, {} triangles, {} contacts; {f:?}", m.pieces.len(), m.shapes.len(), m.triangles(0), m.contacts.len());
        for s in &m.shapes {
            for l in &s.lods {
                assert!(l.mesh.indices.len() % 3 == 0);
                assert!(l.mesh.vertices.iter().all(|v| v.pos.iter().chain(&v.normal).all(|x| x.is_finite())));
            }
        }
        let loose = loose_contacts(&m, 0.3);
        assert!(loose.is_empty(), "{} loose, first {:?}", loose.len(), loose.first());
        // 264 ft high, 250 ft across, 36 cars of 60 riders (2,160), axle 45 ft 6 in
        near("height", f.height, 264.0 * FT, 0.02);
        near("diameter", f.diameter, 250.0 * FT, 0.02);
        assert_eq!(f.riders, 2160);
        let (lo, hi) = m.bounds().unwrap();
        near("top", hi.y, 264.0 * FT, 0.02);
        assert!(lo.y < 0.0 && lo.y > -3.0);
        assert!(m.pieces.len() < 40_000);
    }

    #[test]
    fn ferris_wheels_of_other_sizes_build_and_repeat() {
        let base = FerrisSpec::default();
        for k in [0.6, 1.4] {
            let s = FerrisSpec {
                diameter: base.diameter * k,
                height: base.height * k,
                crown_depth: base.crown_depth * k,
                wheel_gap: base.wheel_gap * k.max(1.0),
                axle_length: base.axle_length * k.max(1.0),
                hub_diameter: base.hub_diameter * k,
                tower_spread: base.tower_spread * k,
                car: base.car.map(|c| c * k),
                ..base.clone()
            };
            assert!(ferris_wheel(&s).is_ok(), "size {k}");
        }
        let (a, _) = ferris_wheel(&base).unwrap();
        let (b, _) = ferris_wheel(&base).unwrap();
        assert_eq!(a.pieces, b.pieces);
    }
}
