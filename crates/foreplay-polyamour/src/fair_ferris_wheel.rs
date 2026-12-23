// SPDX-License-Identifier: MPL-2.0
//! The great wheel of the Chicago fair of 1893 (`foreplay-polyamour::fair_ferris_wheel`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Two wheels side by side on one forged axle. Each has an outer crown, a curved riveted box
//! girder that carries the cast drive teeth, and an inner crown of straight laced chords; laced
//! posts and crossed rods join them. The wheels hang from cast hubs by pairs of tension rods, like
//! bicycle wheels. Laced struts tie the two wheels together inside the circle that the cars swing
//! through. The cars hang between the outer crowns from short pins at the ridge of their roofs.
//!
//! Published figures
//! - Luther V. Rice, who built it, in the Report of the Committee on Awards (1901): wheel 250 ft,
//!   rims 28.5 ft apart, 36 sections, rods 2-9/16 in and 80 ft long, car pins 6.5 in, cars 26 by 13
//!   by 9 ft with 38 chairs, six platforms on each side, about 3,000 lamps (1,540 on the wheel
//!   itself according to J. P. Barrett, 1894).
//! - Hyde Park Historical Society: top at 264 ft, axle 45.5 ft long and 33 in thick, hubs 16 ft
//!   across, five plate-glass windows on each side of a car, towers on eight piers.
//! - Usual figures for the towers: 40 by 50 ft at the foot, 6 ft square at the top.
//!
//! The depth between the crowns is given as 40 ft and (by Rice) 45 ft; B. L. Singley's side view of
//! 1893 (Library of Congress) measures about 42 ft. 40 ft is used, as it also comes closest to
//! rods 80 ft long. The layout of posts, struts,
//! curved brackets, tower panels and car frames follows that photograph, B. W. Kilburn's stereo
//! card 8285 ("Near view of the Ferris Wheel") and the photograph of the axle before it was
//! raised. Estimated from them: all sections of the members, the pitch of the teeth, the shape of
//! the hub's castings, the arched plate girders at the foot, the boarding decks. The chain and
//! its sprocket wheels in the pit are not modelled.
//!
//! Frame: metres, y up, the axle along z through (0, axle height, 0), the ground at y = 0.

use crate::building_model::{BuildingModel, Stuff};
use crate::building_pieces::{PieceLod, PieceMesh};
use crate::building_trim::{join, lathe, plate, shifted, soft_box, tube};
use crate::iron_glass::{Part, flight, part, part_one, railing, rivets, v2, v3, within};
use crate::suspension_bridge::{BridgeError, laced, levels, member, once, place, placed, touch};
use bevy_math::{DMat3, DVec2, DVec3};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

const FT: f64 = 0.3048;
const INCH: f64 = 0.0254;

/// Colour sets in `tint`.
pub mod tint {
    /// Iron painted in the wheel's dark colour.
    pub const IRON: f32 = 2.0;
    /// The cars' cream paint.
    pub const CAR: f32 = 0.0;
    /// The cars' brown undersides and roofs.
    pub const CAR_DARK: f32 = 1.0;
    pub const PLAIN: f32 = 0.0;
}

#[derive(Clone, Debug, PartialEq)]
pub struct FerrisSpec {
    /// Across the teeth of the outer crown.
    pub diameter: f64,
    /// Top of the wheel above the ground.
    pub height: f64,
    /// From the outside of the outer crown to the inner crown.
    pub crown_depth: f64,
    /// Depth and width of the outer crown's box girder.
    pub crown: [f64; 2],
    /// Between the planes of the two wheels.
    pub wheel_gap: f64,
    pub axle_length: f64,
    pub axle_diameter: f64,
    pub hub_diameter: f64,
    /// Diameter of the tension rods; there are two to each post of each wheel.
    pub rod_diameter: f64,
    pub cars: usize,
    /// Car length (along the axle), width and height from floor to eaves.
    pub car: [f64; 3],
    pub riders_per_car: usize,
    pub chairs: usize,
    /// Drive teeth between two cars.
    pub teeth: usize,
    /// Foot of each tower: along the axle and across it.
    pub tower_foot: [f64; 2],
    /// Cars that can load at once.
    pub decks: usize,
}

impl Default for FerrisSpec {
    fn default() -> Self {
        Self {
            diameter: 250.0 * FT,
            height: 264.0 * FT,
            crown_depth: 40.0 * FT,
            crown: [25.5 * INCH, 19.0 * INCH],
            wheel_gap: 28.5 * FT,
            axle_length: 45.5 * FT,
            axle_diameter: 33.0 * INCH,
            hub_diameter: 16.0 * FT,
            rod_diameter: 2.5625 * INCH,
            cars: 36,
            car: [26.0 * FT, 13.0 * FT, 9.0 * FT],
            riders_per_car: 60,
            chairs: 38,
            teeth: 18,
            tower_foot: [40.0 * FT, 50.0 * FT],
            decks: 6,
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
    pub rod_length: f64,
    pub lamps: usize,
}

/// Height of the drive teeth.
const TOOTH: f64 = 0.17;
/// From the car's pin down to the eaves.
const EAVES: f64 = 0.55;
/// Depth of the car's underframe.
const KEEL: f64 = 0.72;
/// Lamps on one side of one girder between two cars.
const LAMPS: usize = 10;

impl FerrisSpec {
    fn check(&self) -> Result<(), BridgeError> {
        within("diameter", self.diameter, 20.0, 300.0)?;
        within("cars", self.cars as f64, 8.0, 120.0)?;
        within("crown girder", self.crown[0], 0.1, 3.0)?;
        within("crown width", self.crown[1], 0.1, 3.0)?;
        within("car length", self.car[0], 1.5, self.wheel_gap - self.crown[1] - 0.1)?;
        within("car width", self.car[1], 1.0, self.diameter * PI / self.cars as f64 - 0.3)?;
        within("car height", self.car[2], 1.0, 6.0)?;
        within("height", self.height, self.diameter + self.car[2] + KEEL + EAVES - 0.5, self.diameter * 2.0)?;
        within("crown depth", self.crown_depth, self.swing() + self.crown[0] + 1.2, self.diameter * 0.35)?;
        within("hub", self.hub_diameter, self.axle_diameter * 2.0, self.diameter - self.crown_depth * 2.0 - 3.0)?;
        within("axle", self.axle_length, self.wheel_gap + 3.0, self.wheel_gap * 4.0)?;
        within("teeth", self.teeth as f64, 2.0, 60.0)?;
        within("decks", self.decks as f64, 0.0, 10.0)?;
        Ok(())
    }

    pub fn axle_height(&self) -> f64 {
        self.height - self.diameter * 0.5
    }

    /// Radius of the circle that a car needs round its pin.
    fn swing(&self) -> f64 {
        let w = self.car[1] * 0.5;
        let floor = EAVES + self.car[2];
        v2(w, floor).length().max(v2(w * 0.55, floor + KEEL).length()) + 0.15
    }
}

/// Outline of a piece of a ring between two radii and two angles, counter-clockwise.
fn sector(r0: f64, r1: f64, a0: f64, a1: f64, n: usize) -> Vec<DVec2> {
    let at = |r: f64, i: usize| {
        let a = a0 + (a1 - a0) * i as f64 / n as f64;
        v2(r * a.cos(), r * a.sin())
    };
    (0..=n).rev().map(|i| at(r0, i)).chain((0..=n).map(|i| at(r1, i))).collect()
}

/// `plate` with sharp edges, lying in XY with its middle at `z`.
fn sheet(o: &[DVec2], z: f64, t: f64) -> PieceMesh {
    let mut m = plate(o, z - t * 0.5, z + t * 0.5, 0.0);
    // plate() leaves its back open; the same sheet turned round closes it
    let back: Vec<DVec2> = o.iter().map(|p| v2(p.x, -p.y)).rev().collect();
    let turned = placed(plate(&back, -z - t * 0.5, -z + t * 0.5, 0.0), DMat3::from_rotation_x(PI), DVec3::ZERO);
    join(&mut m, &turned);
    m
}

/// Tension rod with sleeve nuts and a forked end at `a`.
fn tie_rod(a: DVec3, b: DVec3, r: f64, nuts: &[f64], level: u32) -> PieceMesh {
    let sides = if level == 0 { 10 } else { 4 };
    let mut m = tube(&[a, b], r, sides);
    let d = (b - a).normalize_or(DVec3::X);
    for &t in nuts {
        let p = a.lerp(b, t);
        join(&mut m, &tube(&[p - d * r * 7.0, p + d * r * 7.0], r * 1.75, if level == 0 { 6 } else { 4 }));
    }
    if level == 0 {
        for (p, s) in [(a, 1.0), (b, -1.0)] {
            join(&mut m, &member(p - d * s * r * 2.0, p + d * s * r * 8.0, r * 4.4, r * 3.0, DVec3::Z.cross(d)));
        }
    }
    m
}

/// The cast hub in the XY plane: two drilled flanges, spokes between them and the boss.
fn hub_mesh(r: f64, bore: f64, holes: usize, flange: f64, level: u32) -> PieceMesh {
    let turn = DMat3::from_rotation_x(FRAC_PI_2);
    let round = |p: &[DVec2]| placed(lathe(p, DVec3::ZERO, if level == 0 { 48 } else { 20 }), turn, DVec3::ZERO);
    let mut m = PieceMesh::default();
    let (ring, hole) = (r * 0.62, r * 0.028);
    for s in [-1.0, 1.0] {
        let z = s * flange;
        if level == 0 {
            // each sixteenth ends in half a hole on both sides, so the flange is truly drilled
            let step = TAU / holes as f64;
            for i in 0..holes {
                let (a0, a1) = (step * i as f64, step * (i + 1) as f64);
                let rh = r * 0.915;
                let bite = |a: f64, side: f64| -> Vec<DVec2> {
                    let (c, e, t) = (v2(a.cos(), a.sin()) * rh, v2(a.cos(), a.sin()), v2(-a.sin(), a.cos()));
                    (0..=6).map(|k| {
                        let b = PI * k as f64 / 6.0;
                        c + e * hole * -b.cos() * side + t * hole * b.sin() * side
                    }).collect()
                };
                let mut o: Vec<DVec2> = vec![v2(a0.cos(), a0.sin()) * ring];
                o.extend(bite(a0, 1.0));
                o.extend((0..=3).map(|k| { let a = a0 + (a1 - a0) * k as f64 / 3.0; v2(a.cos(), a.sin()) * r }));
                o.extend(bite(a1, -1.0));
                o.push(v2(a1.cos(), a1.sin()) * ring);
                join(&mut m, &sheet(&o, z, r * 0.045));
            }
        } else {
            join(&mut m, &sheet(&sector(ring, r, 0.0, PI, 14), z, r * 0.045));
            join(&mut m, &sheet(&sector(ring, r, PI, TAU, 14), z, r * 0.045));
        }
        // raised collar with its circle of bolts
        let (c0, c1) = (r * 0.58, r * 0.665);
        let (lo, hi) = (z - r * 0.045, z + r * 0.045);
        join(&mut m, &round(&[v2(c0, lo), v2(c1, lo), v2(c1, hi), v2(c0, hi), v2(c0, lo)]));
        if level == 0 {
            for i in 0..32 {
                let a = TAU * (i as f64 + 0.5) / 32.0;
                let p = v3(a.cos(), a.sin(), 0.0) * (c0 + c1) * 0.5 + DVec3::Z * (z + s * r * 0.045);
                join(&mut m, &tube(&[p, p + DVec3::Z * s * 0.04], 0.03, 6));
            }
        }
    }
    let boss = bore * 1.5;
    let half = flange + r * 0.12;
    join(&mut m, &round(&[v2(bore, -half), v2(boss, -half), v2(boss * 1.06, -half * 0.8), v2(boss * 1.06, half * 0.8), v2(boss, half), v2(bore, half)]));
    let ribs = if level == 0 { 32 } else { 12 };
    for i in 0..ribs {
        let a = TAU * i as f64 / ribs as f64;
        let e = v3(a.cos(), a.sin(), 0.0);
        join(&mut m, &member(e * boss, e * r * 0.6, 2.0 * flange * 0.92, r * 0.028, v3(-a.sin(), a.cos(), 0.0)));
    }
    m
}

/// Curved box girder of the outer crown between two posts, with cover plates, splices and rivets.
fn crown_mesh(r0: f64, r1: f64, w: f64, step: f64, level: u32) -> PieceMesh {
    let n = if level == 0 { 6 } else { 3 };
    let t = 0.014;
    if level > 0 {
        return sheet(&sector(r0, r1, 0.0, step, n), 0.0, w);
    }
    let mut m = PieceMesh::default();
    for s in [-1.0, 1.0] {
        join(&mut m, &sheet(&sector(r0 + t, r1 - t, 0.0, step, n), s * (w * 0.5 - 0.035), t));
        // corner angles and splice plates at both ends
        for (a, b) in [(r0 + t, r0 + 0.085), (r1 - 0.085, r1 - t)] {
            join(&mut m, &sheet(&sector(a, b, 0.0, step, n), s * (w * 0.5 - 0.022), t));
        }
        for (a, b) in [(0.0, 0.0115), (step - 0.0115, step)] {
            join(&mut m, &sheet(&sector(r0 + 0.09, r1 - 0.09, a, b, 1), s * (w * 0.5 - 0.021), t));
        }
    }
    for r in [r0 + t * 0.5, r1 - t * 0.5] {
        join(&mut m, &sheet(&sector(r - t * 0.5, r + t * 0.5, 0.0, step, n), 0.0, w));
    }
    let at = |r: f64, i: usize| { let a = step * i as f64 / n as f64; v3(r * a.cos(), r * a.sin(), 0.0) };
    for i in 0..n {
        for s in [-1.0, 1.0] {
            let z = DVec3::Z * s * (w * 0.5 - 0.015);
            for r in [r0 + 0.052, r1 - 0.052] {
                rivets(&mut m, at(r, i) + z, at(r, i + 1) + z, DVec3::Z * s, 0.11, 0.015);
            }
            let q = DVec3::Z * s * (w * 0.5 - 0.075);
            let inward = -at(1.0, i).lerp(at(1.0, i + 1), 0.5).normalize();
            rivets(&mut m, at(r0, i) + q, at(r0, i + 1) + q, inward, 0.11, 0.015);
        }
    }
    m
}

/// A joint plate on both faces of a girder, with its rivets.
fn gusset(o: &[DVec2], half: f64, lines: &[(DVec2, DVec2)], level: u32) -> PieceMesh {
    let mut m = PieceMesh::default();
    for s in [-1.0, 1.0] {
        join(&mut m, &sheet(o, s * half, 0.014));
        if level == 0 {
            for (a, b) in lines {
                let z = s * (half + 0.007);
                rivets(&mut m, a.extend(z), b.extend(z), DVec3::Z * s, 0.10, 0.015);
            }
        }
    }
    m
}

struct Wheels {
    /// Pins in pairs (-z, +z).
    pins: Vec<[Option<u32>; 2]>,
    pin_at: Vec<DVec3>,
}

/// Builds the wheel, its towers, cars and boarding decks.
pub fn ferris_wheel(s: &FerrisSpec) -> Result<(BuildingModel, FerrisFacts), BridgeError> {
    s.check()?;
    let mut m = BuildingModel::default();
    let mut facts = FerrisFacts {
        height: s.axle_height() + s.diameter * 0.5,
        diameter: s.diameter,
        axle_height: s.axle_height(),
        cars: s.cars,
        riders: s.cars * s.riders_per_car,
        ..FerrisFacts::default()
    };
    let axle = axle(&mut m, s);
    let w = wheels(&mut m, s, axle, &mut facts);
    let car = car_parts(&mut m, s);
    for (at, pin) in w.pin_at.iter().zip(&w.pins) {
        hang_car(&mut m, &car, *at, *pin);
    }
    towers(&mut m, s, axle);
    decks(&mut m, s);
    Ok((m, facts))
}

fn axle(m: &mut BuildingModel, s: &FerrisSpec) -> Option<u32> {
    let (h, r) = (s.axle_length * 0.5, s.axle_diameter * 0.5);
    let z = s.wheel_gap * 0.5;
    // hollow forging, thicker where the hubs are keyed on
    let bore = r * 0.48;
    let p = [v2(bore, -h + 1.2), v2(bore, -h), v2(r - 0.02, -h), v2(r, -h + 0.02), v2(r, -z - 0.75), v2(r * 1.05, -z - 0.7), v2(r * 1.05, -z + 0.7), v2(r, -z + 0.75), v2(r, z - 0.75), v2(r * 1.05, z - 0.7), v2(r * 1.05, z + 0.7), v2(r, z + 0.75), v2(r, h - 0.02), v2(r - 0.02, h), v2(bore, h), v2(bore, h - 1.2)];
    let g = placed(lathe(&p, DVec3::ZERO, 40), DMat3::from_rotation_x(FRAC_PI_2), v3(0.0, s.axle_height(), 0.0));
    once(m, g, Stuff::Steel, tint::IRON, true)
}

fn wheels(m: &mut BuildingModel, s: &FerrisSpec, axle: Option<u32>, facts: &mut FerrisFacts) -> Wheels {
    let n = s.cars;
    let step = TAU / n as f64;
    let c = v3(0.0, s.axle_height(), 0.0);
    let zw = s.wheel_gap * 0.5;
    let [depth, width] = s.crown;
    let r1 = s.diameter * 0.5 - TOOTH;
    let r0 = r1 - depth;
    let r_pin = (r0 + r1) * 0.5;
    let r_in = s.diameter * 0.5 - s.crown_depth; // middle of the inner chord, at a post
    let r_tie = r_pin - s.swing() - 0.25; // strut that clears the swinging cars
    let hub_r = s.hub_diameter * 0.5;
    let flange = hub_r * 0.15;
    let wi = Stuff::WroughtIron;
    let e = |a: f64, r: f64, z: f64| v3(r * a.cos(), r * a.sin(), z);

    let hub = part(m, levels(|l| hub_mesh(hub_r, s.axle_diameter * 0.525, n, flange, l), [160.0, 0.0]), Stuff::CastIron);
    let crown = part(m, levels(|l| crown_mesh(r0, r1, width, step, l), [110.0, 0.0]), wi);
    // drive teeth: cast blocks bolted on the crown, with round gaps for the pins of the chain
    let rack = {
        let mut g = sheet(&sector(r1, r1 + TOOTH * 0.25, 0.0, step, 6), 0.0, width * 0.8);
        for i in 0..s.teeth {
            let p = step / s.teeth as f64;
            let a = p * (i as f64 + 0.5);
            let q = |r: f64, k: f64| { let b = a + p * k; v2(r * b.cos(), r * b.sin()) };
            let (lo, hi) = (r1 + TOOTH * 0.2, r1 + TOOTH);
            join(&mut g, &sheet(&[q(lo, 0.38), q(lo, -0.38), q(lo + TOOTH * 0.35, -0.27), q(hi, -0.2), q(hi, 0.2), q(lo + TOOTH * 0.35, 0.27)].into_iter().rev().collect::<Vec<_>>(), 0.0, width * 0.8));
        }
        part_one(m, g, Stuff::CastIron)
    };
    let chord = part(m, levels(|l| laced(e(0.0, r_in, 0.0), e(step, r_in, 0.0), 0.36, 0.46, e(step * 0.5, 1.0, 0.0), l), [70.0, 0.0]), wi);
    let post = part(m, levels(|l| laced(e(0.0, r_in + 0.2, 0.0), e(0.0, r0 + 0.02, 0.0), 0.32, 0.36, DVec3::Y, l), [70.0, 0.0]), wi);
    let head = part(m, levels(|l| {
        let o = [v2(r0 - 0.5, -0.17), v2(r0 - 0.5, 0.17), v2(r0 + 0.1, 0.36), v2(r1 - 0.09, 0.36), v2(r1 - 0.09, -0.36), v2(r0 + 0.1, -0.36)];
        let o: Vec<DVec2> = o.into_iter().rev().collect();
        let pin = tube(&[v3(r_pin, 0.0, -width * 0.62), v3(r_pin, 0.0, width * 0.62)], 0.13, 14);
        let mut g = gusset(&o, width * 0.5 - 0.006, &[(v2(r0 - 0.46, -0.12), v2(r0, -0.17)), (v2(r0 - 0.46, 0.12), v2(r0, 0.17)), (v2(r0 + 0.12, -0.31), v2(r1 - 0.14, -0.31)), (v2(r0 + 0.12, 0.31), v2(r1 - 0.14, 0.31))], l);
        join(&mut g, &pin);
        g
    }, [90.0, 0.0]), wi);
    let foot = part(m, levels(|l| {
        let o = [v2(r_in - 0.43, -0.12), v2(r_in - 0.24, -0.34), v2(r_in + 0.22, -0.34), v2(r_in + 0.62, -0.17), v2(r_in + 0.62, 0.17), v2(r_in + 0.22, 0.34), v2(r_in - 0.24, 0.34), v2(r_in - 0.43, 0.12)];
        gusset(&o, 0.19, &[(v2(r_in + 0.26, -0.12), v2(r_in + 0.6, -0.12)), (v2(r_in + 0.26, 0.12), v2(r_in + 0.6, 0.12)), (v2(r_in - 0.2, -0.3), v2(r_in - 0.2, 0.3)), (v2(r_in + 0.18, -0.3), v2(r_in + 0.18, 0.3))], l)
    }, [90.0, 0.0]), wi);
    // crossed rods in each panel between two posts
    let cross = [(0.0, r0 - 0.5, step, r_in + 0.7, 0.045), (step, r0 - 0.5, 0.0, r_in + 0.7, -0.045)]
        .map(|(a, p, b, q, z)| part(m, levels(|l| tie_rod(e(a, p, z), e(b, q, z), 0.021, &[0.72], l), [40.0, 0.0]), wi));
    // spokes: one from the outer and one from the inner flange of the hub to every post
    let mut spokes = Vec::new();
    for zs in [(-1.0, 0.5), (1.0, -0.5)] {
        let from = e(step * zs.1, hub_r * 0.915, zs.0 * flange);
        let to = e(0.0, r_in - 0.34, zs.0 * 0.1);
        facts.rod_length = from.distance(to);
        spokes.push((part(m, levels(|l| tie_rod(from, to, s.rod_diameter * 0.5, &[0.14, 0.52], l), [60.0, 0.0]), wi), from, to));
    }
    // between the wheels: a strut at the inner crown and one just clear of the cars
    let l = zw - 0.2;
    let inner_strut = part(m, levels(|k| laced(v3(r_in, 0.0, -l), v3(r_in, 0.0, l), 0.3, 0.42, DVec3::X, k), [70.0, 0.0]), wi);
    let tie = part(m, levels(|k| {
        let mut g = laced(v3(r_tie, 0.0, -l), v3(r_tie, 0.0, l), 0.3, 0.42, DVec3::X, k);
        // curved brackets up to the posts
        let b = 1.1;
        let arc: Vec<DVec2> = (0..=6).map(|i| { let a = FRAC_PI_2 * i as f64 / 6.0; v2(b - b * a.sin(), b - b * a.cos()) }).collect();
        for zs in [-1.0, 1.0] {
            let mut o: Vec<DVec2> = vec![v2(0.0, 0.0)];
            o.extend(arc.iter().copied());
            // into the plane through the axle: x stays radial, y runs in from the post
            let t = DMat3::from_cols(DVec3::X, DVec3::Z * -zs, DVec3::Y * zs);
            for q in [-0.12, 0.12] {
                let mut h = sheet(&ccw(o.clone()), q, 0.016);
                h = placed(h, t, v3(r_tie + 0.2, 0.0, zs * l));
                join(&mut g, &h);
            }
        }
        g
    }, [70.0, 0.0]), wi);
    let mut sway = Vec::new();
    for zs in [-1.0, 1.0] {
        // across, between the two struts of one post pair, and round the inner crown
        sway.push(part(m, levels(|k| tie_rod(v3(r_tie - 0.25, 0.05 * zs, -l * zs), v3(r_in + 0.25, 0.05 * zs, l * zs), 0.02, &[0.7], k), [40.0, 0.0]), wi));
        sway.push(part(m, levels(|k| tie_rod(e(0.0, r_in + 0.04 * zs, -l * zs), e(step, r_in + 0.04 * zs, l * zs), 0.02, &[0.7], k), [40.0, 0.0]), wi));
    }
    let lamps = [-1.0, 1.0].map(|zs| {
        let mut g = PieceMesh::default();
        for (r, z) in [(r_pin, width * 0.5), (r_in, 0.2)] {
            for i in 0..LAMPS {
                let p = e(step * (i as f64 + 0.5) / LAMPS as f64, r, zs * (z + 0.03));
                join(&mut g, &lathe(&[v2(0.0, -0.035), v2(0.028, -0.018), v2(0.028, 0.018), v2(0.0, 0.035)], p, 6));
            }
        }
        part_one(m, g, Stuff::PaintedWood)
    });

    let mut out = Wheels { pins: vec![[None; 2]; n], pin_at: Vec::new() };
    let mut posts = [Vec::new(), Vec::new()];
    let mut feet = [Vec::new(), Vec::new()];
    // half a step round, so that the lowest cars stand evenly on the boarding decks
    let angle = |i: usize| step * (i as f64 + 0.5) - FRAC_PI_2;
    for (k, zs) in [-1.0, 1.0].into_iter().enumerate() {
        let o = c + DVec3::Z * zs * zw;
        let h = place(m, hub, o, DMat3::from_rotation_z(angle(0)), tint::IRON, true);
        touch(m, axle, Some(h), o, DVec3::Y, PI * s.axle_diameter * flange * 2.0);
        let mut crowns = Vec::new();
        let mut chords = Vec::new();
        for i in 0..n {
            let turn = DMat3::from_rotation_z(angle(i));
            let at = |p: DVec3| o + turn * p;
            let put = |m: &mut BuildingModel, p: Part, b: bool| Some(place(m, p, o, turn, tint::IRON, b));
            let g = put(m, crown, true);
            let t = put(m, rack, false);
            touch(m, g, t, at(e(step * 0.5, r1, 0.0)), turn * e(step * 0.5, 1.0, 0.0), 1.0);
            let ch = put(m, chord, true);
            let p = put(m, post, true);
            let hd = put(m, head, true);
            let ft = put(m, foot, true);
            touch(m, g, hd, at(e(0.0, r_pin, 0.0)), DVec3::Z, 0.05);
            touch(m, hd, p, at(e(0.0, r0 - 0.3, 0.0)), turn * DVec3::X, 0.05);
            touch(m, p, ft, at(e(0.0, r_in + 0.5, 0.0)), turn * DVec3::X, 0.05);
            touch(m, ft, ch, at(e(0.0, r_in, 0.0)), turn * DVec3::Y, 0.05);
            for (j, q) in cross.iter().enumerate() {
                let x = put(m, *q, false);
                let a = if j == 0 { e(0.0, r0 - 0.5, 0.0) } else { e(0.0, r_in + 0.7, 0.0) };
                touch(m, p, x, at(a), turn * DVec3::Y, 0.002);
            }
            for (q, from, to) in &spokes {
                // the forks of the second wheel mirror those of the first through its flanges
                let r = put(m, *q, true);
                touch(m, Some(h), r, at(*from), (turn * (*to - *from)).normalize(), 0.004);
                touch(m, r, ft, at(*to), (turn * (*to - *from)).normalize(), 0.004);
                facts.rods += 1;
            }
            let b = Some(place(m, lamps[k], o, turn, tint::CAR, false));
            touch(m, g, b, at(e(step * 0.5, r_pin, zs * width * 0.5)), DVec3::Z * zs, 0.01);
            facts.lamps += 2 * LAMPS;
            crowns.push(g);
            chords.push(ch);
            posts[k].push(p);
            feet[k].push(ft);
            out.pins[i][k] = hd;
        }
        for i in 0..n {
            let j = (i + 1) % n;
            touch(m, crowns[i], out.pins[j][k], o + e(angle(j), r_pin, 0.0), e(angle(j) + FRAC_PI_2, 1.0, 0.0), 0.05);
            touch(m, chords[i], feet[k][j], o + e(angle(j), r_in, 0.0), e(angle(j) + FRAC_PI_2, 1.0, 0.0), 0.05);
        }
    }
    for i in 0..n {
        let turn = DMat3::from_rotation_z(angle(i));
        out.pin_at.push(c + turn * v3(r_pin, 0.0, 0.0));
        let a = Some(place(m, inner_strut, c, turn, tint::IRON, true));
        let b = Some(place(m, tie, c, turn, tint::IRON, true));
        for (k, zs) in [-1.0, 1.0].into_iter().enumerate() {
            touch(m, feet[k][i], a, c + turn * v3(r_in, 0.0, zs * l), DVec3::Z * -zs, 0.05);
            touch(m, posts[k][i], b, c + turn * v3(r_tie, 0.0, zs * l), DVec3::Z * -zs, 0.05);
        }
        for (j, q) in sway.iter().enumerate() {
            let x = Some(place(m, *q, c, turn, tint::IRON, false));
            let zs = if j < 2 { -1.0 } else { 1.0 };
            let r = if j % 2 == 0 { r_tie - 0.25 } else { r_in };
            touch(m, if j % 2 == 0 { b } else { a }, x, c + turn * v3(r, 0.0, -l * zs), DVec3::Z, 0.002);
        }
    }
    out
}

/// Adds a member that already stands where it belongs, with its detail levels.
fn upright(m: &mut BuildingModel, lods: Vec<PieceLod>, stuff: Stuff) -> Option<u32> {
    let p = part(m, lods, stuff);
    Some(place(m, p, DVec3::ZERO, DMat3::IDENTITY, tint::IRON, true))
}

fn ccw(mut o: Vec<DVec2>) -> Vec<DVec2> {
    let area: f64 = (0..o.len()).map(|i| o[i].perp_dot(o[(i + 1) % o.len()])).sum();
    if area < 0.0 {
        o.reverse();
    }
    o
}

// ---------------------------------------------------------------------------------------------
// Cars
// ---------------------------------------------------------------------------------------------

/// Shapes of one car in a frame with the pin at the origin, hanging down -y, its length along z.
struct CarParts {
    /// Underframe, floor and lower walls, window frames, roof, hangers, chairs, window guards,
    /// blinds.
    body: [(Part, f32); 8],
    pane: Part,
    end_pane: Part,
    size: [f64; 3],
}

/// Large windows on each side.
const WINDOWS: usize = 5;
/// From the floor to the glass.
const SILL: f64 = 0.62;

fn car_parts(m: &mut BuildingModel, s: &FerrisSpec) -> CarParts {
    let [l, w, h] = s.car;
    let (hl, hw) = (l * 0.5, w * 0.5);
    let eaves = -EAVES;
    let floor = eaves - h;
    let head = eaves - 0.24;
    let both = [-1.0, 1.0];
    let box_ = |a: DVec3, b: DVec3, r: f64| soft_box(a.min(b), a.max(b), r);
    // underframe: sides and ends slope in towards the keel
    let mut keel = sheet(&ccw(vec![v2(-hw, 0.0), v2(-hw, -0.14), v2(-hw * 0.5, -KEEL), v2(hw * 0.5, -KEEL), v2(hw, -0.14), v2(hw, 0.0)]), 0.0, l);
    for v in &mut keel.vertices {
        let d = (-f64::from(v.pos[1]) - 0.14).max(0.0) / (KEEL - 0.14);
        v.pos[2] *= (1.0 - 0.16 * d) as f32;
        v.pos[1] += (floor - 0.1) as f32;
    }
    // floor with a moulded edge, low panelled walls
    let mut base = box_(v3(-hw - 0.05, floor - 0.1, -hl), v3(hw + 0.05, floor, hl), 0.02);
    let bay = l / WINDOWS as f64;
    let door = 0.5;
    for x in both {
        let o = x * (hw - 0.04);
        join(&mut base, &box_(v3(o - 0.025, floor, -hl + 0.02), v3(o + 0.025, floor + SILL, hl - 0.02), 0.0));
        for i in 0..WINDOWS {
            let z = -hl + bay * (i as f64 + 0.5);
            join(&mut base, &box_(v3(x * (hw - 0.02), floor + 0.12, z - bay * 0.5 + 0.14), v3(x * (hw - 0.002), floor + SILL - 0.1, z + bay * 0.5 - 0.14), 0.008));
        }
        for z in both {
            // end walls leave the doorway open in the middle
            let e = z * (hl - 0.04);
            join(&mut base, &box_(v3(x * door, floor, e - 0.025), v3(x * (hw - 0.03), floor + SILL, e + 0.025), 0.0));
        }
    }
    // posts, sill and head rails, the doors with their upper lights
    let mut frame = PieceMesh::default();
    for x in both {
        let o = x * (hw - 0.04);
        join(&mut frame, &box_(v3(o - 0.055, floor + SILL, -hl), v3(o + 0.055, floor + SILL + 0.06, hl), 0.012));
        join(&mut frame, &box_(v3(o - 0.05, head, -hl), v3(o + 0.05, eaves, hl), 0.01));
        for i in 0..=WINDOWS {
            let z = (-hl + bay * i as f64).clamp(-hl + 0.05, hl - 0.05);
            join(&mut frame, &box_(v3(o - 0.05, floor, z - 0.05), v3(o + 0.05, head, z + 0.05), 0.008));
        }
        for z in both {
            let e = z * (hl - 0.04);
            join(&mut frame, &box_(v3(x * door, floor, e - 0.05), v3(x * (door + 0.09), head, e + 0.05), 0.008));
            join(&mut frame, &box_(v3(x * door, floor + SILL, e - 0.05), v3(x * hw, floor + SILL + 0.06, e + 0.05), 0.01));
        }
    }
    for z in both {
        let e = z * (hl - 0.04);
        join(&mut frame, &box_(v3(-hw, head, e - 0.05), v3(hw, eaves, e + 0.05), 0.01));
        // door leaf: stiles, rails and a lower panel
        for x in both {
            join(&mut frame, &box_(v3(x * (door - 0.1), floor + 0.02, e - 0.022), v3(x * door, floor + 2.05, e + 0.022), 0.004));
        }
        for (a, b) in [(0.02, 0.2), (0.85, 0.97), (1.95, 2.05)] {
            join(&mut frame, &box_(v3(-door + 0.1, floor + a, e - 0.022), v3(door - 0.1, floor + b, e + 0.022), 0.004));
        }
        join(&mut frame, &box_(v3(-door + 0.1, floor + 0.2, e - 0.01), v3(door - 0.1, floor + 0.85, e + 0.01), 0.0));
        join(&mut frame, &box_(v3(-door, floor + 2.05, e - 0.05), v3(door, floor + 2.14, e + 0.05), 0.006));
    }
    // roof: low slopes up to a flat top between the hangers
    let ov = 0.14;
    let roof = sheet(&ccw(vec![v2(-hw - ov, eaves), v2(hw + ov, eaves), v2(hw + ov, eaves + 0.05), v2(hw * 0.42, -0.2), v2(-hw * 0.42, -0.2), v2(-hw - ov, eaves + 0.05)]), 0.0, l + 0.1);
    // iron at each end: straps from the pin to the four corners of the end frame
    let mut iron = PieceMesh::default();
    for z in both {
        let e = z * (hl + 0.02);
        join(&mut iron, &tube(&[v3(0.0, 0.0, e - z * 0.12), v3(0.0, 0.0, e + z * 0.2)], 3.25 * INCH, 14));
        join(&mut iron, &tube(&[v3(0.0, 0.0, e - z * 0.1), v3(0.0, 0.0, e + z * 0.05)], 0.17, 14));
        for x in both {
            join(&mut iron, &member(v3(0.0, 0.0, e), v3(x * (hw - 0.1), eaves - 0.1, e), 0.03, 0.12, DVec3::Y));
            join(&mut iron, &member(v3(x * (hw - 0.05), eaves, e), v3(x * (hw - 0.05), floor - 0.1, e), 0.03, 0.09, DVec3::X));
        }
    }
    let chairs = part(m, levels(|k| chairs(s.chairs, l, w, floor, k), [120.0, 0.0]), Stuff::Steel);
    // upright bars before the lower half of the glass, and blinds half drawn
    let mut guard = PieceMesh::default();
    let mut blinds = PieceMesh::default();
    let glass = head - (floor + SILL + 0.06);
    let mid = floor + SILL + 0.06 + glass * 0.6;
    for x in both {
        let o = x * (hw - 0.13);
        join(&mut guard, &tube(&[v3(o, mid, -hl + 0.1), v3(o, mid, hl - 0.1)], 0.012, 5));
        let k = (l / 0.13) as usize;
        for i in 0..k {
            let z = -hl + 0.12 + (l - 0.24) * (i as f64 + 0.5) / k as f64;
            join(&mut guard, &tube(&[v3(o, floor + SILL + 0.05, z), v3(o, mid, z)], 0.007, 4));
        }
        for i in 0..WINDOWS {
            let z = -hl + bay * (i as f64 + 0.5);
            let drop = 0.22 + 0.13 * ((i * 7 + 3) % 5) as f64 / 4.0;
            let p = x * (hw - 0.1);
            join(&mut blinds, &box_(v3(p - 0.003, head - glass * drop, z - bay * 0.5 + 0.08), v3(p + 0.003, head, z + bay * 0.5 - 0.08), 0.0));
        }
    }
    let keel = part_one(m, keel, Stuff::PaintedWood);
    let base = part_one(m, base, Stuff::PaintedWood);
    let frame = part_one(m, frame, Stuff::PaintedWood);
    let roof = part_one(m, roof, Stuff::PaintedWood);
    let iron = part_one(m, iron, Stuff::WroughtIron);
    let guard = part_one(m, guard, Stuff::Steel);
    let blinds = part_one(m, blinds, Stuff::Cloth);
    let (ph, pw) = (glass, bay - 0.1);
    let pane = part_one(m, box_(v3(-0.003, 0.0, -pw * 0.5), v3(0.003, ph, pw * 0.5), 0.0), Stuff::Glass);
    let ew = hw - door - 0.18;
    let end_pane = part_one(m, box_(v3(-ew * 0.5, 0.0, -0.003), v3(ew * 0.5, ph, 0.003), 0.0), Stuff::Glass);
    CarParts {
        body: [(keel, tint::CAR_DARK), (base, tint::CAR), (frame, tint::CAR), (roof, tint::CAR_DARK), (iron, tint::IRON), (chairs, tint::PLAIN), (guard, tint::PLAIN), (blinds, 2.0)],
        pane,
        end_pane,
        size: s.car,
    }
}

/// Swivel chairs of twisted wire: a stem on a foot, a round seat, a hoop back.
fn chairs(n: usize, l: f64, w: f64, floor: f64, level: u32) -> PieceMesh {
    let mut one = lathe(&[v2(0.15, 0.0), v2(0.14, 0.02), v2(0.025, 0.04), v2(0.022, 0.42), v2(0.19, 0.43), v2(0.20, 0.45), v2(0.0, 0.46)], DVec3::ZERO, if level == 0 { 12 } else { 5 });
    let hoop: Vec<DVec3> = (0..=8).map(|i| { let a = PI * i as f64 / 8.0; v3(-0.17 * a.cos(), 0.46 + 0.4 * a.sin(), -0.13 - 0.05 * a.sin()) }).collect();
    if level == 0 {
        join(&mut one, &tube(&hoop, 0.01, 5));
        for i in 2..=6 {
            join(&mut one, &tube(&[v3(hoop[i].x * 0.5, 0.45, -0.13), hoop[i]], 0.006, 4));
        }
    } else {
        join(&mut one, &soft_box(v3(-0.16, 0.6, -0.18), v3(0.16, 0.84, -0.16), 0.0));
    }
    let mut m = PieceMesh::default();
    // two rows along each side, facing out
    let row = n.div_ceil(4).max(1);
    for i in 0..n {
        let (r, k) = (i / row, i % row);
        let side = if r % 2 == 0 { -1.0 } else { 1.0 };
        let x = side * (w * 0.5 - if r < 2 { 0.55 } else { 1.2 });
        let z = -l * 0.5 + 0.8 + (l - 1.6) * (k as f64 + 0.5) / row as f64;
        let turn = DMat3::from_rotation_y(side * FRAC_PI_2 + 0.5 * (crate::iron_glass::chance(i as u32) - 0.5));
        join(&mut m, &placed(one.clone(), turn, v3(x, floor, z)));
    }
    m
}

fn hang_car(m: &mut BuildingModel, car: &CarParts, at: DVec3, pins: [Option<u32>; 2]) {
    let [l, w, h] = car.size;
    let (hl, hw) = (l * 0.5, w * 0.5);
    let floor = -EAVES - h;
    let ids = car.body.map(|(p, t)| Some(place(m, p, at, DMat3::IDENTITY, t, false)));
    let [keel, base, frame, roof, iron, chairs, guard, blinds] = ids;
    for (k, zs) in [-1.0, 1.0].into_iter().enumerate() {
        touch(m, pins[k], iron, at + v3(0.0, 0.0, zs * (hl + 0.15)), DVec3::Y, 0.02);
    }
    touch(m, iron, frame, at + v3(hw - 0.1, -EAVES - 0.1, hl), DVec3::Y, 0.02);
    touch(m, frame, roof, at + v3(hw - 0.04, -EAVES, 0.0), DVec3::Y, 1.0);
    touch(m, frame, base, at + v3(hw - 0.04, floor + SILL, 0.0), -DVec3::Y, 1.0);
    touch(m, base, keel, at + v3(0.0, floor - 0.1, 0.0), -DVec3::Y, 8.0);
    touch(m, base, chairs, at + v3(hw - 0.55, floor, 0.0), DVec3::Y, 0.5);
    touch(m, base, guard, at + v3(hw - 0.1, floor + SILL, 0.0), DVec3::Y, 0.01);
    touch(m, frame, blinds, at + v3(hw - 0.1, -EAVES - 0.24, 0.0), -DVec3::Y, 0.05);
    let bay = l / WINDOWS as f64;
    let y = floor + SILL + 0.06;
    for x in [-1.0, 1.0] {
        for i in 0..WINDOWS {
            let p = at + v3(x * (hw - 0.04), y, -hl + bay * (i as f64 + 0.5));
            let g = Some(place(m, car.pane, p, DMat3::IDENTITY, 0.0, false));
            touch(m, frame, g, p, DVec3::Y, 0.01);
        }
        for z in [-1.0, 1.0] {
            let p = at + v3(x * (0.5 + 0.09 + (hw - 0.68) * 0.5), y, z * (hl - 0.04));
            let g = Some(place(m, car.end_pane, p, DMat3::IDENTITY, 0.0, false));
            touch(m, frame, g, p, DVec3::Y, 0.01);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Towers and boarding decks
// ---------------------------------------------------------------------------------------------

/// Plate girder with an arched lower edge between two points at the level of its ends.
fn arched_girder(len: f64, top: f64, spring: f64, crown: f64, level: u32) -> PieceMesh {
    let h = len * 0.5;
    let n = if level == 0 { 24 } else { 8 };
    let under = |x: f64| spring + (crown - spring) * (1.0 - (x / h).powi(2)).max(0.0).sqrt();
    let xs: Vec<f64> = (0..=n).map(|i| -h * (PI * i as f64 / n as f64).cos()).collect();
    let mut o: Vec<DVec2> = xs.iter().map(|&x| v2(x, under(x))).collect();
    o.extend([v2(h, top), v2(-h, top)]);
    let mut m = sheet(&ccw(o), 0.0, 0.016);
    join(&mut m, &soft_box(v3(-h, top - 0.02, -0.17), v3(h, top + 0.02, 0.17), 0.0));
    for w in xs.windows(2) {
        join(&mut m, &member(v3(w[0], under(w[0]), 0.0), v3(w[1], under(w[1]), 0.0), 0.34, 0.03, DVec3::Y));
    }
    if level == 0 {
        let k = (len / 1.25).round().max(2.0) as usize;
        for i in 1..k {
            let x = -h + len * i as f64 / k as f64;
            for s in [-1.0, 1.0] {
                join(&mut m, &member(v3(x, under(x), s * 0.07), v3(x, top, s * 0.07), 0.12, 0.015, DVec3::X));
                rivets(&mut m, v3(x + 0.05, under(x) + 0.05, s * 0.008), v3(x + 0.05, top - 0.1, s * 0.008), DVec3::Z * s, 0.13, 0.015);
            }
        }
        for s in [-1.0, 1.0] {
            rivets(&mut m, v3(-h, top - 0.08, s * 0.008), v3(h, top - 0.08, s * 0.008), DVec3::Z * s, 0.13, 0.015);
        }
    }
    m
}

fn towers(m: &mut BuildingModel, s: &FerrisSpec, axle: Option<u32>) {
    let c = v3(0.0, s.axle_height(), 0.0);
    let r = s.axle_diameter * 0.5;
    let top = c.y - r - 0.75;
    let zi = s.wheel_gap * 0.5 + s.crown[1] * 0.5 + 0.68;
    let zo = s.axle_length * 0.5;
    let wi = Stuff::WroughtIron;
    let low = v3(0.0, 0.55, 0.0);
    for zs in [-1.0, 1.0] {
        let zb = zs * (zi + zo) * 0.5;
        // pillow block with its cap, on a plated head
        let half = (zo - zi) * 0.5;
        let head = once(m, soft_box(v3(-1.25, top - 0.55, zb - half - 0.3), v3(1.25, top, zb + half + 0.3), 0.02), wi, tint::IRON, true);
        let mut b = soft_box(v3(-1.1, top, zb - half * 0.75), v3(1.1, top + 0.14, zb + half * 0.75), 0.03);
        let arc = |r: f64, a0: f64, a1: f64| (0..=12).map(move |i| { let a = a0 + (a1 - a0) * i as f64 / 12.0; v2(r * a.cos(), r * a.sin()) });
        let mut o: Vec<DVec2> = arc(r, PI, TAU).collect();
        o.extend([v2(r + 0.32, 0.0), v2(r + 0.45, top + 0.1 - c.y), v2(-r - 0.45, top + 0.1 - c.y), v2(-r - 0.32, 0.0)]);
        join(&mut b, &shifted(sheet(&ccw(o), 0.0, half * 1.3), v3(0.0, c.y, zb)));
        let mut cap: Vec<DVec2> = arc(r, 0.0, PI).collect();
        cap.extend(arc(r + 0.16, PI, 0.0));
        join(&mut b, &shifted(sheet(&ccw(cap), 0.0, half * 1.2), v3(0.0, c.y, zb)));
        for x in [-1.0, 1.0] {
            join(&mut b, &soft_box(v3(x * (r + 0.2) - 0.14, c.y, zb - half * 0.6), v3(x * (r + 0.2) + 0.14, c.y + 0.12, zb + half * 0.6), 0.02));
            for z in [-1.0, 1.0] {
                let p = v3(x * (r + 0.22), c.y + 0.1, zb + z * half * 0.35);
                join(&mut b, &tube(&[p, p + DVec3::Y * 0.1], 0.07, 6));
            }
        }
        let bearing = once(m, b, Stuff::CastIron, tint::IRON, true);
        touch(m, axle, bearing, v3(0.0, c.y - r, zb), -DVec3::Y, 1.2);
        touch(m, bearing, head, v3(0.0, top, zb), -DVec3::Y, 2.0);
        // legs: the inner pair stands upright beside the wheel, the outer pair leans in
        let mut legs = Vec::new();
        for x in [-1.0, 1.0] {
            for (zf, zh) in [(zi, zi), (zi + s.tower_foot[0], zo)] {
                let foot = v3(x * s.tower_foot[1] * 0.5, 0.0, zs * zf) + low;
                let hd = v3(x * 0.9, top - 0.5, zs * zh);
                let leg = upright(m, levels(|l| laced(foot, hd, 0.62, 0.72, DVec3::X, l), [120.0, 0.0]), wi);
                let shoe = once(m, soft_box(foot + v3(-0.75, -0.13, -0.75), foot + v3(0.75, 0.05, 0.75), 0.02), Stuff::CastIron, tint::IRON, true);
                let pier = once(m, soft_box(foot + v3(-1.5, -3.0, -1.5), foot + v3(1.5, -0.13, 1.5), 0.05), Stuff::Granite, tint::PLAIN, true);
                touch(m, pier, shoe, foot - DVec3::Y * 0.13, DVec3::Y, 2.0);
                touch(m, shoe, leg, foot, DVec3::Y, 0.4);
                touch(m, leg, head, hd, DVec3::Y, 0.4);
                legs.push((leg, foot, hd));
            }
        }
        // five panels: laced struts on all four faces, crossed rods in every field
        let faces = [(0, 2), (1, 3), (0, 1), (2, 3)];
        let panels = 5;
        for (a, b) in faces {
            for l in 0..panels {
                let at = |k: usize, l: usize| legs[k].1.lerp(legs[k].2, l as f64 / panels as f64);
                if l > 0 {
                    let (p, q) = (at(a, l), at(b, l));
                    let t = upright(m, levels(|k| laced(p, q, 0.28, 0.4, DVec3::Y, k), [70.0, 0.0]), wi);
                    touch(m, legs[a].0, t, p, (q - p).normalize(), 0.08);
                    touch(m, legs[b].0, t, q, (p - q).normalize(), 0.08);
                }
                // the arched girder braces the lowest panel
                for (i, j) in [(a, b), (b, a)].into_iter().filter(|_| l > 0) {
                    let p = at(i, l);
                    let q = at(j, l + 1);
                    let g = levels(|k| tie_rod(p, q, 0.024, &[0.3], k), [30.0, 0.0]);
                    let x = upright(m, g, wi);
                    touch(m, legs[i].0, x, p, DVec3::Y, 0.004);
                    touch(m, legs[j].0, x, q, DVec3::Y, 0.004);
                }
            }
            // arched plate girder over the foot, high enough to walk under
            let y = 6.2f64.min(top * 0.2);
            let on = |k: usize| { let (f, h) = (legs[k].1, legs[k].2); f.lerp(h, (y - f.y) / (h.y - f.y)) };
            let (p, q) = (on(a), on(b));
            let (p, q) = (v3(p.x, 0.0, p.z), v3(q.x, 0.0, q.z));
            let len = p.distance(q) - 0.3;
            let yaw = -(q.z - p.z).atan2(q.x - p.x);
            let g = part(m, levels(|l| arched_girder(len, y, y * 0.42, y * 0.76, l), [110.0, 0.0]), wi);
            let g = Some(place(m, g, (p + q) * 0.5, DMat3::from_rotation_y(yaw), tint::IRON, true));
            for (k, e) in [(a, p), (b, q)] {
                touch(m, legs[k].0, g, e + DVec3::Y * (y - 0.3), DVec3::X, 0.05);
            }
        }
    }
}

/// Timber decks on both sides of the lowest cars, each at the height of its car's floor.
fn decks(m: &mut BuildingModel, s: &FerrisSpec) {
    let n = s.decks & !1;
    let step = TAU / s.cars as f64;
    let r_pin = s.diameter * 0.5 - TOOTH - s.crown[0] * 0.5;
    let half = s.car[1] * 0.5 - 0.1;
    let (z0, z1) = (s.car[0] * 0.5 + 0.12, s.wheel_gap * 0.5 + 4.6);
    for i in 0..n {
        let a = step * (i as f64 - (n as f64 - 1.0) * 0.5);
        let x = r_pin * a.sin();
        let y = s.axle_height() - r_pin * a.cos() - EAVES - s.car[2] - 0.03;
        for zs in [-1.0, 1.0] {
            let zz = |a: f64, b: f64| (a * zs).min(b * zs)..(a * zs).max(b * zs);
            let slab = |x0: f64, x1: f64, y0: f64, y1: f64, z: std::ops::Range<f64>| soft_box(v3(x0, y0, z.start), v3(x1, y1, z.end), 0.008);
            let boards = once(m, slab(x - half, x + half, y - 0.05, y, zz(z0, z1)), Stuff::Timber, tint::PLAIN, true);
            let mut frame = PieceMesh::default();
            for k in 0..6 {
                let q = x - half + 0.06 + (2.0 * half - 0.12) * k as f64 / 5.0;
                join(&mut frame, &slab(q - 0.05, q + 0.05, y - 0.25, y - 0.05, zz(z0 + 0.02, z1 - 0.02)));
            }
            let rows = [z0 + 0.9, (z0 + z1) * 0.5 + 0.4, z1 - 0.2];
            for z in rows {
                join(&mut frame, &slab(x - half, x + half, y - 0.45, y - 0.25, zz(z - 0.1, z + 0.1)));
            }
            let frame = once(m, frame, Stuff::Timber, tint::PLAIN, true);
            touch(m, frame, boards, v3(x, y - 0.05, zs * (z0 + z1) * 0.5), DVec3::Y, 2.0);
            for z in rows {
                for q in [-1.0, 1.0] {
                    let p = x + q * (half - 0.12);
                    let post = once(m, slab(p - 0.1, p + 0.1, -0.6, y - 0.45, zz(z - 0.1, z + 0.1)), Stuff::Timber, tint::PLAIN, true);
                    touch(m, post, frame, v3(p, y - 0.45, zs * z), DVec3::Y, 0.04);
                }
                if y > 2.2 {
                    for q in [-1.0, 1.0] {
                        let g = member(v3(x - q * (half - 0.12), 0.3, zs * (z + 0.12)), v3(x + q * (half - 0.12), y - 0.5, zs * (z + 0.12)), 0.05, 0.16, DVec3::Y);
                        let g = once(m, g, Stuff::Timber, tint::PLAIN, false);
                        touch(m, frame, g, v3(x + q * (half - 0.12), y - 0.5, zs * z), DVec3::Y, 0.02);
                    }
                }
            }
            let rail = z0 + 1.0;
            for q in [-1.0, 1.0] {
                railing(m, v3(x + q * (half - 0.05), y, zs * rail), v3(x + q * (half - 0.05), y, zs * z1), 1.0);
            }
            let fw = 1.6;
            flight(m, v3(x + zs * fw * 0.5, 0.0, zs * z1), -zs * FRAC_PI_2, fw, y * 1.55, y);
            for q in [-1.0, 1.0] {
                railing(m, v3(x + q * (half - 0.05), y, zs * z1), v3(x + q * (fw * 0.5 + 0.05), y, zs * z1), 1.0);
            }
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
        assert!(lo.y < 0.0 && lo.y > -3.5);
        assert!(m.pieces.len() < 40_000);
        // rods 80 ft long (ours come out at 76.6 ft with crowns 40 ft apart), 1,540 lamps on the wheel (ours: 1,440 on the four girders)
        near("rod", f.rod_length, 80.0 * FT, 0.05);
        assert_eq!(f.rods, 144);
        near("lamps", f.lamps as f64, 1540.0, 0.08);
    }

    #[test]
    fn ferris_wheels_of_other_sizes_build_and_repeat() {
        let base = FerrisSpec::default();
        for k in [0.6, 1.4] {
            let s = FerrisSpec {
                diameter: base.diameter * k,
                // the cars keep their size, so there are fewer or more of them
                height: base.diameter * k + 14.0 * FT,
                cars: (36.0 * k) as usize,
                hub_diameter: base.hub_diameter * k,
                tower_foot: base.tower_foot.map(|x| x * k),
                ..base.clone()
            };
            if let Err(e) = ferris_wheel(&s) {
                panic!("size {k}: {e}");
            }
        }
        let (a, _) = ferris_wheel(&base).unwrap();
        let (b, _) = ferris_wheel(&base).unwrap();
        assert_eq!(a.pieces, b.pieces);
    }
}
