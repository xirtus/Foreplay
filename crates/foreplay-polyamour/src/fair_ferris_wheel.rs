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

use crate::building_model::{BuildingModel, Storey, Stuff};
use crate::building_pieces::{PieceLod, PieceMesh};
use crate::building_trim::{join, lathe, plate, shifted, soft_box, tube};
use crate::fair_pieces::seal;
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
        within(
            "car length",
            self.car[0],
            1.5,
            self.wheel_gap - self.crown[1] - 0.1,
        )?;
        within(
            "car width",
            self.car[1],
            1.0,
            self.diameter * PI / self.cars as f64 - 0.3,
        )?;
        within("car height", self.car[2], 1.0, 6.0)?;
        within(
            "height",
            self.height,
            self.diameter + self.car[2] + KEEL + EAVES - 0.5,
            self.diameter * 2.0,
        )?;
        within(
            "crown depth",
            self.crown_depth,
            self.swing() + self.crown[0] + 1.2,
            self.diameter * 0.35,
        )?;
        within(
            "hub",
            self.hub_diameter,
            self.axle_diameter * 2.0,
            self.diameter - self.crown_depth * 2.0 - 3.0,
        )?;
        within(
            "axle",
            self.axle_length,
            self.wheel_gap + 3.0,
            self.wheel_gap * 4.0,
        )?;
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
        v2(w, floor)
            .length()
            .max(v2(w * 0.55, floor + KEEL).length())
            + 0.15
    }
}

/// Outline of a piece of a ring between two radii and two angles, counter-clockwise.
fn sector(r0: f64, r1: f64, a0: f64, a1: f64, n: usize) -> Vec<DVec2> {
    let at = |r: f64, i: usize| {
        let a = a0 + (a1 - a0) * i as f64 / n as f64;
        v2(r * a.cos(), r * a.sin())
    };
    (0..=n)
        .rev()
        .map(|i| at(r0, i))
        .chain((0..=n).map(|i| at(r1, i)))
        .collect()
}

/// `plate` with sharp edges, lying in XY with its middle at `z`.
fn sheet(o: &[DVec2], z: f64, t: f64) -> PieceMesh {
    plate(o, z - t * 0.5, z + t * 0.5, 0.0)
}

/// Tension rod with sleeve nuts and a forked end at `a`.
fn tie_rod(a: DVec3, b: DVec3, r: f64, nuts: &[f64], level: u32) -> PieceMesh {
    let sides = if level == 0 { 10 } else { 4 };
    let mut m = tube(&[a, b], r, sides);
    let d = (b - a).normalize_or(DVec3::X);
    for &t in nuts {
        let p = a.lerp(b, t);
        join(
            &mut m,
            &tube(
                &[p - d * r * 7.0, p + d * r * 7.0],
                r * 1.75,
                if level == 0 { 6 } else { 4 },
            ),
        );
    }
    if level == 0 {
        for (p, s) in [(a, 1.0), (b, -1.0)] {
            join(
                &mut m,
                &member(
                    p - d * s * r * 2.0,
                    p + d * s * r * 8.0,
                    r * 4.4,
                    r * 3.0,
                    DVec3::Z.cross(d),
                ),
            );
        }
    }
    m
}

/// One length of a spoke: a fork at the ends that are pinned, half in a sleeve nut at the others.
fn spoke_bar(a: DVec3, b: DVec3, r: f64, fork: [bool; 2], level: u32) -> PieceMesh {
    let d = (b - a).normalize_or(DVec3::X);
    let mut m = tube(&[a, b], r, if level == 0 { 10 } else { 4 });
    if !fork[1] {
        join(
            &mut m,
            &tube(
                &[b - d * r * 7.0, b + d * r * 7.0],
                r * 1.75,
                if level == 0 { 6 } else { 4 },
            ),
        );
    }
    if level == 0 {
        for (p, s, _) in [(a, 1.0, fork[0]), (b, -1.0, fork[1])]
            .into_iter()
            .filter(|f| f.2)
        {
            join(
                &mut m,
                &member(
                    p - d * s * r * 2.0,
                    p + d * s * r * 8.0,
                    r * 4.4,
                    r * 3.0,
                    DVec3::Z.cross(d),
                ),
            );
        }
    }
    m
}

/// The cast hub in the XY plane: two drilled flanges, spokes between them and the boss.
fn hub_mesh(r: f64, bore: f64, holes: usize, flange: f64, level: u32) -> PieceMesh {
    let turn = DMat3::from_rotation_x(FRAC_PI_2);
    let round = |p: &[DVec2]| {
        placed(
            lathe(p, DVec3::ZERO, if level == 0 { 48 } else { 20 }),
            turn,
            DVec3::ZERO,
        )
    };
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
                    let (c, e, t) = (
                        v2(a.cos(), a.sin()) * rh,
                        v2(a.cos(), a.sin()),
                        v2(-a.sin(), a.cos()),
                    );
                    (0..=6)
                        .map(|k| {
                            let b = PI * k as f64 / 6.0;
                            c + e * hole * -b.cos() * side + t * hole * b.sin() * side
                        })
                        .collect()
                };
                let mut o: Vec<DVec2> = vec![v2(a0.cos(), a0.sin()) * ring];
                o.extend(bite(a0, 1.0));
                o.extend((0..=3).map(|k| {
                    let a = a0 + (a1 - a0) * k as f64 / 3.0;
                    v2(a.cos(), a.sin()) * r
                }));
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
        join(
            &mut m,
            &round(&[v2(c0, lo), v2(c1, lo), v2(c1, hi), v2(c0, hi), v2(c0, lo)]),
        );
        if level == 0 {
            for i in 0..32 {
                let a = TAU * (i as f64 + 0.5) / 32.0;
                let p =
                    v3(a.cos(), a.sin(), 0.0) * (c0 + c1) * 0.5 + DVec3::Z * (z + s * r * 0.045);
                join(&mut m, &tube(&[p, p + DVec3::Z * s * 0.04], 0.03, 6));
            }
        }
    }
    let boss = bore * 1.5;
    let half = flange + r * 0.12;
    join(
        &mut m,
        &round(&[
            v2(bore, -half),
            v2(boss, -half),
            v2(boss * 1.06, -half * 0.8),
            v2(boss * 1.06, half * 0.8),
            v2(boss, half),
            v2(bore, half),
        ]),
    );
    let ribs = if level == 0 { 32 } else { 12 };
    for i in 0..ribs {
        let a = TAU * i as f64 / ribs as f64;
        let e = v3(a.cos(), a.sin(), 0.0);
        join(
            &mut m,
            &member(
                e * boss,
                e * r * 0.6,
                2.0 * flange * 0.92,
                r * 0.028,
                v3(-a.sin(), a.cos(), 0.0),
            ),
        );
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
        join(
            &mut m,
            &sheet(
                &sector(r0 + t, r1 - t, 0.0, step, n),
                s * (w * 0.5 - 0.035),
                t,
            ),
        );
        // corner angles and splice plates at both ends
        for (a, b) in [(r0 + t, r0 + 0.085), (r1 - 0.085, r1 - t)] {
            join(
                &mut m,
                &sheet(&sector(a, b, 0.0, step, n), s * (w * 0.5 - 0.022), t),
            );
        }
        for (a, b) in [(0.0, 0.0115), (step - 0.0115, step)] {
            join(
                &mut m,
                &sheet(
                    &sector(r0 + 0.09, r1 - 0.09, a, b, 1),
                    s * (w * 0.5 - 0.021),
                    t,
                ),
            );
        }
    }
    for r in [r0 + t * 0.5, r1 - t * 0.5] {
        join(
            &mut m,
            &sheet(&sector(r - t * 0.5, r + t * 0.5, 0.0, step, n), 0.0, w),
        );
    }
    let at = |r: f64, i: usize| {
        let a = step * i as f64 / n as f64;
        v3(r * a.cos(), r * a.sin(), 0.0)
    };
    for i in 0..n {
        for s in [-1.0, 1.0] {
            let z = DVec3::Z * s * (w * 0.5 - 0.015);
            for r in [r0 + 0.052, r1 - 0.052] {
                rivets(
                    &mut m,
                    at(r, i) + z,
                    at(r, i + 1) + z,
                    DVec3::Z * s,
                    0.11,
                    0.015,
                );
            }
            let q = DVec3::Z * s * (w * 0.5 - 0.075);
            let inward = -at(1.0, i).lerp(at(1.0, i + 1), 0.5).normalize();
            rivets(
                &mut m,
                at(r0, i) + q,
                at(r0, i + 1) + q,
                inward,
                0.11,
                0.015,
            );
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
    // one open floor: the ground between the piers
    let (x, z) = (
        s.tower_foot[1] * 0.5 + 1.5,
        s.wheel_gap * 0.5 + s.tower_foot[0] + 4.0,
    );
    m.storeys.push(Storey {
        outline: vec![v2(-x, -z), v2(x, -z), v2(x, z), v2(-x, z)],
        holes: vec![],
        elevation: 0.0,
        height: facts.height,
    });
    seal(&mut m);
    Ok((m, facts))
}

fn axle(m: &mut BuildingModel, s: &FerrisSpec) -> Option<u32> {
    let (h, r) = (s.axle_length * 0.5, s.axle_diameter * 0.5);
    let z = s.wheel_gap * 0.5;
    // hollow forging, thicker where the hubs are keyed on
    let bore = r * 0.48;
    let p = [
        v2(bore, -h + 1.2),
        v2(bore, -h),
        v2(r - 0.02, -h),
        v2(r, -h + 0.02),
        v2(r, -z - 0.75),
        v2(r * 1.05, -z - 0.7),
        v2(r * 1.05, -z + 0.7),
        v2(r, -z + 0.75),
        v2(r, z - 0.75),
        v2(r * 1.05, z - 0.7),
        v2(r * 1.05, z + 0.7),
        v2(r, z + 0.75),
        v2(r, h - 0.02),
        v2(r - 0.02, h),
        v2(bore, h),
        v2(bore, h - 1.2),
    ];
    let g = placed(
        lathe(&p, DVec3::ZERO, 40),
        DMat3::from_rotation_x(FRAC_PI_2),
        v3(0.0, s.axle_height(), 0.0),
    );
    once(m, g, Stuff::Steel, tint::IRON, true)
}

fn wheels(
    m: &mut BuildingModel,
    s: &FerrisSpec,
    axle: Option<u32>,
    facts: &mut FerrisFacts,
) -> Wheels {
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

    let hub = part(
        m,
        levels(
            |l| hub_mesh(hub_r, s.axle_diameter * 0.525, n, flange, l),
            [160.0, 0.0],
        ),
        Stuff::CastIron,
    );
    let crown = part(
        m,
        levels(|l| crown_mesh(r0, r1, width, step, l), [110.0, 0.0]),
        wi,
    );
    // drive teeth: cast blocks bolted on the crown, with round gaps for the pins of the chain
    let rack = {
        let mut g = sheet(
            &sector(r1, r1 + TOOTH * 0.25, 0.0, step, 6),
            0.0,
            width * 0.8,
        );
        for i in 0..s.teeth {
            let p = step / s.teeth as f64;
            let a = p * (i as f64 + 0.5);
            let q = |r: f64, k: f64| {
                let b = a + p * k;
                v2(r * b.cos(), r * b.sin())
            };
            let (lo, hi) = (r1 + TOOTH * 0.2, r1 + TOOTH);
            join(
                &mut g,
                &sheet(
                    &[
                        q(lo, 0.38),
                        q(lo, -0.38),
                        q(lo + TOOTH * 0.35, -0.27),
                        q(hi, -0.2),
                        q(hi, 0.2),
                        q(lo + TOOTH * 0.35, 0.27),
                    ]
                    .into_iter()
                    .rev()
                    .collect::<Vec<_>>(),
                    0.0,
                    width * 0.8,
                ),
            );
        }
        part_one(m, g, Stuff::CastIron)
    };
    let chord = part(
        m,
        levels(
            |l| {
                laced(
                    e(0.0, r_in, 0.0),
                    e(step, r_in, 0.0),
                    0.36,
                    0.46,
                    e(step * 0.5, 1.0, 0.0),
                    l,
                )
            },
            [70.0, 0.0],
        ),
        wi,
    );
    let post = part(
        m,
        levels(
            |l| {
                laced(
                    e(0.0, r_in + 0.2, 0.0),
                    e(0.0, r0 + 0.02, 0.0),
                    0.32,
                    0.36,
                    DVec3::Y,
                    l,
                )
            },
            [70.0, 0.0],
        ),
        wi,
    );
    let head = part(
        m,
        levels(
            |l| {
                let o = [
                    v2(r0 - 0.5, -0.17),
                    v2(r0 - 0.5, 0.17),
                    v2(r0 + 0.1, 0.36),
                    v2(r1 - 0.09, 0.36),
                    v2(r1 - 0.09, -0.36),
                    v2(r0 + 0.1, -0.36),
                ];
                let o: Vec<DVec2> = o.into_iter().rev().collect();
                let pin = tube(
                    &[v3(r_pin, 0.0, -width * 0.62), v3(r_pin, 0.0, width * 0.62)],
                    0.13,
                    14,
                );
                let mut g = gusset(
                    &o,
                    width * 0.5 - 0.006,
                    &[
                        (v2(r0 - 0.46, -0.12), v2(r0, -0.17)),
                        (v2(r0 - 0.46, 0.12), v2(r0, 0.17)),
                        (v2(r0 + 0.12, -0.31), v2(r1 - 0.14, -0.31)),
                        (v2(r0 + 0.12, 0.31), v2(r1 - 0.14, 0.31)),
                    ],
                    l,
                );
                join(&mut g, &pin);
                g
            },
            [90.0, 0.0],
        ),
        wi,
    );
    let foot = part(
        m,
        levels(
            |l| {
                let o = [
                    v2(r_in - 0.43, -0.12),
                    v2(r_in - 0.24, -0.34),
                    v2(r_in + 0.22, -0.34),
                    v2(r_in + 0.62, -0.17),
                    v2(r_in + 0.62, 0.17),
                    v2(r_in + 0.22, 0.34),
                    v2(r_in - 0.24, 0.34),
                    v2(r_in - 0.43, 0.12),
                ];
                gusset(
                    &o,
                    0.19,
                    &[
                        (v2(r_in + 0.26, -0.12), v2(r_in + 0.6, -0.12)),
                        (v2(r_in + 0.26, 0.12), v2(r_in + 0.6, 0.12)),
                        (v2(r_in - 0.2, -0.3), v2(r_in - 0.2, 0.3)),
                        (v2(r_in + 0.18, -0.3), v2(r_in + 0.18, 0.3)),
                    ],
                    l,
                )
            },
            [90.0, 0.0],
        ),
        wi,
    );
    // crossed rods in each panel between two posts
    let cross = [
        (0.0, r0 - 0.5, step, r_in + 0.7, 0.045),
        (step, r0 - 0.5, 0.0, r_in + 0.7, -0.045),
    ]
    .map(|(a, p, b, q, z)| {
        part(
            m,
            levels(
                |l| tie_rod(e(a, p, z), e(b, q, z), 0.021, &[0.72], l),
                [40.0, 0.0],
            ),
            wi,
        )
    });
    // spokes: one from the outer and one from the inner flange of the hub to every post
    let mut spokes = Vec::new();
    for zs in [(-1.0, 0.5), (1.0, -0.5)] {
        let from = e(step * zs.1, hub_r * 0.915, zs.0 * flange);
        let to = e(0.0, r_in - 0.34, zs.0 * 0.1);
        facts.rod_length = from.distance(to);
        // three lengths, screwed together in the sleeve nuts
        let joints = [0.0, 0.14, 0.52, 1.0].map(|t| from.lerp(to, t));
        let bars = [0, 1, 2].map(|i| {
            part(
                m,
                levels(
                    |l| {
                        spoke_bar(
                            joints[i],
                            joints[i + 1],
                            s.rod_diameter * 0.5,
                            [i == 0, i == 2],
                            l,
                        )
                    },
                    [60.0, 0.0],
                ),
                wi,
            )
        });
        spokes.push((bars, joints));
    }
    // between the wheels: a strut at the inner crown and one just clear of the cars
    let l = zw - 0.2;
    let inner_strut = part(
        m,
        levels(
            |k| laced(v3(r_in, 0.0, -l), v3(r_in, 0.0, l), 0.3, 0.42, DVec3::X, k),
            [70.0, 0.0],
        ),
        wi,
    );
    let tie = part(
        m,
        levels(
            |k| {
                let mut g = laced(
                    v3(r_tie, 0.0, -l),
                    v3(r_tie, 0.0, l),
                    0.3,
                    0.42,
                    DVec3::X,
                    k,
                );
                // curved brackets up to the posts
                let b = 1.1;
                let arc: Vec<DVec2> = (0..=6)
                    .map(|i| {
                        let a = FRAC_PI_2 * i as f64 / 6.0;
                        v2(b - b * a.sin(), b - b * a.cos())
                    })
                    .collect();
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
            },
            [70.0, 0.0],
        ),
        wi,
    );
    let mut sway = Vec::new();
    for zs in [-1.0, 1.0] {
        // across, between the two struts of one post pair, and round the inner crown
        sway.push(part(
            m,
            levels(
                |k| {
                    tie_rod(
                        v3(r_tie - 0.25, 0.05 * zs, -l * zs),
                        v3(r_in + 0.25, 0.05 * zs, l * zs),
                        0.02,
                        &[0.7],
                        k,
                    )
                },
                [40.0, 0.0],
            ),
            wi,
        ));
        sway.push(part(
            m,
            levels(
                |k| {
                    tie_rod(
                        e(0.0, r_in + 0.04 * zs, -l * zs),
                        e(step, r_in + 0.04 * zs, l * zs),
                        0.02,
                        &[0.7],
                        k,
                    )
                },
                [40.0, 0.0],
            ),
            wi,
        ));
    }
    let lamps = [-1.0, 1.0].map(|zs| {
        let mut g = PieceMesh::default();
        for (r, z) in [(r_pin, width * 0.5), (r_in, 0.2)] {
            for i in 0..LAMPS {
                let p = e(step * (i as f64 + 0.5) / LAMPS as f64, r, zs * (z + 0.03));
                join(
                    &mut g,
                    &lathe(
                        &[
                            v2(0.0, -0.035),
                            v2(0.028, -0.018),
                            v2(0.028, 0.018),
                            v2(0.0, 0.035),
                        ],
                        p,
                        6,
                    ),
                );
            }
        }
        part_one(m, g, Stuff::PaintedWood)
    });

    let mut out = Wheels {
        pins: vec![[None; 2]; n],
        pin_at: Vec::new(),
    };
    let mut posts = [Vec::new(), Vec::new()];
    let mut feet = [Vec::new(), Vec::new()];
    // half a step round, so that the lowest cars stand evenly on the boarding decks
    let angle = |i: usize| step * (i as f64 + 0.5) - FRAC_PI_2;
    for (k, zs) in [-1.0, 1.0].into_iter().enumerate() {
        let o = c + DVec3::Z * zs * zw;
        let h = place(
            m,
            hub,
            o,
            DMat3::from_rotation_z(angle(0)),
            tint::IRON,
            true,
        );
        touch(
            m,
            axle,
            Some(h),
            o,
            DVec3::Y,
            PI * s.axle_diameter * flange * 2.0,
        );
        let mut crowns = Vec::new();
        let mut chords = Vec::new();
        for i in 0..n {
            let turn = DMat3::from_rotation_z(angle(i));
            let at = |p: DVec3| o + turn * p;
            let put =
                |m: &mut BuildingModel, p: Part, b: bool| Some(place(m, p, o, turn, tint::IRON, b));
            let g = put(m, crown, true);
            let t = put(m, rack, false);
            touch(
                m,
                g,
                t,
                at(e(step * 0.5, r1, 0.0)),
                turn * e(step * 0.5, 1.0, 0.0),
                1.0,
            );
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
                let a = if j == 0 {
                    e(0.0, r0 - 0.5, 0.0)
                } else {
                    e(0.0, r_in + 0.7, 0.0)
                };
                touch(m, p, x, at(a), turn * DVec3::Y, 0.002);
            }
            for (bars, joints) in &spokes {
                let along = (turn * (joints[3] - joints[0])).normalize();
                let mut last = Some(h);
                for (q, j) in bars.iter().zip(joints) {
                    let r = put(m, *q, true);
                    touch(m, last, r, at(*j), along, 0.004);
                    last = r;
                }
                touch(m, last, ft, at(joints[3]), along, 0.004);
                facts.rods += 1;
            }
            let b = Some(place(m, lamps[k], o, turn, tint::CAR, false));
            touch(
                m,
                g,
                b,
                at(e(step * 0.5, r_pin, zs * width * 0.5)),
                DVec3::Z * zs,
                0.01,
            );
            facts.lamps += 2 * LAMPS;
            crowns.push(g);
            chords.push(ch);
            posts[k].push(p);
            feet[k].push(ft);
            out.pins[i][k] = hd;
        }
        for i in 0..n {
            let j = (i + 1) % n;
            touch(
                m,
                crowns[i],
                out.pins[j][k],
                o + e(angle(j), r_pin, 0.0),
                e(angle(j) + FRAC_PI_2, 1.0, 0.0),
                0.05,
            );
            touch(
                m,
                chords[i],
                feet[k][j],
                o + e(angle(j), r_in, 0.0),
                e(angle(j) + FRAC_PI_2, 1.0, 0.0),
                0.05,
            );
        }
    }
    for i in 0..n {
        let turn = DMat3::from_rotation_z(angle(i));
        out.pin_at.push(c + turn * v3(r_pin, 0.0, 0.0));
        let a = Some(place(m, inner_strut, c, turn, tint::IRON, true));
        let b = Some(place(m, tie, c, turn, tint::IRON, true));
        for (k, zs) in [-1.0, 1.0].into_iter().enumerate() {
            touch(
                m,
                feet[k][i],
                a,
                c + turn * v3(r_in, 0.0, zs * l),
                DVec3::Z * -zs,
                0.05,
            );
            touch(
                m,
                posts[k][i],
                b,
                c + turn * v3(r_tie, 0.0, zs * l),
                DVec3::Z * -zs,
                0.05,
            );
        }
        for (j, q) in sway.iter().enumerate() {
            let x = Some(place(m, *q, c, turn, tint::IRON, false));
            let zs = if j < 2 { -1.0 } else { 1.0 };
            let r = if j % 2 == 0 { r_tie - 0.25 } else { r_in };
            touch(
                m,
                if j % 2 == 0 { b } else { a },
                x,
                c + turn * v3(r, 0.0, -l * zs),
                DVec3::Z,
                0.002,
            );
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
    let area: f64 = (0..o.len())
        .map(|i| o[i].perp_dot(o[(i + 1) % o.len()]))
        .sum();
    if area < 0.0 {
        o.reverse();
    }
    o
}

// ---------------------------------------------------------------------------------------------
// Cars
// ---------------------------------------------------------------------------------------------

/// The pieces of one car in a frame with the pin at the origin, hanging down -y, its length along z.
struct CarParts {
    pieces: Vec<CarPiece>,
    /// The iron at each end that holds the car to its pins.
    iron: [usize; 2],
    size: [f64; 3],
}
struct CarPiece {
    part: Part,
    at: DVec3,
    turn: DMat3,
    tint: f32,
    bears: bool,
}

/// Large windows on each side.
const WINDOWS: usize = 5;
/// From the floor to the glass.
const SILL: f64 = 0.62;

/// A board on four corners, `t` thick to its back; the corners run counter-clockwise from outside.
fn board(c: [DVec3; 4], t: f64) -> PieceMesh {
    let n = (c[1] - c[0]).cross(c[2] - c[0]).normalize_or(DVec3::Y);
    let (x, o) = ((c[1] - c[0]).normalize_or(DVec3::X), c[0]);
    let y = n.cross(x);
    let q: Vec<DVec2> = c
        .iter()
        .map(|p| v2((*p - o).dot(x), (*p - o).dot(y)))
        .collect();
    placed(plate(&q, -t, 0.0, 0.0), DMat3::from_cols(x, y, n), o)
}

fn car_parts(m: &mut BuildingModel, s: &FerrisSpec) -> CarParts {
    let [l, w, h] = s.car;
    let (hl, hw) = (l * 0.5, w * 0.5);
    let eaves = -EAVES;
    let floor = eaves - h;
    let head = eaves - 0.24;
    let both = [-1.0, 1.0];
    let box_ = |a: DVec3, b: DVec3, r: f64| soft_box(a.min(b), a.max(b), r);
    let bay = l / WINDOWS as f64;
    let window = |i: usize| -hl + bay * (i as f64 + 0.5);
    let half_turn = DMat3::from_rotation_y(PI);
    let mut pieces: Vec<CarPiece> = Vec::new();
    let mut add = |part: Part, at: DVec3, turn: DMat3, tint: f32, bears: bool| {
        pieces.push(CarPiece {
            part,
            at,
            turn,
            tint,
            bears,
        });
        pieces.len() - 1
    };
    let (still, o) = (DMat3::IDENTITY, DVec3::ZERO);
    let wood = Stuff::PaintedWood;

    // underframe: two sills, a cross beam under every window post, and boards that slope in to
    // the keel on both sides and at the ends
    let y0 = floor - 0.1;
    let sill = part_one(
        m,
        box_(v3(hw - 0.12, y0 - 0.16, -hl), v3(hw - 0.02, y0, hl), 0.006),
        wood,
    );
    let beam = part_one(
        m,
        box_(
            v3(-hw + 0.12, y0 - 0.16, -0.05),
            v3(hw - 0.12, y0, 0.05),
            0.006,
        ),
        wood,
    );
    for t in [still, half_turn] {
        add(sill, o, t, tint::CAR_DARK, true);
    }
    for i in 0..=WINDOWS {
        let z = (-hl + bay * i as f64).clamp(-hl + 0.05, hl - 0.05);
        add(beam, DVec3::Z * z, still, tint::CAR_DARK, true);
    }
    let (kw, kl) = (hw * 0.5, hl * 0.84);
    let (ya, yb) = (y0 - 0.14, y0 - KEEL);
    let side = [
        v3(hw, ya, hl),
        v3(kw, yb, kl),
        v3(kw, yb, -kl),
        v3(hw, ya, -hl),
    ];
    let end = [
        v3(-hw, ya, hl),
        v3(-kw, yb, kl),
        v3(kw, yb, kl),
        v3(hw, ya, hl),
    ];
    let under = [
        v3(-kw, yb, -kl),
        v3(kw, yb, -kl),
        v3(kw, yb, kl),
        v3(-kw, yb, kl),
    ];
    let fascia = [
        v3(hw, y0, hl),
        v3(hw, ya, hl),
        v3(hw, ya, -hl),
        v3(hw, y0, -hl),
    ];
    let front = [
        v3(-hw, y0, hl),
        v3(-hw, ya, hl),
        v3(hw, ya, hl),
        v3(hw, y0, hl),
    ];
    let slopes = [side, end, fascia, front].map(|c| part_one(m, board(c, 0.028), wood));
    for t in [still, half_turn] {
        for p in slopes {
            add(p, o, t, tint::CAR_DARK, false);
        }
    }
    let under = part_one(m, board(under, 0.028), wood);
    add(under, o, still, tint::CAR_DARK, false);

    // floor with a moulded edge, in a length to each window; low panelled walls
    let boards = part_one(
        m,
        box_(
            v3(-hw - 0.05, y0, -bay * 0.5),
            v3(hw + 0.05, floor, bay * 0.5),
            0.004,
        ),
        wood,
    );
    let mut wall = box_(
        v3(hw - 0.065, floor, -bay * 0.5 + 0.02),
        v3(hw - 0.015, floor + SILL, bay * 0.5 - 0.02),
        0.0,
    );
    join(
        &mut wall,
        &box_(
            v3(hw - 0.02, floor + 0.12, -bay * 0.5 + 0.14),
            v3(hw - 0.002, floor + SILL - 0.1, bay * 0.5 - 0.14),
            0.008,
        ),
    );
    let wall = part_one(m, wall, wood);
    let door = 0.5;
    // end walls leave the doorway open in the middle
    let e = hl - 0.04;
    let end_wall = part_one(
        m,
        box_(
            v3(door, floor, e - 0.025),
            v3(hw - 0.03, floor + SILL, e + 0.025),
            0.0,
        ),
        wood,
    );
    // window post, long rails, end rails, door posts, lintel, door
    let post = part_one(
        m,
        box_(
            v3(hw - 0.09, floor, -0.05),
            v3(hw + 0.01, head, 0.05),
            0.008,
        ),
        wood,
    );
    let sill_rail = part_one(
        m,
        box_(
            v3(hw - 0.095, floor + SILL, -hl),
            v3(hw + 0.015, floor + SILL + 0.06, hl),
            0.012,
        ),
        wood,
    );
    let head_rail = part_one(
        m,
        box_(v3(hw - 0.09, head, -hl), v3(hw + 0.01, eaves, hl), 0.01),
        wood,
    );
    let door_post = part_one(
        m,
        box_(
            v3(door, floor, e - 0.05),
            v3(door + 0.09, head, e + 0.05),
            0.008,
        ),
        wood,
    );
    let end_sill = part_one(
        m,
        box_(
            v3(door, floor + SILL, e - 0.05),
            v3(hw, floor + SILL + 0.06, e + 0.05),
            0.01,
        ),
        wood,
    );
    let end_head = part_one(
        m,
        box_(v3(-hw, head, e - 0.05), v3(hw, eaves, e + 0.05), 0.01),
        wood,
    );
    let lintel = part_one(
        m,
        box_(
            v3(-door, floor + 2.05, e - 0.05),
            v3(door, floor + 2.14, e + 0.05),
            0.006,
        ),
        wood,
    );
    let mut leaf = PieceMesh::default();
    for x in both {
        join(
            &mut leaf,
            &box_(
                v3(x * (door - 0.1), floor + 0.02, e - 0.022),
                v3(x * door, floor + 2.05, e + 0.022),
                0.004,
            ),
        );
    }
    for (a, b) in [(0.02, 0.2), (0.85, 0.97), (1.95, 2.05)] {
        join(
            &mut leaf,
            &box_(
                v3(-door + 0.1, floor + a, e - 0.022),
                v3(door - 0.1, floor + b, e + 0.022),
                0.004,
            ),
        );
    }
    join(
        &mut leaf,
        &box_(
            v3(-door + 0.1, floor + 0.2, e - 0.01),
            v3(door - 0.1, floor + 0.85, e + 0.01),
            0.0,
        ),
    );
    let leaf = part_one(m, leaf, wood);
    // roof: boards in low slopes up to a flat top between the hangers, with a gable at each end
    let (ov, ze) = (0.14, hl + 0.05);
    let (rx, ry, re) = (hw * 0.42, -0.2, eaves + 0.05);
    let top = part_one(m, box_(v3(-rx, ry - 0.03, -ze), v3(rx, ry, ze), 0.0), wood);
    let slope = part_one(
        m,
        board(
            [
                v3(hw + ov, re, ze),
                v3(hw + ov, re, -ze),
                v3(rx, ry, -ze),
                v3(rx, ry, ze),
            ],
            0.03,
        ),
        wood,
    );
    let ceiling = part_one(
        m,
        box_(
            v3(-hw - ov, eaves, -ze),
            v3(hw + ov, eaves + 0.022, ze),
            0.0,
        ),
        wood,
    );
    let gable = part_one(
        m,
        shifted(
            sheet(
                &[
                    v2(-hw - ov, eaves + 0.02),
                    v2(hw + ov, eaves + 0.02),
                    v2(hw + ov, re),
                    v2(rx, ry),
                    v2(-rx, ry),
                    v2(-hw - ov, re),
                ],
                0.0,
                0.03,
            ),
            DVec3::Z * (ze - 0.016),
        ),
        wood,
    );
    // iron at each end: straps from the pin to the four corners of the end frame, and a tie under
    // the floor
    let mut iron = PieceMesh::default();
    let zi = hl + 0.02;
    join(
        &mut iron,
        &tube(
            &[v3(0.0, 0.0, zi - 0.12), v3(0.0, 0.0, zi + 0.2)],
            3.25 * INCH,
            14,
        ),
    );
    join(
        &mut iron,
        &tube(&[v3(0.0, 0.0, zi - 0.1), v3(0.0, 0.0, zi + 0.05)], 0.17, 14),
    );
    for x in both {
        join(
            &mut iron,
            &member(
                v3(0.0, 0.0, zi),
                v3(x * (hw - 0.1), eaves - 0.1, zi),
                0.03,
                0.12,
                DVec3::Y,
            ),
        );
        join(
            &mut iron,
            &member(
                v3(x * (hw - 0.05), eaves, zi),
                v3(x * (hw - 0.05), y0 - 0.12, zi),
                0.03,
                0.09,
                DVec3::X,
            ),
        );
    }
    let iron = part_one(m, iron, Stuff::WroughtIron);
    // upright bars before the lower half of the glass, and blinds half drawn
    let glass = head - (floor + SILL + 0.06);
    let mid = floor + SILL + 0.06 + glass * 0.6;
    let gx = hw - 0.13;
    let mut guard = tube(&[v3(gx, mid, -bay * 0.5), v3(gx, mid, bay * 0.5)], 0.012, 5);
    let k = (bay / 0.13) as usize;
    for i in 0..k {
        let z = bay * ((i as f64 + 0.5) / k as f64 - 0.5);
        join(
            &mut guard,
            &tube(&[v3(gx, floor + SILL + 0.05, z), v3(gx, mid, z)], 0.007, 4),
        );
    }
    let guard = part_one(m, guard, Stuff::Steel);
    let blinds: Vec<Part> = (0..WINDOWS)
        .map(|i| {
            let drop = 0.22 + 0.13 * ((i * 7 + 3) % 5) as f64 / 4.0;
            part_one(
                m,
                box_(
                    v3(hw - 0.103, head - glass * drop, -bay * 0.5 + 0.08),
                    v3(hw - 0.097, head, bay * 0.5 - 0.08),
                    0.0,
                ),
                Stuff::Cloth,
            )
        })
        .collect();
    let y = floor + SILL + 0.06;
    let pane = part_one(
        m,
        box_(
            v3(hw - 0.043, y, -bay * 0.5 + 0.05),
            v3(hw - 0.037, y + glass, bay * 0.5 - 0.05),
            0.0,
        ),
        Stuff::Glass,
    );
    let end_pane = part_one(
        m,
        box_(
            v3(door + 0.09, y, e - 0.003),
            v3(hw - 0.09, y + glass, e + 0.003),
            0.0,
        ),
        Stuff::Glass,
    );

    for i in 0..WINDOWS {
        add(boards, DVec3::Z * window(i), still, tint::CAR, true);
    }
    let mut ends = [0; 2];
    for (k, t) in [half_turn, still].into_iter().enumerate() {
        for i in 0..WINDOWS {
            let z = DVec3::Z * window(i);
            add(wall, z, t, tint::CAR, false);
            add(guard, z, t, tint::PLAIN, false);
            add(
                blinds[if k == 0 { WINDOWS - 1 - i } else { i }],
                z,
                t,
                2.0,
                false,
            );
            add(pane, z, t, 0.0, false);
        }
        for i in 0..=WINDOWS {
            let z = (-hl + bay * i as f64).clamp(-hl + 0.05, hl - 0.05);
            add(post, DVec3::Z * z, t, tint::CAR, true);
        }
        for (p, b) in [
            (sill_rail, true),
            (head_rail, true),
            (end_head, true),
            (lintel, false),
            (leaf, false),
        ] {
            add(p, o, t, tint::CAR, b);
        }
        for x in both {
            // the left half of an end is the right half moved across
            for (p, b) in [
                (end_wall, false),
                (door_post, true),
                (end_sill, true),
                (end_pane, false),
            ] {
                let (c, tint) = (
                    p.mid.x,
                    if p.shape == end_pane.shape {
                        0.0
                    } else {
                        tint::CAR
                    },
                );
                add(
                    p,
                    t * DVec3::X * if x < 0.0 { -2.0 * c } else { 0.0 },
                    t,
                    tint,
                    b,
                );
            }
        }
        add(slope, o, t, tint::CAR_DARK, false);
        add(gable, o, t, tint::CAR_DARK, false);
        ends[k] = add(iron, o, t, tint::IRON, true);
    }
    add(top, o, still, tint::CAR_DARK, false);
    add(ceiling, o, still, tint::CAR, false);
    let seat = part(m, levels(chair, [16.0, 0.0]), Stuff::Steel);
    for (at, turn) in chairs(s.chairs, l, w, floor) {
        add(seat, at, turn, tint::PLAIN, false);
    }
    CarParts {
        pieces,
        iron: ends,
        size: s.car,
    }
}

/// Swivel chair of twisted wire: a stem on a foot, a round seat, a hoop back.
fn chair(level: u32) -> PieceMesh {
    let mut one = lathe(
        &[
            v2(0.0, 0.0),
            v2(0.15, 0.0),
            v2(0.14, 0.02),
            v2(0.025, 0.04),
            v2(0.022, 0.42),
            v2(0.19, 0.43),
            v2(0.20, 0.45),
            v2(0.0, 0.46),
        ],
        DVec3::ZERO,
        if level == 0 { 12 } else { 5 },
    );
    let hoop: Vec<DVec3> = (0..=8)
        .map(|i| {
            let a = PI * i as f64 / 8.0;
            v3(
                -0.17 * a.cos(),
                0.44 + 0.42 * a.sin(),
                -0.13 - 0.05 * a.sin(),
            )
        })
        .collect();
    if level == 0 {
        join(&mut one, &tube(&hoop, 0.01, 5));
        for i in 2..=6 {
            join(
                &mut one,
                &tube(&[v3(hoop[i].x * 0.5, 0.45, -0.13), hoop[i]], 0.006, 4),
            );
        }
    } else {
        join(
            &mut one,
            &soft_box(v3(-0.16, 0.6, -0.18), v3(0.16, 0.84, -0.16), 0.0),
        );
    }
    one
}

/// Where the chairs stand: two rows along each side, facing out.
fn chairs(n: usize, l: f64, w: f64, floor: f64) -> Vec<(DVec3, DMat3)> {
    let row = n.div_ceil(4).max(1);
    (0..n)
        .map(|i| {
            let (r, k) = (i / row, i % row);
            let side = if r % 2 == 0 { -1.0 } else { 1.0 };
            let x = side * (w * 0.5 - if r < 2 { 0.55 } else { 1.2 });
            let z = -l * 0.5 + 0.8 + (l - 1.6) * (k as f64 + 0.5) / row as f64;
            (
                v3(x, floor, z),
                DMat3::from_rotation_y(
                    side * FRAC_PI_2 + 0.5 * (crate::iron_glass::chance(i as u32) - 0.5),
                ),
            )
        })
        .collect()
}

fn hang_car(m: &mut BuildingModel, car: &CarParts, at: DVec3, pins: [Option<u32>; 2]) {
    let first = m.pieces.len() as u32;
    for p in &car.pieces {
        place(m, p.part, at + p.at, p.turn, p.tint, p.bears);
    }
    for (k, zs) in [-1.0, 1.0].into_iter().enumerate() {
        touch(
            m,
            pins[k],
            Some(first + car.iron[k] as u32),
            at + v3(0.0, 0.0, zs * (car.size[0] * 0.5 + 0.15)),
            DVec3::Y,
            0.02,
        );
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
    let xs: Vec<f64> = (0..=n)
        .map(|i| -h * (PI * i as f64 / n as f64).cos())
        .collect();
    let mut o: Vec<DVec2> = xs.iter().map(|&x| v2(x, under(x))).collect();
    o.extend([v2(h, top), v2(-h, top)]);
    let mut m = sheet(&ccw(o), 0.0, 0.016);
    join(
        &mut m,
        &soft_box(v3(-h, top - 0.02, -0.17), v3(h, top + 0.02, 0.17), 0.0),
    );
    for w in xs.windows(2) {
        join(
            &mut m,
            &member(
                v3(w[0], under(w[0]), 0.0),
                v3(w[1], under(w[1]), 0.0),
                0.34,
                0.03,
                DVec3::Y,
            ),
        );
    }
    if level == 0 {
        let k = (len / 1.25).round().max(2.0) as usize;
        for i in 1..k {
            let x = -h + len * i as f64 / k as f64;
            for s in [-1.0, 1.0] {
                join(
                    &mut m,
                    &member(
                        v3(x, under(x), s * 0.07),
                        v3(x, top, s * 0.07),
                        0.12,
                        0.015,
                        DVec3::X,
                    ),
                );
                rivets(
                    &mut m,
                    v3(x + 0.05, under(x) + 0.05, s * 0.008),
                    v3(x + 0.05, top - 0.1, s * 0.008),
                    DVec3::Z * s,
                    0.13,
                    0.015,
                );
            }
        }
        for s in [-1.0, 1.0] {
            rivets(
                &mut m,
                v3(-h, top - 0.08, s * 0.008),
                v3(h, top - 0.08, s * 0.008),
                DVec3::Z * s,
                0.13,
                0.015,
            );
        }
    }
    m
}

/// Panels of a tower from foot to head.
const PANELS: usize = 5;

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
        let head = once(
            m,
            soft_box(
                v3(-1.25, top - 0.55, zb - half - 0.3),
                v3(1.25, top, zb + half + 0.3),
                0.02,
            ),
            wi,
            tint::IRON,
            true,
        );
        let mut b = soft_box(
            v3(-1.1, top, zb - half * 0.75),
            v3(1.1, top + 0.14, zb + half * 0.75),
            0.03,
        );
        let arc = |r: f64, a0: f64, a1: f64| {
            (0..=12).map(move |i| {
                let a = a0 + (a1 - a0) * i as f64 / 12.0;
                v2(r * a.cos(), r * a.sin())
            })
        };
        let mut o: Vec<DVec2> = arc(r, PI, TAU).collect();
        o.extend([
            v2(r + 0.32, 0.0),
            v2(r + 0.45, top + 0.1 - c.y),
            v2(-r - 0.45, top + 0.1 - c.y),
            v2(-r - 0.32, 0.0),
        ]);
        join(
            &mut b,
            &shifted(sheet(&ccw(o), 0.0, half * 1.3), v3(0.0, c.y, zb)),
        );
        let mut cap: Vec<DVec2> = arc(r, 0.0, PI).collect();
        cap.extend(arc(r + 0.16, PI, 0.0));
        join(
            &mut b,
            &shifted(sheet(&ccw(cap), 0.0, half * 1.2), v3(0.0, c.y, zb)),
        );
        for x in [-1.0, 1.0] {
            join(
                &mut b,
                &soft_box(
                    v3(x * (r + 0.2) - 0.14, c.y, zb - half * 0.6),
                    v3(x * (r + 0.2) + 0.14, c.y + 0.12, zb + half * 0.6),
                    0.02,
                ),
            );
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
                // one length to each panel, spliced where the struts meet it
                let leg: Vec<_> = (0..PANELS)
                    .map(|i| {
                        let (p, q) = (
                            foot.lerp(hd, i as f64 / PANELS as f64),
                            foot.lerp(hd, (i + 1) as f64 / PANELS as f64),
                        );
                        upright(
                            m,
                            levels(|l| laced(p, q, 0.62, 0.72, DVec3::X, l), [90.0, 0.0]),
                            wi,
                        )
                    })
                    .collect();
                for i in 1..PANELS {
                    touch(
                        m,
                        leg[i - 1],
                        leg[i],
                        foot.lerp(hd, i as f64 / PANELS as f64),
                        (hd - foot).normalize(),
                        0.08,
                    );
                }
                let shoe = once(
                    m,
                    soft_box(
                        foot + v3(-0.75, -0.13, -0.75),
                        foot + v3(0.75, 0.05, 0.75),
                        0.02,
                    ),
                    Stuff::CastIron,
                    tint::IRON,
                    true,
                );
                let pier = once(
                    m,
                    soft_box(
                        foot + v3(-1.5, -3.0, -1.5),
                        foot + v3(1.5, -0.13, 1.5),
                        0.05,
                    ),
                    Stuff::Granite,
                    tint::PLAIN,
                    true,
                );
                touch(m, pier, shoe, foot - DVec3::Y * 0.13, DVec3::Y, 2.0);
                touch(m, shoe, leg[0], foot, DVec3::Y, 0.4);
                touch(m, leg[PANELS - 1], head, hd, DVec3::Y, 0.4);
                legs.push((leg, foot, hd));
            }
        }
        // five panels: laced struts on all four faces, crossed rods in every field
        let faces = [(0, 2), (1, 3), (0, 1), (2, 3)];
        for (a, b) in faces {
            for l in 0..PANELS {
                let at = |k: usize, l: usize| legs[k].1.lerp(legs[k].2, l as f64 / PANELS as f64);
                if l > 0 {
                    let (p, q) = (at(a, l), at(b, l));
                    let t = upright(
                        m,
                        levels(|k| laced(p, q, 0.28, 0.4, DVec3::Y, k), [70.0, 0.0]),
                        wi,
                    );
                    touch(m, legs[a].0[l], t, p, (q - p).normalize(), 0.08);
                    touch(m, legs[b].0[l], t, q, (p - q).normalize(), 0.08);
                }
                // the arched girder braces the lowest panel
                for (i, j) in [(a, b), (b, a)].into_iter().filter(|_| l > 0) {
                    let p = at(i, l);
                    let q = at(j, l + 1);
                    let g = levels(|k| tie_rod(p, q, 0.024, &[0.3], k), [30.0, 0.0]);
                    let x = upright(m, g, wi);
                    touch(m, legs[i].0[l], x, p, DVec3::Y, 0.004);
                    touch(m, legs[j].0[l], x, q, DVec3::Y, 0.004);
                }
            }
            // arched plate girder over the foot, high enough to walk under
            let y = 6.2f64.min(top * 0.2);
            let on = |k: usize| {
                let (f, h) = (legs[k].1, legs[k].2);
                f.lerp(h, (y - f.y) / (h.y - f.y))
            };
            let (p, q) = (on(a), on(b));
            let (p, q) = (v3(p.x, 0.0, p.z), v3(q.x, 0.0, q.z));
            let len = p.distance(q) - 0.3;
            let yaw = -(q.z - p.z).atan2(q.x - p.x);
            let g = part(
                m,
                levels(
                    |l| arched_girder(len, y, y * 0.42, y * 0.76, l),
                    [110.0, 0.0],
                ),
                wi,
            );
            let g = Some(place(
                m,
                g,
                (p + q) * 0.5,
                DMat3::from_rotation_y(yaw),
                tint::IRON,
                true,
            ));
            for (k, e) in [(a, p), (b, q)] {
                touch(m, legs[k].0[0], g, e + DVec3::Y * (y - 0.3), DVec3::X, 0.05);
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
            let slab = |x0: f64, x1: f64, y0: f64, y1: f64, z: std::ops::Range<f64>| {
                soft_box(v3(x0, y0, z.start), v3(x1, y1, z.end), 0.008)
            };
            let k = ((z1 - z0) / 0.19).round();
            let wide = (z1 - z0) / k;
            let plank = part_one(
                m,
                slab(
                    -half,
                    half,
                    -0.05,
                    0.0,
                    -wide * 0.5 + 0.003..wide * 0.5 - 0.003,
                ),
                Stuff::Timber,
            );
            for i in 0..k as usize {
                place(
                    m,
                    plank,
                    v3(x, y, zs * (z0 + wide * (i as f64 + 0.5))),
                    DMat3::IDENTITY,
                    tint::PLAIN,
                    false,
                );
            }
            for k in 0..6 {
                let q = x - half + 0.06 + (2.0 * half - 0.12) * k as f64 / 5.0;
                once(
                    m,
                    slab(
                        q - 0.05,
                        q + 0.05,
                        y - 0.25,
                        y - 0.05,
                        zz(z0 + 0.02, z1 - 0.02),
                    ),
                    Stuff::Timber,
                    tint::PLAIN,
                    true,
                );
            }
            let rows = [z0 + 0.9, (z0 + z1) * 0.5 + 0.4, z1 - 0.2];
            for z in rows {
                let frame = once(
                    m,
                    slab(x - half, x + half, y - 0.45, y - 0.25, zz(z - 0.1, z + 0.1)),
                    Stuff::Timber,
                    tint::PLAIN,
                    true,
                );
                for q in [-1.0, 1.0] {
                    let p = x + q * (half - 0.12);
                    let post = once(
                        m,
                        slab(p - 0.1, p + 0.1, -0.6, y - 0.45, zz(z - 0.1, z + 0.1)),
                        Stuff::Timber,
                        tint::PLAIN,
                        true,
                    );
                    touch(m, post, frame, v3(p, y - 0.45, zs * z), DVec3::Y, 0.04);
                }
                if y > 2.2 {
                    for q in [-1.0, 1.0] {
                        let g = member(
                            v3(x - q * (half - 0.12), 0.3, zs * (z + 0.12)),
                            v3(x + q * (half - 0.12), y - 0.5, zs * (z + 0.12)),
                            0.05,
                            0.16,
                            DVec3::Y,
                        );
                        let g = once(m, g, Stuff::Timber, tint::PLAIN, false);
                        touch(
                            m,
                            frame,
                            g,
                            v3(x + q * (half - 0.12), y - 0.5, zs * z),
                            DVec3::Y,
                            0.02,
                        );
                    }
                }
            }
            let rail = z0 + 1.0;
            for q in [-1.0, 1.0] {
                railing(
                    m,
                    v3(x + q * (half - 0.05), y, zs * rail),
                    v3(x + q * (half - 0.05), y, zs * z1),
                    1.0,
                );
            }
            let fw = 1.6;
            flight(
                m,
                v3(x + zs * fw * 0.5, 0.0, zs * z1),
                -zs * FRAC_PI_2,
                fw,
                y * 1.55,
                y,
            );
            for q in [-1.0, 1.0] {
                railing(
                    m,
                    v3(x + q * (half - 0.05), y, zs * z1),
                    v3(x + q * (fw * 0.5 + 0.05), y, zs * z1),
                    1.0,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demolish::demolishable;
    use crate::iron_glass_landmarks::loose_contacts;

    fn near(what: &str, got: f64, want: f64, share: f64) {
        assert!(
            (got / want - 1.0).abs() <= share,
            "{what}: {got:.2}, wanted {want:.2}"
        );
    }

    #[test]
    fn ferris_wheel_holds_to_published_numbers() {
        let (m, f) = ferris_wheel(&FerrisSpec::default()).unwrap();
        println!(
            "ferris wheel: {} pieces, {} shapes, {} triangles, {} contacts; {f:?}",
            m.pieces.len(),
            m.shapes.len(),
            m.triangles(0),
            m.contacts.len()
        );
        for s in &m.shapes {
            for l in &s.lods {
                assert!(l.mesh.indices.len() % 3 == 0);
                assert!(
                    l.mesh.vertices.iter().all(|v| v
                        .pos
                        .iter()
                        .chain(&v.normal)
                        .all(|x| x.is_finite()))
                );
            }
        }
        let loose = loose_contacts(&m, 0.3);
        assert!(
            loose.is_empty(),
            "{} loose, first {:?}",
            loose.len(),
            loose.first()
        );
        // 264 ft high, 250 ft across, 36 cars of 60 riders (2,160), axle 45 ft 6 in
        near("height", f.height, 264.0 * FT, 0.02);
        near("diameter", f.diameter, 250.0 * FT, 0.02);
        assert_eq!(f.riders, 2160);
        let (lo, hi) = m.bounds().unwrap();
        near("top", hi.y, 264.0 * FT, 0.02);
        assert!(lo.y < 0.0 && lo.y > -3.5);
        assert!(m.pieces.len() < 40_000);
        // it can be taken apart: closed pieces, all of them held up from the ground
        demolishable(&m).unwrap();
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
