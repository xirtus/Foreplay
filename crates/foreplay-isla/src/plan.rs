// SPDX-License-Identifier: MPL-2.0
//! Where everything is: districts and the roads between them.

use bevy_math::Vec2;
use foreplay_ir::road::{BmxTrailProfile, RoadMaterial, RoadSpec};
use foreplay_terrain::landform::{JumpLine, LandRoute};

use crate::shape::Shape;

/// What a district is built of, by the building sets the engine has.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Quarter {
    /// Towers, brownstones and lofts: `skyline_street`, 30 Rock, Chrysler, Empire State.
    NewYork,
    /// Wooden row houses on steep streets, and the San Francisco landmarks.
    SanFrancisco,
    /// Haussmann rows, London terraces and Berlin blocks round squares.
    OldEurope,
    /// Riads, a kasbah and the Koutoubia, in lanes too narrow for cars.
    Medina,
    /// The great mosques and their courts.
    Mosques,
    /// An 1890s main street with its Victorian houses.
    MainStreet,
    /// Whole houses with gardens on winding streets.
    Suburb,
    /// Low houses, a promenade and a pier.
    BeachTown,
    /// Fields, barns and dirt roads.
    Farms,
}

/// One district: an outline in plan and what stands there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct District {
    pub name: &'static str,
    pub quarter: Quarter,
    /// Corners as X and Z.
    pub outline: &'static [[f32; 2]],
    /// Steepest ground its streets climb, rise over run.
    pub steepest: f32,
    /// People living there when it is full.
    pub people: u32,
}

const fn d(name: &'static str, quarter: Quarter, steepest: f32, people: u32, outline: &'static [[f32; 2]]) -> District {
    District { name, quarter, outline, steepest, people }
}

/// Every district of the island. They do not overlap.
pub const DISTRICTS: &[District] = &[
    d("Midtown", Quarter::NewYork, 0.10, 210_000, &[[-420.0, -520.0], [470.0, -560.0], [520.0, 330.0], [-400.0, 380.0]]),
    d("Las Colinas", Quarter::SanFrancisco, 0.42, 60_000, &[[-1080.0, -420.0], [-450.0, -470.0], [-430.0, 360.0], [-1010.0, 420.0]]),
    d("Barrio Viejo", Quarter::OldEurope, 0.12, 90_000, &[[-380.0, 470.0], [560.0, 420.0], [640.0, 1180.0], [-300.0, 1240.0]]),
    d("Medina", Quarter::Medina, 0.22, 35_000, &[[-960.0, 820.0], [-420.0, 780.0], [-380.0, 1260.0], [-860.0, 1330.0]]),
    d("Cúpulas", Quarter::Mosques, 0.14, 8_000, &[[-900.0, 1370.0], [-330.0, 1290.0], [-250.0, 1640.0], [-780.0, 1700.0]]),
    d("Main Street", Quarter::MainStreet, 0.12, 9_000, &[[-330.0, -1290.0], [330.0, -1330.0], [360.0, -960.0], [-300.0, -920.0]]),
    d("Los Jardines", Quarter::Suburb, 0.20, 45_000, &[[600.0, -900.0], [1180.0, -820.0], [1250.0, 760.0], [660.0, 820.0], [580.0, -100.0]]),
    d("Playa Larga", Quarter::BeachTown, 0.16, 14_000, &[[-3230.0, 10.0], [-2820.0, -30.0], [-2790.0, 520.0], [-3200.0, 540.0]]),
    d("Los Campos", Quarter::Farms, 0.25, 1_500, &[[-700.0, -1980.0], [900.0, -2020.0], [860.0, -1430.0], [-760.0, -1400.0]]),
];

impl District {
    #[must_use]
    pub fn contains(&self, p: Vec2) -> bool {
        self.depth(p) >= 0.0
    }

    /// Metres inside the outline; negative outside.
    #[must_use]
    pub fn depth(&self, p: Vec2) -> f32 {
        let n = self.outline.len();
        let mut inside = false;
        let mut near = f32::MAX;
        for i in 0..n {
            let (a, b) = (Vec2::from(self.outline[i]), Vec2::from(self.outline[(i + 1) % n]));
            let t = ((p - a).dot(b - a) / (b - a).length_squared()).clamp(0.0, 1.0);
            near = near.min(p.distance(a + (b - a) * t));
            if (a.y > p.y) != (b.y > p.y) && p.x < a.x + (b.x - a.x) * (p.y - a.y) / (b.y - a.y) {
                inside = !inside;
            }
        }
        if inside { near } else { -near }
    }

    #[must_use]
    pub fn middle(&self) -> Vec2 {
        self.outline.iter().map(|&c| Vec2::from(c)).sum::<Vec2>() / self.outline.len() as f32
    }

    /// Lowest and highest corner of the box round it.
    #[must_use]
    pub fn bounds(&self) -> (Vec2, Vec2) {
        let c = || self.outline.iter().map(|&c| Vec2::from(c));
        (c().fold(Vec2::MAX, Vec2::min), c().fold(Vec2::MIN, Vec2::max))
    }

    /// Points on a grid of `step` metres inside it.
    pub fn samples(&self, step: f32) -> impl Iterator<Item = Vec2> + '_ {
        let (lo, hi) = self.bounds();
        let n = ((hi - lo) / step).as_uvec2();
        (0..=n.y).flat_map(move |j| (0..=n.x).map(move |i| lo + Vec2::new(i as f32, j as f32) * step)).filter(|&p| self.contains(p))
    }
}

/// A road or trail of the plan.
pub(crate) struct Way {
    pub name: &'static str,
    half_width: f32,
    grade: f32,
    material: RoadMaterial,
    rough: f32,
    trail: bool,
    /// Engineers drew this line; otherwise the road finds its own way between the pins.
    drawn: bool,
    pins: Vec<Vec2>,
}

impl Way {
    pub fn route(&self) -> LandRoute {
        let points = if self.drawn { eased(&self.pins, self.half_width * 3.0) } else { self.pins.clone() };
        LandRoute {
            spec: RoadSpec {
                points_m: points.iter().map(|p| [p.x, 0.0, p.y]).collect(),
                material: self.material,
                half_width_m: self.half_width,
                shoulder_m: if self.half_width > 6.0 { 3.0 } else { 0.75 },
                seed: self.name.bytes().fold(7, |h, b| h * 31 % 1_000_003 + u64::from(b)),
                bmx: self.trail.then(BmxTrailProfile::default),
                ..Default::default()
            },
            follow_land: !self.drawn,
            max_grade: self.grade,
            rough: self.rough,
            jumps: self.trail.then(JumpLine::default),
        }
    }
}

/// A smooth line through the pins, with a point about every `step` metres.
fn eased(pins: &[Vec2], step: f32) -> Vec<Vec2> {
    let n = pins.len();
    let at = |i: isize| pins[i.clamp(0, n as isize - 1) as usize];
    let mut out = vec![pins[0]];
    for i in 0..n as isize - 1 {
        let (a, b, c, d) = (at(i - 1), at(i), at(i + 1), at(i + 2));
        let k = (b.distance(c) / step).ceil().max(1.0);
        for j in 1..=k as usize {
            let t = j as f32 / k;
            let (t2, t3) = (t * t, t * t * t);
            out.push(0.5 * (2.0 * b + (c - a) * t + (2.0 * a - 5.0 * b + 4.0 * c - d) * t2 + (3.0 * b - a - 3.0 * c + d) * t3));
        }
    }
    out
}

/// The shore road: once round the island at one distance from the sea.
fn shore(shape: &Shape, inland: f32) -> Vec<Vec2> {
    let n = 72;
    (0..=n)
        .map(|k| {
            let a = (k % n) as f32 / n as f32 * std::f32::consts::TAU;
            let dir = Vec2::new(a.cos(), a.sin());
            // from the sea inwards, so that a bay does not hide the shore
            let r = (0..400).map(|i| 4000.0 - i as f32 * 8.0).find(|r| shape.inland(dir * *r) > inland).unwrap_or(1000.0);
            dir * r
        })
        .collect()
}

pub(crate) fn roads(shape: &Shape) -> Vec<Way> {
    use RoadMaterial::{Asphalt, Dirt};
    let pins = |p: &[[f32; 2]]| p.iter().map(|&p| Vec2::from(p)).collect::<Vec<_>>();
    let way = |name, half_width, grade, pins| Way { name, half_width, grade, material: Asphalt, rough: 0.0, trail: false, drawn: true, pins };
    let trail = |name, p: &[[f32; 2]]| Way { name, half_width: 1.1, grade: 0.34, material: Dirt, rough: 0.0, trail: true, drawn: true, pins: pins(p) };
    let track = |name, rough, p: &[[f32; 2]]| Way { name, half_width: 2.6, grade: 0.24, material: Dirt, rough, trail: false, drawn: false, pins: pins(p) };
    vec![
        // from the beach through the gap, between the old town and Midtown, up the east side of the
        // city to the farms and the north shore
        way(
            "Autopista del Valle",
            13.0,
            0.05,
            pins(&[[-3090.0, 300.0], [-2760.0, 350.0], [-2300.0, 460.0], [-1800.0, 440.0], [-1450.0, 465.0], [-1150.0, 500.0], [-880.0, 560.0], [-600.0, 520.0], [-380.0, 428.0], [60.0, 402.0], [420.0, 380.0], [530.0, 290.0], [550.0, 60.0], [535.0, -200.0], [528.0, -560.0], [480.0, -860.0], [455.0, -1150.0], [420.0, -1420.0], [330.0, -1800.0], [180.0, -2250.0], [150.0, -2700.0], [190.0, -2960.0]]),
        ),
        way("Costanera", 4.6, 0.08, shore(shape, 330.0)),
        way(
            "Camino de la Cordillera",
            4.2,
            0.10,
            pins(&[[1230.0, 250.0], [1400.0, 330.0], [1500.0, 180.0], [1620.0, 330.0], [1720.0, 190.0], [1830.0, 330.0], [1960.0, 230.0], [2120.0, 290.0], [2280.0, 160.0], [2400.0, 330.0], [2520.0, 180.0], [2680.0, 300.0], [2850.0, 200.0], [3050.0, 330.0], [3330.0, 270.0]]),
        ),
        track("Camino Viejo", 0.7, &[[-840.0, 1710.0], [-780.0, 1840.0], [-690.0, 1950.0]]),
        track("Hacienda Norte", 0.9, &[[-760.0, -1700.0], [-1100.0, -1750.0], [-1500.0, -1700.0]]),
        track("Mirador", 0.8, &[[1200.0, -780.0], [1350.0, -1000.0], [1250.0, -1300.0], [900.0, -1500.0]]),
        track("Paso del Cóndor", 1.0, &[[1250.0, 700.0], [1420.0, 1000.0], [1350.0, 1350.0], [1000.0, 1500.0], [640.0, 1190.0]]),
        track("Quebrada Seca", 0.9, &[[640.0, 1190.0], [560.0, 1650.0], [620.0, 2100.0], [500.0, 2450.0]]),
        track("Las Cabras", 1.0, &[[-1080.0, -400.0], [-1350.0, -620.0], [-1500.0, -1000.0], [-1500.0, -1700.0]]),
        track("Selva", 1.0, &[[860.0, -1900.0], [1300.0, -2000.0], [1700.0, -1800.0]]),
        trail("Bajada de los Cóndores", &[[1750.0, -480.0], [1690.0, -560.0], [1600.0, -500.0], [1540.0, -600.0], [1450.0, -560.0], [1400.0, -680.0], [1300.0, -640.0], [1230.0, -720.0]]),
        trail("La Cabra", &[[-1620.0, -250.0], [-1560.0, -160.0], [-1470.0, -220.0], [-1400.0, -110.0], [-1300.0, -170.0], [-1210.0, -60.0], [-1110.0, -110.0]]),
        trail("Vuelta al Valle", &[[1150.0, 960.0], [1040.0, 1060.0], [1070.0, 1170.0], [930.0, 1230.0], [900.0, 1350.0], [770.0, 1370.0]]),
    ]
}
