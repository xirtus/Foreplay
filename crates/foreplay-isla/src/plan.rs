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

/// Every district of the island. They do not overlap; in the city they share their edges.
pub const DISTRICTS: &[District] = &[
    d("Midtown", Quarter::NewYork, 0.10, 210_000, &[[-413.0, -533.0], [481.0, -533.0], [481.0, 339.0], [-413.0, 339.0]]),
    d("Las Colinas", Quarter::SanFrancisco, 0.42, 70_000, &[[-1130.0, -533.0], [-413.0, -533.0], [-413.0, 339.0], [-1180.0, 250.0], [-1230.0, -150.0]]),
    d("Barrio Viejo", Quarter::OldEurope, 0.12, 80_000, &[[-413.0, 339.0], [481.0, 339.0], [585.0, 460.0], [660.0, 640.0], [655.0, 880.0], [560.0, 1120.0], [350.0, 1290.0], [80.0, 1350.0], [-180.0, 1270.0], [-350.0, 1080.0], [-430.0, 820.0], [-440.0, 560.0]]),
    d("Medina", Quarter::Medina, 0.22, 45_000, &[[-430.0, 820.0], [-350.0, 1080.0], [-800.0, 1480.0], [-1090.0, 1250.0], [-1060.0, 830.0]]),
    d("Cúpulas", Quarter::Mosques, 0.20, 22_000, &[[-350.0, 1080.0], [-180.0, 1270.0], [80.0, 1350.0], [60.0, 1740.0], [-420.0, 1770.0], [-800.0, 1480.0]]),
    d("Main Street", Quarter::MainStreet, 0.14, 14_000, &[[-413.0, -533.0], [-520.0, -900.0], [-380.0, -1330.0], [420.0, -1340.0], [560.0, -900.0], [481.0, -533.0]]),
    d("Los Jardines", Quarter::Suburb, 0.22, 45_000, &[[481.0, 339.0], [1290.0, -480.0], [1370.0, 100.0], [1310.0, 900.0], [655.0, 880.0], [660.0, 640.0], [585.0, 460.0]]),
    d("Playa Larga", Quarter::BeachTown, 0.16, 14_000, &[[-3230.0, 10.0], [-2820.0, -30.0], [-2790.0, 520.0], [-3200.0, 540.0]]),
    d("Los Campos", Quarter::Farms, 0.25, 1_500, &[[-700.0, -1980.0], [900.0, -2020.0], [860.0, -1430.0], [-760.0, -1420.0]]),
    d("Yungay", Quarter::OldEurope, 0.14, 65_000, &[[-413.0, 339.0], [-440.0, 560.0], [-430.0, 820.0], [-1060.0, 830.0], [-1230.0, 640.0], [-1180.0, 250.0]]),
    d("Providencia", Quarter::OldEurope, 0.20, 75_000, &[[481.0, 339.0], [481.0, -533.0], [560.0, -900.0], [1150.0, -880.0], [1290.0, -480.0]]),
    d("Barrio Italia", Quarter::OldEurope, 0.22, 48_000, &[[80.0, 1350.0], [350.0, 1290.0], [560.0, 1120.0], [1080.0, 1460.0], [660.0, 1730.0], [60.0, 1740.0]]),
    d("Los Olivos", Quarter::Suburb, 0.24, 24_000, &[[560.0, 1120.0], [655.0, 880.0], [1310.0, 900.0], [1290.0, 1240.0], [1080.0, 1460.0]]),
    d("La Reina", Quarter::Suburb, 0.26, 16_000, &[[-413.0, -533.0], [-1130.0, -533.0], [-920.0, -960.0], [-520.0, -900.0]]),
];

/// The main square of the old town, where the avenues meet.
pub const PLAZA: bevy_math::DVec2 = bevy_math::DVec2::new(110.0, 830.0);

/// A main street of the city, drawn before all others.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Avenue {
    pub name: &'static str,
    /// Kerb to the middle, and the pavement.
    pub half: f64,
    pub walk: f64,
    /// Swings through its pins, as a ring road does where the walls stood.
    pub round: bool,
    pub pins: &'static [[f64; 2]],
}

const fn avenue(name: &'static str, half: f64, pins: &'static [[f64; 2]]) -> Avenue {
    Avenue { name, half, walk: 5.0, round: false, pins }
}

const fn ring(name: &'static str, half: f64, pins: &'static [[f64; 2]]) -> Avenue {
    Avenue { name, half, walk: 5.5, round: true, pins }
}

/// Rings and avenues. A district's edge between two pins that follow each other on one of these
/// runs along it.
pub const AVENUES: &[Avenue] = &[
    avenue("Alameda", 13.0, &[[-1180.0, 250.0], [-413.0, 339.0], [481.0, 339.0]]),
    avenue("Avenida del Norte", 13.0, &[[-1130.0, -533.0], [-413.0, -533.0], [481.0, -533.0]]),
    avenue("Avenida Poniente", 13.0, &[[-413.0, -533.0], [-413.0, 339.0]]),
    avenue("Avenida Oriente", 13.0, &[[481.0, -533.0], [481.0, 339.0]]),
    ring("Gran Circunvalación", 12.0, &[[481.0, 339.0], [585.0, 460.0], [660.0, 640.0], [655.0, 880.0], [560.0, 1120.0], [350.0, 1290.0], [80.0, 1350.0], [-180.0, 1270.0], [-350.0, 1080.0], [-430.0, 820.0], [-440.0, 560.0], [-413.0, 339.0]]),
    ring("Bulevar de la Muralla", 8.5, &[[330.0, 815.0], [265.0, 985.0], [100.0, 1052.0], [-60.0, 985.0], [-122.0, 822.0], [-50.0, 665.0], [118.0, 600.0], [272.0, 668.0], [330.0, 815.0]]),
    ring("Plaza Mayor", 6.0, &[[160.0, 830.0], [145.4, 865.4], [110.0, 880.0], [74.6, 865.4], [60.0, 830.0], [74.6, 794.6], [110.0, 780.0], [145.4, 794.6], [160.0, 830.0]]),
    // out of the square
    avenue("Avenida Quinta", 8.0, &[[110.0, 780.0], [95.0, 339.0]]),
    avenue("Avenida del Mar", 8.0, &[[74.6, 794.6], [-413.0, 339.0]]),
    avenue("Avenida Providencia", 9.0, &[[145.4, 794.6], [481.0, 339.0], [1290.0, -480.0]]),
    avenue("Avenida Mapocho", 8.0, &[[60.0, 830.0], [-430.0, 820.0], [-1060.0, 830.0], [-1230.0, 640.0]]),
    avenue("Avenida de las Cúpulas", 8.0, &[[74.6, 865.4], [-350.0, 1080.0], [-800.0, 1480.0]]),
    avenue("Avenida del Sur", 8.0, &[[110.0, 880.0], [80.0, 1350.0], [60.0, 1740.0]]),
    avenue("Avenida Italia", 7.5, &[[145.4, 865.4], [560.0, 1120.0], [1080.0, 1460.0]]),
    avenue("Avenida de los Andes", 8.0, &[[160.0, 830.0], [655.0, 880.0], [1310.0, 900.0]]),
    avenue("Avenida Cordillera", 7.0, &[[660.0, 640.0], [1340.0, 330.0]]),
    // north of Midtown
    avenue("Main Street", 8.0, &[[95.0, -533.0], [60.0, -900.0], [20.0, -1335.0]]),
    avenue("Avenida Matucana", 7.0, &[[-413.0, -533.0], [-520.0, -900.0]]),
    avenue("Avenida Tobalaba", 7.0, &[[481.0, -533.0], [560.0, -900.0]]),
];

/// A large building with a place kept for it in the street plan.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Landmark {
    pub id: &'static str,
    pub district: &'static str,
    /// About where it should stand; it takes the nearest place with room.
    pub at: [f64; 2],
    /// Along its front and its depth, metres.
    pub size: [f64; 2],
    /// Which way its front looks: quarter turns from the streets there.
    pub turns: f64,
    /// Open ground round it.
    pub clear: f64,
    pub paved: bool,
}

const fn l(id: &'static str, district: &'static str, at: [f64; 2], size: [f64; 2], turns: f64, clear: f64, paved: bool) -> Landmark {
    Landmark { id, district, at, size, turns, clear, paved }
}

/// The large buildings, the ones that need most room first.
pub const LANDMARKS: &[Landmark] = &[
    l("palace_of_fine_arts", "Las Colinas", [-900.0, 90.0], [386.0, 125.0], 0.0, 10.0, false),
    l("sf_city_hall", "Las Colinas", [-640.0, -60.0], [101.0, 122.0], 0.0, 22.0, true),
    l("transamerica_pyramid", "Las Colinas", [-560.0, -360.0], [45.0, 45.0], 0.0, 9.0, true),
    l("painted_ladies", "Las Colinas", [-900.0, -330.0], [54.0, 23.0], 0.0, 22.0, false),
    l("eiffel_tower", "Barrio Viejo", [-250.0, 960.0], [132.0, 132.0], 0.0, 16.0, false),
    l("st_pauls", "Barrio Viejo", [420.0, 1010.0], [103.0, 171.0], 0.0, 10.0, true),
    l("notre_dame", "Barrio Viejo", [110.0, 960.0], [53.0, 129.0], 0.0, 10.0, true),
    l("elizabeth_tower", "Barrio Viejo", [250.0, 520.0], [14.0, 14.0], 0.0, 14.0, true),
    l("reichstag", "Yungay", [-760.0, 540.0], [141.0, 123.0], 0.0, 18.0, true),
    l("arc_de_triomphe", "Providencia", [800.0, -190.0], [45.0, 26.0], 0.0, 28.0, true),
    l("brandenburg_gate", "Barrio Italia", [420.0, 1480.0], [63.0, 11.0], 0.0, 20.0, true),
    l("koutoubia", "Medina", [-760.0, 1120.0], [98.0, 70.0], 0.0, 16.0, true),
    l("caravan_camp", "Medina", [-1000.0, 1160.0], [54.0, 28.0], 0.0, 6.0, true),
    l("tighremt", "Medina", [-900.0, 920.0], [15.0, 15.0], 0.0, 9.0, true),
    l("shah_mosque", "Cúpulas", [-60.0, 1520.0], [100.0, 171.0], 0.0, 10.0, true),
    l("suleymaniye", "Cúpulas", [-460.0, 1420.0], [74.0, 116.0], 0.0, 14.0, true),
    l("ferris_wheel_1893", "Main Street", [300.0, -1000.0], [90.0, 40.0], 0.0, 12.0, true),
    l("federal_hall", "Main Street", [-60.0, -700.0], [30.0, 62.0], 0.0, 12.0, true),
    l("sutro_baths", "Playa Larga", [-3060.0, 380.0], [152.0, 80.0], 0.0, 8.0, false),
    l("log_cabin", "Los Campos", [-200.0, -1650.0], [12.0, 12.0], 0.3, 9.0, false),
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
        // from the beach through the gap in the coast range, round the west and north of the city
        // to the farms and the north shore
        way(
            "Autopista del Valle",
            13.0,
            0.05,
            pins(&[[-3090.0, 300.0], [-2760.0, 350.0], [-2300.0, 460.0], [-1900.0, 500.0], [-1600.0, 500.0], [-1430.0, 380.0], [-1360.0, 150.0], [-1360.0, -150.0], [-1300.0, -480.0], [-1180.0, -780.0], [-960.0, -1080.0], [-680.0, -1300.0], [-380.0, -1440.0], [-60.0, -1540.0], [150.0, -1720.0], [210.0, -1960.0], [180.0, -2250.0], [150.0, -2700.0], [190.0, -2960.0]]),
        ),
        way("Costanera", 4.6, 0.08, shore(shape, 330.0)),
        way(
            "Camino de la Cordillera",
            4.2,
            0.10,
            pins(&[[1390.0, 250.0], [1450.0, 330.0], [1500.0, 180.0], [1620.0, 330.0], [1720.0, 190.0], [1830.0, 330.0], [1960.0, 230.0], [2120.0, 290.0], [2280.0, 160.0], [2400.0, 330.0], [2520.0, 180.0], [2680.0, 300.0], [2850.0, 200.0], [3050.0, 330.0], [3330.0, 270.0]]),
        ),
        track("Camino Viejo", 0.7, &[[-900.0, 1600.0], [-840.0, 1800.0], [-690.0, 1950.0]]),
        track("Hacienda Norte", 0.9, &[[-760.0, -1700.0], [-1100.0, -1750.0], [-1500.0, -1700.0]]),
        track("Mirador", 0.8, &[[1230.0, -930.0], [1330.0, -1080.0], [1250.0, -1300.0], [900.0, -1500.0]]),
        track("Paso del Cóndor", 1.0, &[[1360.0, 860.0], [1470.0, 1080.0], [1400.0, 1350.0], [1130.0, 1540.0]]),
        track("Quebrada Seca", 0.9, &[[640.0, 1790.0], [580.0, 1940.0], [620.0, 2100.0], [500.0, 2450.0]]),
        track("Las Cabras", 1.0, &[[-1400.0, -520.0], [-1450.0, -700.0], [-1500.0, -1000.0], [-1500.0, -1700.0]]),
        track("Selva", 1.0, &[[860.0, -1900.0], [1300.0, -2000.0], [1700.0, -1800.0]]),
        trail("Bajada de los Cóndores", &[[1750.0, -480.0], [1690.0, -560.0], [1600.0, -500.0], [1540.0, -600.0], [1480.0, -560.0], [1440.0, -680.0], [1370.0, -640.0], [1330.0, -740.0]]),
        trail("La Cabra", &[[-1950.0, -250.0], [-1890.0, -160.0], [-1800.0, -220.0], [-1730.0, -110.0], [-1630.0, -170.0], [-1540.0, -60.0], [-1440.0, -110.0]]),
        trail("Vuelta al Valle", &[[1640.0, 960.0], [1540.0, 1060.0], [1590.0, 1170.0], [1490.0, 1260.0], [1520.0, 1370.0], [1410.0, 1460.0]]),
    ]
}
