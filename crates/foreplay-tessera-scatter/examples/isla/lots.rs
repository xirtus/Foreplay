// SPDX-License-Identifier: MPL-2.0
//! Names and uses for the list of buildings that `foreplay_isla::town` hands to games.

use bevy_math::{DVec2, Vec2, Vec3Swizzles as _};
use foreplay_isla::town::{Draft, Site, Street, Use};
use foreplay_isla::{District, Isla, Quarter};
use foreplay_polyamour::skyline_street::TowerKind;

use crate::city::Stands;
use crate::land::unit;

const TREES: [&str; 24] = [
    "Araucaria", "Boldo", "Canelo", "Peumo", "Quillay", "Maitén", "Arrayán", "Ulmo", "Lenga", "Ñirre", "Coigüe", "Espino", "Pimiento", "Naranjo", "Olivo", "Higuera", "Granado", "Almendro", "Ceibo",
    "Jacaranda", "Palma", "Laurel", "Alerce", "Mañío",
];
const PEOPLE: [&str; 24] = [
    "Mistral", "Neruda", "Bello", "Parra", "Jara", "Huidobro", "Matta", "Bravo", "Lillo", "Barros", "Donoso", "Edwards", "Lagos", "Toesca", "Prat", "Condell", "Serrano", "Lastarria", "Bilbao", "Rojas",
    "Vial", "Cousiño", "Brunet", "Bombal",
];

/// Name of a street of a district's grid; `along` tells the long streets from the cross streets.
pub fn street_name(q: Quarter, along: bool, k: usize) -> String {
    let t = |i: usize| {
        let name = TREES[i % TREES.len()];
        if i >= TREES.len() { format!("{name} Sur") } else { name.to_owned() }
    };
    let p = |i: usize| {
        let name = PEOPLE[i % PEOPLE.len()];
        if i >= PEOPLE.len() { format!("{name} Sur") } else { name.to_owned() }
    };
    match (q, along) {
        (Quarter::NewYork, true) => format!("Calle {}", k + 40),
        (Quarter::NewYork, false) => format!("Avenida {}", ["Primera", "Segunda", "Tercera", "Cuarta", "Quinta", "Sexta"][k % 6]),
        (Quarter::SanFrancisco, true) => format!("Calle {}", t(k)),
        (Quarter::SanFrancisco, false) => format!("Subida {}", p(k)),
        (Quarter::OldEurope, true) => format!("Calle {}", p(k)),
        (Quarter::OldEurope, false) => format!("Bulevar {}", t(k)),
        (Quarter::Medina, true) => format!("Derb {}", t(k)),
        (Quarter::Medina, false) => format!("Zanqa {}", p(k)),
        (Quarter::Mosques, true) => format!("Pasaje {}", t(k)),
        (Quarter::Mosques, false) => format!("Callejón {}", p(k)),
        (Quarter::MainStreet, true) => ["Main Street".to_owned()].get(k.abs_diff(3)).cloned().unwrap_or_else(|| format!("{} Street", t(k))),
        (Quarter::MainStreet, false) => format!("{} Avenue", p(k)),
        (Quarter::Suburb, true) => format!("Paseo {}", t(k)),
        (Quarter::Suburb, false) => format!("Los {}", p(k)),
        (Quarter::BeachTown, true) => format!("Calle {}", t(k + 7)),
        (Quarter::BeachTown, false) => format!("Paseo {}", p(k + 7)),
        (Quarter::Farms, true) => format!("Camino {}", t(k)),
        (Quarter::Farms, false) => format!("Callejón {}", t(k + 12)),
    }
}

/// Which of a district's sets a house is from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Set {
    Row,
    Corner,
    Outskirts,
}

fn pick(r: f32, of: &[(f32, Use)], other: Use) -> Use {
    let mut left = r;
    for &(share, what) in of {
        if left < share {
            return what;
        }
        left -= share;
    }
    other
}

fn chance(at: DVec2) -> f32 {
    unit((at.x * 8.0).round() as i32 as u32 ^ ((at.y * 8.0).round() as i32 as u32).wrapping_mul(0x9e37_79b9))
}

/// What a house is most likely for.
pub fn house_use(q: Quarter, set: Set, kind: usize, floors: u8, at: DVec2) -> Use {
    use Use::{Bar, Clinic, Diner, Farm, Flats, Grocery, Hotel, House, Office, Shop, Workshop};
    let r = chance(at);
    match (q, set) {
        (Quarter::SanFrancisco, Set::Corner) => pick(r, &[(0.3, Grocery), (0.2, Bar), (0.2, Diner)], Shop),
        (Quarter::SanFrancisco, _) => if floors > 2 { Flats } else { House },
        // the last four kinds are the London terraces
        (Quarter::OldEurope, _) if kind >= 11 => House,
        (Quarter::OldEurope, _) => pick(r, &[(0.10, Shop), (0.04, Grocery), (0.05, Bar), (0.06, Diner), (0.02, Hotel), (0.08, Office), (0.01, Clinic)], Flats),
        (Quarter::Medina | Quarter::Mosques, _) => pick(r, &[(0.08, Shop), (0.06, Workshop), (0.03, Grocery), (0.03, Diner), (0.02, Hotel)], House),
        (Quarter::MainStreet, Set::Row) => pick(r, &[(0.10, Bar), (0.14, Diner), (0.10, Grocery), (0.14, Office), (0.08, Workshop), (0.05, Hotel)], Shop),
        (Quarter::BeachTown, _) => pick(r, &[(0.08, Hotel), (0.05, Diner), (0.05, Bar)], House),
        (Quarter::Farms, _) => Farm,
        _ => House,
    }
}

pub fn landmark_use(id: &str) -> Use {
    match id {
        "sf_city_hall" | "transamerica_pyramid" | "reichstag" | "elizabeth_tower" | "federal_hall" | "rockefeller" | "chrysler" | "empire" => Use::Office,
        "painted_ladies" | "tighremt" | "log_cabin" => Use::House,
        "notre_dame" | "st_pauls" | "koutoubia" | "suleymaniye" | "shah_mosque" => Use::Church,
        "caravan_camp" => Use::Hotel,
        _ => Use::Park,
    }
}

pub fn tower(t: &Stands) -> Site {
    use TowerKind::{Apartments, Brownstone, Loft, Pencil, Tenement};
    let r = chance(t.centre);
    let what = match t.kind {
        Brownstone => Use::House,
        Tenement => pick(r, &[(0.10, Use::Diner), (0.08, Use::Grocery), (0.08, Use::Bar), (0.10, Use::Shop)], Use::Flats),
        Loft => pick(r, &[(0.35, Use::Workshop), (0.10, Use::Shop), (0.05, Use::Bar)], Use::Flats),
        Apartments | Pencil => Use::Flats,
        _ => pick(r, &[(0.10, Use::Hotel), (0.05, Use::Shop), (0.15, Use::Flats)], Use::Office),
    };
    Site { district: 0, what, model: format!("{:?}", t.kind).to_lowercase(), at: t.centre.as_vec2(), size: (t.half * 2.0).as_vec2(), yaw: None, floors: t.floors.min(255) as u8 }
}

/// The island's own roads and the trails with a name.
pub fn island_roads(book: &mut Draft, isla: &Isla) {
    for (r, name) in isla.map.land.routes.iter().zip(&isla.road_names) {
        let half = r.spec.half_width_m;
        // motorway, two-lane roads, tracks, trails
        let limit_kmh = if half > 10.0 { 110 } else if half > 4.0 { 60 } else if half > 2.0 { 30 } else { 0 };
        book.streets.push(Street { name: (*name).to_owned(), line: r.stations.iter().map(|s| s.center.xz()).collect(), width: half * 2.0, limit_kmh, walk: half < 10.0 });
    }
}

pub fn limit(d: &District) -> u8 {
    match d.quarter {
        Quarter::NewYork | Quarter::OldEurope | Quarter::SanFrancisco | Quarter::MainStreet => 50,
        Quarter::Medina | Quarter::Mosques => 10,
        _ => 30,
    }
}

pub fn narrow(line: &[DVec2]) -> Vec<Vec2> {
    line.iter().map(|p| p.as_vec2()).collect()
}
