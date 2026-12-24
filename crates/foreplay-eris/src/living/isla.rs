//! The shared island, as Eris needs it: `City::on(seed, &isla::plan().cut(150))`.

use crate::living::land::PlaceKind;
use crate::living::plan::{Lot, Plan, Way, Wild};
use bevy_math::Vec2;
use foreplay_isla::town::{self, Use};
use foreplay_isla::{DISTRICTS, Quarter};

/// Floor space of a home and of an office, stairs and walls included, in square metres.
const HOME: f32 = 120.0;
const OFFICE: f32 = 150.0;
/// The most of them in one building. The rest of a tower stands empty.
const MOST: u16 = 240;

/// What a home costs there, 1 for the usual.
fn worth(q: Quarter) -> f32 {
    match q {
        Quarter::NewYork => 1.7,
        Quarter::SanFrancisco => 1.4,
        Quarter::OldEurope => 1.3,
        Quarter::BeachTown => 1.2,
        Quarter::Suburb => 1.0,
        Quarter::Mosques | Quarter::MainStreet => 0.8,
        Quarter::Medina => 0.65,
        Quarter::Farms => 0.6,
    }
}

/// Middle and radius of an outline.
fn round(outline: &[Vec2]) -> (Vec2, f32) {
    let (mut sum, mut area) = (Vec2::ZERO, 0.0);
    for (i, &a) in outline.iter().enumerate() {
        let b = outline[(i + 1) % outline.len()];
        let part = a.perp_dot(b);
        sum += (a + b) * part;
        area += part;
    }
    let size = (area.abs() * 0.5 / std::f32::consts::PI).sqrt();
    (sum / (3.0 * area), size)
}

/// The island's junctions, roads, buildings and wild places. Lots keep their order, so
/// a lot's index here is its index in `foreplay_isla::town::town().lots`.
#[must_use]
pub fn plan() -> Plan {
    let town = town::town();
    let lots = town.lots.iter().map(|l| {
        let fits = |each: f32| {
            let per_floor = (l.size.x * l.size.y / each).floor().max(1.0);
            (per_floor as u16)
                .saturating_mul(l.floors.max(1).into())
                .min(MOST)
        };
        let (kind, spaces) = match l.what {
            Use::House => (PlaceKind::Home, 1),
            Use::Flats => (PlaceKind::Home, fits(HOME)),
            Use::Office => (PlaceKind::Office, fits(OFFICE)),
            // Food, things somebody makes, and services.
            Use::Shop => match l.id % 3 {
                0 => (PlaceKind::Grocery, 1),
                1 => (PlaceKind::Studio, 1),
                _ => (PlaceKind::Office, 1),
            },
            Use::Diner => (PlaceKind::Diner, 1),
            Use::Grocery => (PlaceKind::Grocery, 1),
            Use::Bar => (PlaceKind::Bar, 1),
            Use::Workshop => match l.id % 3 {
                0 => (PlaceKind::Garage, 1),
                _ => (PlaceKind::Mill, 1),
            },
            Use::Clinic => (PlaceKind::Clinic, 1),
            Use::Police => (PlaceKind::Police, 1),
            Use::Church => (PlaceKind::Chapel, 1),
            Use::College => (PlaceKind::College, 1),
            Use::Hotel => (PlaceKind::Hotel, 1),
            Use::Park => (PlaceKind::Park, 1),
            Use::Farm => (PlaceKind::Farm, 1),
        };
        Lot {
            name: l.address.clone(),
            kind,
            at: l.at,
            district: l.district.into(),
            spaces,
        }
    });
    let ways = town.roads.iter().map(|r| Way {
        ends: r.ends,
        line: r.line.clone(),
        limit: f32::from(r.limit_kmh) / 3.6,
        width: r.width,
    });
    let wilds = town.wilds.iter().filter_map(|w| {
        let (middle, size) = round(&w.outline);
        let (name, kind) = match w.kind {
            town::Wild::Woods => ("the woods", PlaceKind::Woods),
            town::Wild::Meadow => ("the meadow", PlaceKind::Meadow),
            town::Wild::Ridge => ("the ridge", PlaceKind::Ridge),
            town::Wild::FreshWater => ("the water", PlaceKind::Waterhole),
            town::Wild::Beach => return None,
        };
        // To water one goes only as far as the edge.
        let near = |a: &&Vec2, b: &&Vec2| a.length_squared().total_cmp(&b.length_squared());
        let at = match kind {
            PlaceKind::Waterhole => *w.outline.iter().min_by(near)?,
            _ => middle,
        };
        Some(Wild {
            name: name.into(),
            kind,
            at,
            size: size.clamp(20.0, 400.0),
        })
    });
    Plan {
        junctions: town.junctions.clone(),
        ways: ways.collect(),
        lots: lots.collect(),
        wilds: wilds.collect(),
        districts: DISTRICTS
            .iter()
            .map(|d| (d.name.into(), worth(d.quarter)))
            .collect(),
    }
}
