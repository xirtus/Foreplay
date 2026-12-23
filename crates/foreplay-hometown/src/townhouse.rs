// SPDX-License-Identifier: MPL-2.0
//! The plan of a brick town house: three floors and an attic between chimneys, windows in line
//! above each other. Its outside is laid by `render::brickwork`.

use crate::layout::Brief;
use crate::model::*;

/// Ground floor above the street, and floor to floor, metres.
pub const FLOOR: f64 = 0.9;
pub const STOREY: f64 = 3.275;
/// Front to back over the bricks.
pub const DEPTH: f64 = 23.0 * MODULE + 0.215;
/// Half a brick wall with plaster: from its face to its middle.
pub const HALF: f64 = 0.1138;

/// A header and a stretcher with their joints: the step in which the front grows.
pub const MODULE: f64 = 0.3375;
const FEWEST: f64 = 14.0;
const MOST: f64 = 42.0;
/// Narrowest and widest, between the middles of the side walls.
pub const WIDTHS: [f64; 2] = [FEWEST * MODULE + 0.215 - 2.0 * HALF, MOST * MODULE + 0.215 - 2.0 * HALF];

/// How the street front is divided.
#[derive(Clone, Debug, PartialEq)]
pub struct Front {
    /// Width in [`MODULE`]s.
    pub modules: u32,
    /// Middles of the windows, from the left corner of the brickwork.
    pub bays: Vec<f64>,
    /// Which of them is the front door on the ground floor.
    pub door: usize,
}

fn modules(width: f64) -> u32 {
    ((width + 2.0 * HALF - 0.215) / MODULE).round().clamp(FEWEST, MOST) as u32
}

fn bays(modules: u32) -> Vec<f64> {
    let w = f64::from(modules) * MODULE + 0.215;
    let gaps = ((w - 2.64) / 2.33).round().max(1.0);
    // set out to the centimetre, as a bricklayer would
    (0..=gaps as usize).map(|i| ((1.32 + (w - 2.64) * i as f64 / gaps) * 100.0).round() / 100.0).collect()
}

/// The front of a planned town house.
#[must_use]
pub fn front_of(b: &Building) -> Front {
    let (lo, hi, _) = b.extent();
    let modules = modules(hi[0] - lo[0]);
    let bays = bays(modules);
    let door = if b.seed % 3 == 2 { 0 } else { (bays.len() - 1) / 2 };
    Front { modules, bays, door }
}

/// The nearest town house that can be built.
#[must_use]
pub fn settle(b: &Brief) -> Brief {
    let n = modules(b.width);
    Brief {
        // no more front rooms than windows
        rooms: b.rooms.map(|r| r.min(2 * bays(n).len() as u32)),
        width: f64::from(n) * MODULE + 0.215 - 2.0 * HALF,
        depth: DEPTH - 2.0 * HALF,
        storeys: 3,
        storey_height: STOREY,
        layout: crate::layout::FloorLayout::Cellular,
        construction: Construction::TimberFrame,
        ..*b
    }
}

/// Moves the walls between front rooms from the windows to the piers between them.
pub(crate) fn part_rooms(b: &mut Building, s: usize) {
    let f = front_of(b);
    let w = b.extent().1[0];
    let rooms = &mut b.storeys[s].rooms;
    let mut at: Vec<f64> = rooms.iter().filter(|r| r.bounds().0[1] < 0.01).map(|r| r.bounds().1[0]).filter(|x| *x < w - 0.1).collect();
    at.sort_by(f64::total_cmp);
    if at.len() >= f.bays.len() {
        return;
    }
    let mut next = 0;
    for (n, x) in at.iter().enumerate() {
        // a pier each, and enough left for the walls to come
        let last = f.bays.len() - 1 - (at.len() - n);
        let pier = |k: usize| (f.bays[k] + f.bays[k + 1]) * 0.5 - HALF;
        let k = (next..=last).min_by(|&i, &j| (pier(i) - x).abs().total_cmp(&(pier(j) - x).abs())).unwrap_or(last);
        next = k + 1;
        for p in rooms.iter_mut().filter(|r| r.bounds().0[1] < 0.01).flat_map(|r| &mut r.outline) {
            if (p[0] - x).abs() < 1e-6 {
                p[0] = pier(k);
            }
        }
    }
}

/// Brick outside walls, with the front's windows and door where the brickwork has them.
pub(crate) fn wall_up(b: &mut Building, s: usize) {
    let f = front_of(b);
    for w in b.storeys[s].walls.iter_mut().filter(|w| w.is_exterior()) {
        w.assembly = WallAssembly::OldBrick;
        if (w.a[1] - w.b[1]).abs() > 1e-6 {
            // the neighbours stand here
            w.openings.clear();
            continue;
        }
        if w.a[1] > 0.01 {
            continue;
        }
        w.openings.clear();
        let (lo, hi) = (w.a[0].min(w.b[0]), w.a[0].max(w.b[0]));
        for (k, &bay) in f.bays.iter().enumerate() {
            let x = bay - HALF;
            if x < lo || x > hi {
                continue;
            }
            let door = s == 0 && k == f.door;
            let (sill, width, height) = match s {
                0 if door => (0.0, 1.25, 3.0),
                0 => (0.75, 1.1, 2.1),
                1 => (4.8 - FLOOR - STOREY, 1.1, 2.1),
                _ => (8.025 - FLOOR - 2.0 * STOREY, 1.1, 1.5),
            };
            w.openings.push(Opening {
                id: Id::of(&[w.id.0, k as u64]),
                style: if door { OpeningStyle::ExteriorDoor } else { OpeningStyle::DoubleHung },
                along: if w.a[0] < w.b[0] { x - w.a[0] } else { w.a[0] - x },
                width,
                sill,
                height,
                ..Default::default()
            });
        }
    }
}
