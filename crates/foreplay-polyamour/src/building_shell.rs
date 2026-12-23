// SPDX-License-Identifier: MPL-2.0
//! Whole buildings from polygon footprints (`foreplay-polyamour::building_shell`).
//!
//! Licensed under `MPL-2.0`.
//!
//! A footprint (any simple polygon, with courtyards) plus a [`BuildingSpec`] gives walls with
//! thickness and real holes for windows and doors, floors, trims and a roof from
//! [`crate::building_roof`]. Every part is a closed solid. Bays run through all storeys of a
//! wall, so openings line up by construction, and ids depend only on wall, storey and bay.
//!
//! Background: split grammars (Wonka et al. 2003, Mueller et al. 2006) and straight skeleton
//! roofs (Aichholzer and Aurenhammer 1996).

use crate::building_mesh::{
    BuildingMaterial as Mat, PartMesh, PartTag, point_inside, to_geo, triangulate_region,
};
use crate::building_openings::{
    OpeningHead, OpeningKind, OpeningSpec, WallFrame, opening_outline, opening_parts,
};
use crate::building_roof::{
    BuildingRoof, RoofEdgeClass, RoofPlan, RoofShape, offset_loops, outward_room, plan_roof,
};
use crate::geo_carry::{blank_like, carry_detail, import_column};
use crate::geo_detail::{AttrDomain, AttrValue, GeoDetail, GeoPrimKind, GroupDomain};
use crate::offset_events::{OffsetError, find_crossing, propagate, signed_area};
use bevy_math::{DVec2, DVec3};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Ready-made kinds of building.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum BuildingStyle {
    #[default]
    Cottage,
    Barn,
    Townhouse,
    CornerShop,
    Villa,
    Workshop,
    Chapel,
    OfficeBlock,
    Farmhouse,
}

impl BuildingStyle {
    pub const ALL: [Self; 9] = [
        Self::Cottage,
        Self::Barn,
        Self::Townhouse,
        Self::CornerShop,
        Self::Villa,
        Self::Workshop,
        Self::Chapel,
        Self::OfficeBlock,
        Self::Farmhouse,
    ];

    /// Lower-case name, also accepted in the `style` attribute of a footprint.
    pub fn name(self) -> &'static str {
        match self {
            Self::Cottage => "cottage",
            Self::Barn => "barn",
            Self::Townhouse => "townhouse",
            Self::CornerShop => "corner_shop",
            Self::Villa => "villa",
            Self::Workshop => "workshop",
            Self::Chapel => "chapel",
            Self::OfficeBlock => "office_block",
            Self::Farmhouse => "farmhouse",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|s| s.name() == name)
    }
}

/// One opening put at a chosen place instead of on the bay grid.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlacedOpening {
    /// Loop and edge as in the caller's outline.
    pub wall: (u32, u32),
    pub storey: u32,
    /// Distance of its centre from the start of the caller's edge.
    pub along: f64,
    pub spec: OpeningSpec,
}

/// Everything that shapes a building. Lengths in metres.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BuildingSpec {
    pub storeys: u32,
    pub ground_height: f64,
    pub storey_height: f64,
    /// Ground floor above the ground.
    pub plinth: f64,
    /// Walls go this far below the ground.
    pub foundation: f64,
    pub wall_thickness: f64,
    /// Outer wall face to the front of window and door frames.
    pub reveal: f64,
    /// Solid wall kept at each end.
    pub corner_pier: f64,
    /// Wanted bay width; bays stretch or shrink to fill the wall.
    pub bay_width: f64,
    pub ground: Option<OpeningSpec>,
    pub upper: Option<OpeningSpec>,
    /// Main door, on the middle bay of the entry wall.
    pub door: Option<OpeningSpec>,
    /// Window in gable walls that are high enough.
    pub gable_window: Option<OpeningSpec>,
    /// Edge of the outline with the door; `None` takes the longest.
    pub entry_edge: Option<u32>,
    /// Walls without openings (party walls): loop, edge.
    pub blind_edges: Vec<(u32, u32)>,
    /// Projecting base course.
    pub base_course: bool,
    /// Projecting band at each upper floor.
    pub belts: bool,
    /// Projection of the band under the roof, 0 for none.
    pub cornice: f64,
    /// Board over the ground floor of the entry wall.
    pub sign_board: bool,
    pub chimneys: u32,
    pub floors: bool,
    /// Steps up to a raised door.
    pub steps: bool,
    /// Segments of an arched head.
    pub arch_segments: u32,
    pub roof: BuildingRoof,
    /// Openings at chosen places. If there are any, the bay grid and `door` are not used.
    #[serde(default)]
    pub placed: Vec<PlacedOpening>,
    /// Holes in floors for stairs and shafts: floor number (0 = ground) and outline.
    #[serde(default)]
    pub floor_holes: Vec<(u32, Vec<[f64; 2]>)>,
}

impl Default for BuildingSpec {
    fn default() -> Self {
        Self::preset(BuildingStyle::Cottage)
    }
}

impl BuildingSpec {
    pub fn preset(style: BuildingStyle) -> Self {
        use OpeningHead::{Pointed, Round, Segmental};
        let window = OpeningSpec::window;
        let base = Self {
            storeys: 1,
            ground_height: 2.7,
            storey_height: 2.7,
            plinth: 0.3,
            foundation: 0.5,
            wall_thickness: 0.32,
            reveal: 0.12,
            corner_pier: 0.6,
            bay_width: 2.6,
            ground: Some(OpeningSpec {
                shutters: true,
                ..window(1.0, 1.2, 0.85)
            }),
            upper: Some(window(0.9, 1.1, 0.8)),
            door: Some(OpeningSpec {
                panes: [2, 3],
                ..OpeningSpec::door(1.0, 2.1)
            }),
            gable_window: Some(OpeningSpec {
                head: Round,
                panes: [2, 1],
                ..window(0.7, 1.0, 0.45)
            }),
            entry_edge: None,
            blind_edges: Vec::new(),
            base_course: true,
            belts: false,
            cornice: 0.0,
            sign_board: false,
            chimneys: 1,
            floors: true,
            steps: true,
            arch_segments: 12,
            roof: BuildingRoof {
                shape: RoofShape::Gable { deg: 45.0 },
                ..Default::default()
            },
            placed: Vec::new(),
            floor_holes: Vec::new(),
        };
        match style {
            BuildingStyle::Cottage => base,
            BuildingStyle::Barn => Self {
                ground_height: 3.6,
                plinth: 0.1,
                bay_width: 3.4,
                ground: Some(window(0.8, 0.8, 1.7)),
                door: Some(OpeningSpec {
                    panes: [4, 1],
                    ..OpeningSpec::door(3.0, 2.9)
                }),
                gable_window: Some(OpeningSpec {
                    kind: OpeningKind::Door,
                    panes: [2, 1],
                    ..window(1.2, 1.5, 0.5)
                }),
                chimneys: 0,
                floors: false,
                steps: false,
                roof: BuildingRoof {
                    shape: RoofShape::Gambrel {
                        low_deg: 62.0,
                        high_deg: 28.0,
                        break_height: 2.4,
                    },
                    ..Default::default()
                },
                ..base
            },
            BuildingStyle::Townhouse => Self {
                storeys: 3,
                ground_height: 3.6,
                storey_height: 3.2,
                plinth: 0.68,
                bay_width: 2.3,
                ground: Some(OpeningSpec {
                    head: Segmental { rise: 0.16 },
                    ..window(1.1, 2.1, 0.7)
                }),
                upper: Some(OpeningSpec {
                    panes: [2, 3],
                    ..window(1.05, 1.9, 0.7)
                }),
                door: Some(OpeningSpec {
                    head: Round,
                    panes: [2, 2],
                    ..OpeningSpec::door(1.25, 2.75)
                }),
                belts: true,
                cornice: 0.28,
                chimneys: 2,
                roof: BuildingRoof {
                    shape: RoofShape::Mansard {
                        low_deg: 70.0,
                        high_deg: 18.0,
                        break_height: 2.5,
                    },
                    eaves: 0.15,
                    ..Default::default()
                },
                ..base
            },
            BuildingStyle::CornerShop => Self {
                storeys: 2,
                ground_height: 3.7,
                storey_height: 3.1,
                plinth: 0.05,
                bay_width: 3.3,
                ground: Some(OpeningSpec {
                    panes: [3, 1],
                    lintel: false,
                    awning: true,
                    ..window(2.5, 2.2, 0.55)
                }),
                upper: Some(OpeningSpec {
                    head: Segmental { rise: 0.14 },
                    ..window(1.15, 1.65, 0.8)
                }),
                door: Some(OpeningSpec {
                    lintel: false,
                    ..OpeningSpec::door(1.3, 2.75)
                }),
                belts: false,
                cornice: 0.32,
                sign_board: true,
                chimneys: 0,
                steps: false,
                roof: BuildingRoof {
                    shape: RoofShape::Flat { parapet: 0.9 },
                    ..Default::default()
                },
                ..base
            },
            BuildingStyle::Villa => Self {
                storeys: 2,
                ground_height: 3.2,
                storey_height: 2.9,
                plinth: 0.5,
                bay_width: 2.8,
                ground: Some(OpeningSpec {
                    head: Round,
                    panes: [2, 3],
                    ..window(1.2, 2.1, 0.45)
                }),
                upper: Some(OpeningSpec {
                    shutters: true,
                    panes: [2, 3],
                    ..window(1.0, 1.45, 0.75)
                }),
                door: Some(OpeningSpec {
                    head: Round,
                    panes: [2, 2],
                    ..OpeningSpec::door(1.4, 2.6)
                }),
                belts: true,
                roof: BuildingRoof {
                    shape: RoofShape::Hip { deg: 26.0 },
                    eaves: 0.7,
                    ..Default::default()
                },
                ..base
            },
            BuildingStyle::Workshop => Self {
                ground_height: 4.0,
                plinth: 0.05,
                bay_width: 3.0,
                ground: Some(OpeningSpec {
                    panes: [4, 2],
                    ..window(2.2, 1.3, 1.9)
                }),
                door: Some(OpeningSpec {
                    panes: [3, 3],
                    ..OpeningSpec::door(2.6, 2.9)
                }),
                gable_window: None,
                chimneys: 0,
                floors: false,
                steps: false,
                roof: BuildingRoof {
                    shape: RoofShape::Shed { deg: 12.0 },
                    eaves: 0.35,
                    ..Default::default()
                },
                ..base
            },
            BuildingStyle::Chapel => Self {
                ground_height: 4.6,
                plinth: 0.34,
                wall_thickness: 0.5,
                reveal: 0.2,
                corner_pier: 0.9,
                bay_width: 2.6,
                ground: Some(OpeningSpec {
                    head: Pointed { rise: 0.9 },
                    panes: [2, 4],
                    ..window(1.0, 2.9, 1.0)
                }),
                door: Some(OpeningSpec {
                    head: Pointed { rise: 0.85 },
                    panes: [2, 2],
                    ..OpeningSpec::door(1.7, 3.3)
                }),
                gable_window: Some(OpeningSpec {
                    head: Pointed { rise: 0.9 },
                    panes: [2, 3],
                    ..window(1.1, 2.1, 0.5)
                }),
                chimneys: 0,
                roof: BuildingRoof {
                    shape: RoofShape::Gable { deg: 56.0 },
                    eaves: 0.3,
                    ..Default::default()
                },
                ..base
            },
            BuildingStyle::OfficeBlock => Self {
                storeys: 8,
                ground_height: 4.2,
                storey_height: 3.4,
                plinth: 0.05,
                bay_width: 3.0,
                ground: Some(OpeningSpec {
                    panes: [2, 1],
                    sill: false,
                    lintel: false,
                    ..window(2.6, 3.2, 0.3)
                }),
                upper: Some(OpeningSpec {
                    panes: [2, 1],
                    lintel: false,
                    ..window(2.3, 2.1, 0.8)
                }),
                door: Some(OpeningSpec {
                    panes: [2, 1],
                    lintel: false,
                    ..OpeningSpec::door(2.4, 3.0)
                }),
                belts: true,
                chimneys: 0,
                steps: false,
                roof: BuildingRoof {
                    shape: RoofShape::Flat { parapet: 1.1 },
                    ..Default::default()
                },
                ..base
            },
            BuildingStyle::Farmhouse => Self {
                storeys: 2,
                ground: Some(OpeningSpec {
                    head: Segmental { rise: 0.12 },
                    ..window(1.1, 1.35, 0.8)
                }),
                chimneys: 2,
                roof: BuildingRoof {
                    shape: RoofShape::HalfHip {
                        deg: 42.0,
                        cut: 0.55,
                    },
                    eaves: 0.5,
                    ..Default::default()
                },
                ..base
            },
        }
    }

    /// Outline and settings for a parcel of the city rules, so that a lot can get a full shell.
    pub fn from_parcel(p: &foreplay_core::city_blocks::Parcel) -> (Vec<[f64; 2]>, Self) {
        use foreplay_core::city_facade::Style;
        let style = match p.style {
            Style::Harbor => BuildingStyle::CornerShop,
            Style::Brick => BuildingStyle::Townhouse,
            Style::ArtDeco | Style::Glass => BuildingStyle::OfficeBlock,
        };
        let mut spec = Self::preset(style);
        spec.storeys = u32::from(p.floors).max(1);
        // plan coordinates are (x, -z): seen from above with Y up
        let outline: Vec<[f64; 2]> = p
            .footprint
            .iter()
            .map(|c| [f64::from(c[0]), -f64::from(c[1])])
            .collect();
        let door = DVec2::new(f64::from(p.entrance.x), -f64::from(p.entrance.z));
        spec.entry_edge = (0..4u32).min_by(|&a, &b| {
            let far = |i: u32| {
                let (p, q) = (outline[i as usize], outline[(i as usize + 1) % 4]);
                ((DVec2::from(p) + DVec2::from(q)) * 0.5).distance(door)
            };
            far(a).total_cmp(&far(b)).then(a.cmp(&b))
        });
        (outline, spec)
    }
}

/// Why a building could not be made. Each message says what to change.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum BuildingError {
    #[error("footprint: {0}")]
    Outline(#[from] OffsetError),
    #[error("building parameter '{name}' is {value}; use {range}")]
    BadParam {
        name: &'static str,
        value: String,
        range: &'static str,
    },
    #[error("footprint {prim} cannot be built: {source}; fix that polygon or remove it")]
    AtPrim {
        prim: usize,
        source: Box<BuildingError>,
    },
    #[error(
        "the input has no closed polygon that is visible from above; draw footprints on the ground plane (X and Z)"
    )]
    NoFootprint,
}

/// Finished building and what had to give way on the way there.
#[derive(Clone, Debug, PartialEq)]
pub struct Building {
    pub mesh: PartMesh,
    pub openings: usize,
    pub wall_thickness: f64,
    pub notes: Vec<String>,
}

const MAX_EDGES: usize = 256;
const MAX_LOOPS: usize = 16;

/// Id of the opening in one bay: loop, edge, storey and bay packed into bits.
pub fn opening_id(loop_index: usize, edge: usize, storey: usize, bay: usize) -> i32 {
    ((loop_index << 25) | (edge << 17) | (storey << 10) | bay) as i32
}

/// Id of a wall: loop * 1024 + edge, both as given by the caller.
pub fn wall_id(loop_index: usize, edge: usize) -> i32 {
    (loop_index * 1024 + edge) as i32
}

struct Hole {
    edge: usize,
    cell: usize,
    row: usize,
    outline: Vec<DVec2>,
    spec: OpeningSpec,
    room: f64,
    tag: PartTag,
}

impl BuildingSpec {
    fn check(&self) -> Result<(), BuildingError> {
        let bad = |name, value: String, range| Err(BuildingError::BadParam { name, value, range });
        if !(1..=127).contains(&self.storeys) {
            return bad("storeys", self.storeys.to_string(), "1 to 127");
        }
        for (name, v, lo, hi, range) in [
            ("ground_height", self.ground_height, 1.0, 50.0, "1 to 50 m"),
            ("storey_height", self.storey_height, 1.0, 50.0, "1 to 50 m"),
            ("plinth", self.plinth, 0.0, 20.0, "0 to 20 m"),
            ("foundation", self.foundation, 0.05, 50.0, "0.05 to 50 m"),
            (
                "wall_thickness",
                self.wall_thickness,
                0.05,
                5.0,
                "0.05 to 5 m",
            ),
            ("reveal", self.reveal, 0.0, 5.0, "0 to 5 m"),
            ("corner_pier", self.corner_pier, 0.0, 100.0, "0 to 100 m"),
            ("bay_width", self.bay_width, 0.5, 100.0, "0.5 to 100 m"),
            ("cornice", self.cornice, 0.0, 3.0, "0 to 3 m"),
            ("roof.eaves", self.roof.eaves, 0.0, 5.0, "0 to 5 m"),
            ("roof.rake", self.roof.rake, 0.0, 5.0, "0 to 5 m"),
            (
                "roof.thickness",
                self.roof.thickness,
                0.01,
                3.0,
                "0.01 to 3 m",
            ),
        ] {
            if !(v >= lo && v <= hi) {
                return bad(name, v.to_string(), range);
            }
        }
        for s in [&self.ground, &self.upper, &self.door, &self.gable_window]
            .into_iter()
            .flatten()
        {
            for (name, v) in [("opening width", s.width), ("opening height", s.height)] {
                if !(0.2..=50.0).contains(&v) {
                    return bad(name, v.to_string(), "0.2 to 50 m");
                }
            }
            if !(0.0..=50.0).contains(&s.sill_height) {
                return bad("sill_height", s.sill_height.to_string(), "0 to 50 m");
            }
            if let OpeningHead::Segmental { rise } | OpeningHead::Pointed { rise } = s.head
                && !(rise > 0.0 && rise <= 5.0)
            {
                return bad("arch rise", rise.to_string(), "more than 0 up to 5");
            }
        }
        for (name, v, hi) in [
            ("roof angle", self.roof_angles(), 89.0),
            ("parapet", [self.parapet(), 0.0], 20.0),
        ] {
            if let Some(v) = v.iter().find(|v| !(**v >= 0.0 && **v <= hi)) {
                return bad(name, v.to_string(), "0 to 89 degrees (parapet: 0 to 20 m)");
            }
        }
        Ok(())
    }

    fn parapet(&self) -> f64 {
        match self.roof.shape {
            RoofShape::Flat { parapet } => parapet,
            _ => 0.0,
        }
    }

    fn roof_angles(&self) -> [f64; 2] {
        match self.roof.shape {
            RoofShape::Flat { .. } => [0.0; 2],
            RoofShape::Shed { deg }
            | RoofShape::Hip { deg }
            | RoofShape::Gable { deg }
            | RoofShape::HalfHip { deg, .. } => [deg; 2],
            RoofShape::Gambrel {
                low_deg, high_deg, ..
            }
            | RoofShape::Mansard {
                low_deg, high_deg, ..
            } => [low_deg, high_deg],
        }
    }
}

/// Counter-clockwise outline and clockwise courtyards with the caller's edge numbers.
type Plan = (Vec<Vec<DVec2>>, Vec<Vec<usize>>);

fn clean_plan(outer: &[[f64; 2]], holes: &[Vec<[f64; 2]>]) -> Result<Plan, OffsetError> {
    let (mut loops, mut labels) = (Vec::new(), Vec::new());
    for (li, raw) in std::iter::once(outer)
        .chain(holes.iter().map(Vec::as_slice))
        .enumerate()
    {
        let p: Vec<DVec2> = raw.iter().map(|c| DVec2::from_array(*c)).collect();
        if let Some(point) = p.iter().position(|q| !q.is_finite()) {
            return Err(OffsetError::NotFinite {
                loop_index: li,
                point,
            });
        }
        let n = p.len();
        // points closer than a millimetre are one point
        let keep: Vec<usize> = (0..n)
            .filter(|&i| p[i].distance(p[(i + 1) % n]) > 1e-3)
            .collect();
        if keep.len() < 3 {
            return Err(OffsetError::TooFewPoints(li));
        }
        let mut q: Vec<DVec2> = keep.iter().map(|&i| p[i]).collect();
        let mut e = keep;
        let area = signed_area(&q);
        let size = q.iter().fold(0.0f64, |m, x| m.max(x.distance(q[0])));
        if area.abs() <= 1e-9 * size * size {
            return Err(OffsetError::ZeroArea(li));
        }
        if (area > 0.0) != (li == 0) {
            q.reverse();
            // edge k of the reversed ring is the old edge n - 2 - k
            e.reverse();
            e.rotate_left(1);
        }
        loops.push(q);
        labels.push(e);
    }
    let size = loops[0]
        .iter()
        .fold(0.0f64, |m, x| m.max(x.distance(loops[0][0])));
    if let Some((a, b)) = find_crossing(&loops, 1e-9 * size) {
        return Err(OffsetError::SelfIntersection {
            a: (a.0, labels[a.0][a.1]),
            b: (b.0, labels[b.0][b.1]),
        });
    }
    for (h, l) in loops.iter().enumerate().skip(1) {
        if !point_inside(l[0], loops[0].iter().copied()) {
            return Err(OffsetError::HoleOutside(h - 1));
        }
    }
    Ok((loops, labels))
}

/// Ring band round every wall: `section` lists (outwards, up) points of a closed profile.
fn band(m: &mut PartMesh, loops: &[Vec<DVec2>], section: &[[f64; 2]], room: f64, tag: PartTag) {
    let rings: Vec<Vec<Vec<DVec2>>> = section
        .iter()
        .map(|s| {
            let d = if s[0] > 0.0 { s[0] * room } else { s[0] };
            let dist: Vec<Vec<f64>> = loops.iter().map(|l| vec![d; l.len()]).collect();
            offset_loops(loops, &dist)
        })
        .collect();
    for l in 0..loops.len() {
        let solid: Vec<Vec<DVec3>> = rings
            .iter()
            .zip(section)
            .map(|(r, s)| r[l].iter().map(|p| p.extend(s[1])).collect())
            .collect();
        m.torus(&solid, tag);
    }
}

/// Builds one building. Plan coordinates are `(x, y)` with the ground at height 0; the outline
/// and courtyards may wind either way.
pub fn build_building(
    outer: &[[f64; 2]],
    holes: &[Vec<[f64; 2]>],
    spec: &BuildingSpec,
) -> Result<Building, BuildingError> {
    spec.check()?;
    let bad = |name, value: usize, range| BuildingError::BadParam {
        name,
        value: value.to_string(),
        range,
    };
    if holes.len() >= MAX_LOOPS {
        return Err(bad("courtyard count", holes.len(), "at most 15"));
    }
    if let Some(n) = std::iter::once(outer.len())
        .chain(holes.iter().map(Vec::len))
        .find(|n| *n > MAX_EDGES)
    {
        return Err(bad("corner count", n, "at most 256 per outline"));
    }
    let (loops, labels) = clean_plan(outer, holes)?;
    let mut notes = Vec::new();
    // ---- wall thickness that fits ----
    let unit: Vec<Vec<f64>> = loops.iter().map(|l| vec![1.0; l.len()]).collect();
    let first = propagate(&loops, &unit, 4.0 * spec.wall_thickness, true)?
        .event_times
        .first()
        .copied()
        .unwrap_or(f64::INFINITY);
    let t = spec.wall_thickness.min(0.45 * first);
    if t < spec.wall_thickness {
        notes.push(format!(
            "wall thickness reduced to {t:.3} m to fit the plan"
        ));
    }
    let offset = |d: f64| {
        let dist: Vec<Vec<f64>> = loops.iter().map(|l| vec![d; l.len()]).collect();
        offset_loops(&loops, &dist)
    };
    let inner = offset(-t);
    let reveal = spec.reveal.min(t - 0.08).max(0.0);
    let room = outward_room(
        &loops,
        &loops.iter().map(|l| vec![0.4; l.len()]).collect::<Vec<_>>(),
    )?;
    // ---- levels ----
    let storeys = spec.storeys as usize;
    let floor = |k: usize| {
        spec.plinth
            + if k == 0 {
                0.0
            } else {
                spec.ground_height + (k - 1) as f64 * spec.storey_height
            }
    };
    let eaves = floor(storeys);
    let parapet = spec.parapet();
    let mut levels = vec![-spec.foundation];
    levels.extend((0..storeys).map(|k| floor(k) - 0.04));
    levels.push(eaves);
    if parapet > 0.0 {
        levels.push(eaves + parapet);
    }
    // ---- entry ----
    let len = |l: usize, e: usize| loops[l][e].distance(loops[l][(e + 1) % loops[l].len()]);
    let entry = spec
        .entry_edge
        .and_then(|w| labels[0].iter().position(|&e| e == w as usize))
        .unwrap_or_else(|| {
            (0..loops[0].len())
                .max_by(|&a, &b| {
                    let q = |i| (len(0, i) * 1e4).round();
                    q(a).total_cmp(&q(b)).then(b.cmp(&a))
                })
                .unwrap_or(0)
        });
    let mut m = PartMesh::new();
    let mut hole_list: Vec<Hole> = Vec::new();
    // caller's edges that were turned round run the other way
    let turned: Vec<bool> = std::iter::once(outer)
        .chain(holes.iter().map(Vec::as_slice))
        .enumerate()
        .map(|(l, raw)| {
            let p: Vec<DVec2> = raw.iter().map(|c| DVec2::from_array(*c)).collect();
            (signed_area(&p) > 0.0) != (l == 0)
        })
        .collect();
    let mut frames: Vec<WallFrame> = Vec::new();
    let mut flat_labels: Vec<(usize, usize)> = Vec::new();
    // ---- walls: one solid ----
    let solid = m.face_count();
    // cuts per flat edge: distance along the wall
    let mut cuts: Vec<Vec<f64>> = Vec::new();
    for (l, lp) in loops.iter().enumerate() {
        let n = lp.len();
        for e in 0..n {
            let (a, b) = (lp[e], lp[(e + 1) % n]);
            let along = (b - a).normalize();
            let frame = WallFrame {
                origin: a,
                along,
                inward: along.perp(),
            };
            let label = labels[l][e];
            let flat = frames.len();
            frames.push(frame);
            flat_labels.push((l, label));
            let length = a.distance(b);
            let lo = spec
                .corner_pier
                .max((inner[l][e] - a).dot(along) + 0.05)
                .max(0.05);
            let hi = (length - spec.corner_pier.max(0.05))
                .min((inner[l][(e + 1) % n] - a).dot(along) - 0.05);
            let mut c = vec![0.0];
            let blind = spec.blind_edges.contains(&(l as u32, label as u32));
            let is_entry = l == 0 && e == entry;
            let least = 0.9;
            if !spec.placed.is_empty() {
                let near = ((inner[l][e] - a).dot(along) + 0.05).max(0.05);
                let far = (length - 0.05).min((inner[l][(e + 1) % n] - a).dot(along) - 0.05);
                place_openings(
                    spec,
                    (l, label),
                    flat,
                    (turned[l], length, near, far),
                    &floor,
                    &mut c,
                    &mut hole_list,
                    &mut notes,
                );
            } else if !blind && hi - lo >= least && t >= 0.1 {
                let bays = (((hi - lo) / spec.bay_width + 0.08).floor() as usize).clamp(1, 1023);
                let cell = (hi - lo) / bays as f64;
                c.extend((0..=bays).map(|i| lo + cell * i as f64));
                for row in 0..storeys {
                    let height = if row == 0 {
                        spec.ground_height
                    } else {
                        spec.storey_height
                    };
                    for bay in 0..bays {
                        let door = is_entry && row == 0 && bay == bays / 2 && spec.door.is_some();
                        let what = match (door, row) {
                            (true, _) => &spec.door,
                            (_, 0) => &spec.ground,
                            _ => &spec.upper,
                        };
                        let Some(o) = what else { continue };
                        let width = o.width.min(cell - 0.24);
                        let tall = o.height.min(height - 0.28 - o.sill_height);
                        if width < 0.35 || tall < 0.4 {
                            continue;
                        }
                        let mid = lo + cell * (bay as f64 + 0.5);
                        hole_list.push(Hole {
                            edge: flat,
                            cell: bay + 1,
                            row: row + 1,
                            outline: opening_outline(
                                mid,
                                floor(row) + o.sill_height,
                                width,
                                tall,
                                o.head,
                                spec.arch_segments,
                            ),
                            spec: o.clone(),
                            room: cell,
                            tag: PartTag::new(Mat::Wall, "reveal")
                                .wall(wall_id(l, label))
                                .storey(row as i32)
                                .opening(opening_id(l, label, row, bay)),
                        });
                    }
                }
            }
            c.push(length);
            cuts.push(c);
        }
    }
    if spec.placed.is_empty()
        && spec.door.is_some()
        && !hole_list.iter().any(|h| h.spec.kind == OpeningKind::Door)
    {
        notes.push("the entry wall is too short for a door".into());
    }
    // grid points: per loop, a ring of columns (corner, cuts...) times levels times two sides
    let rows = levels.len();
    let mut column: Vec<Vec<u32>> = Vec::new(); // per flat edge, first point of each column
    let mut flat = 0;
    for (l, lp) in loops.iter().enumerate() {
        let first_flat = flat;
        for e in 0..lp.len() {
            let f = &frames[flat];
            let c = &cuts[flat];
            let mut ids = Vec::with_capacity(c.len());
            for (i, u) in c[..c.len() - 1].iter().enumerate() {
                ids.push(m.points.len() as u32);
                let q = if i == 0 {
                    lp[e]
                } else {
                    f.at(*u, 0.0, 0.0).truncate()
                };
                let r = if i == 0 {
                    inner[l][e]
                } else {
                    f.at(*u, 0.0, t).truncate()
                };
                m.points.extend(levels.iter().map(|z| q.extend(*z)));
                m.points.extend(levels.iter().map(|z| r.extend(*z)));
            }
            column.push(ids);
            flat += 1;
        }
        for e in 0..lp.len() {
            let next = column[first_flat + (e + 1) % lp.len()][0];
            column[first_flat + e].push(next);
        }
    }
    let mut holes_at: Vec<Vec<usize>> = cuts
        .iter()
        .map(|c| vec![usize::MAX; c.len() * rows])
        .collect();
    // further holes in a cell that has one already (only with placed openings)
    let mut more: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
    for (i, h) in hole_list.iter().enumerate() {
        let slot = &mut holes_at[h.edge][h.cell * rows + h.row];
        if *slot == usize::MAX {
            *slot = i;
        } else {
            more.entry((h.edge, h.cell * rows + h.row))
                .or_default()
                .push(i);
        }
    }
    let side = rows as u32;
    for (edge, cols) in column.iter().enumerate() {
        let (l, label) = flat_labels[edge];
        let wall = wall_id(l, label);
        for cell in 0..cols.len() - 1 {
            let (a, b) = (cols[cell], cols[cell + 1]);
            for r in 0..rows - 1 {
                let storey = if r == 0 {
                    -1
                } else {
                    (r - 1).min(storeys) as i32
                };
                let outer_tag = if r == 0 {
                    PartTag::new(Mat::Base, "wall_base")
                } else if r > storeys {
                    PartTag::new(Mat::Wall, "parapet")
                } else {
                    PartTag::new(Mat::Wall, "wall_outer")
                }
                .wall(wall)
                .storey(storey);
                let inner_tag = PartTag {
                    material: Mat::WallInner,
                    part: "wall_inner",
                    ..outer_tag
                };
                let r = r as u32;
                let corner = [a + r, b + r, b + r + 1, a + r + 1];
                let h = holes_at[edge][cell * rows + r as usize];
                if h == usize::MAX {
                    m.add(&corner, outer_tag);
                    m.add(&[1, 0, 3, 2].map(|k: usize| corner[k] + side), inner_tag);
                    continue;
                }
                if let Some(others) = more.get(&(edge, cell * rows + r as usize)) {
                    let all: Vec<&Hole> = std::iter::once(&h)
                        .chain(others)
                        .map(|&i| &hole_list[i])
                        .collect();
                    let us = [cuts[edge][cell], cuts[edge][cell + 1]];
                    let zs = [levels[r as usize], levels[r as usize + 1]];
                    panel_with_holes(
                        &mut m,
                        &frames[edge],
                        (corner, side, t),
                        (us, zs),
                        &all,
                        [outer_tag, inner_tag],
                    );
                    continue;
                }
                let hole = &hole_list[h];
                let k = hole.outline.len() as u32;
                let base = m.points.len() as u32;
                for d in [0.0, t] {
                    let f = frames[edge];
                    m.points
                        .extend(hole.outline.iter().map(|p| f.at(p.x, p.y, d)));
                }
                for (shift, first, tag) in [(0, base, outer_tag), (side, base + k, inner_tag)] {
                    let c = corner.map(|i| i + shift);
                    let mut put = |ring: &[u32]| {
                        if shift == 0 {
                            m.add(ring, tag);
                        } else {
                            let r: Vec<u32> = ring.iter().rev().copied().collect();
                            m.add(&r, tag);
                        }
                    };
                    let p = |i: u32| first + i;
                    put(&[c[0], c[1], p(1), p(0)]);
                    put(&[c[1], c[2], p(2), p(1)]);
                    put(&[c[3], c[0], p(0), p(k - 1)]);
                    if k == 4 {
                        put(&[c[2], c[3], p(3), p(2)]);
                    } else {
                        let crown = 2 + (k - 3) / 2;
                        for i in 2..crown {
                            put(&[c[2], p(i + 1), p(i)]);
                        }
                        put(&[c[2], c[3], p(crown)]);
                        for i in crown..k - 1 {
                            put(&[c[3], p(i + 1), p(i)]);
                        }
                    }
                }
                for i in 0..k {
                    let j = (i + 1) % k;
                    m.add(&[base + i, base + j, base + k + j, base + k + i], hole.tag);
                }
            }
            let (ta, tb) = (a + side - 1, b + side - 1);
            m.add(
                &[ta, tb, tb + side, ta + side],
                PartTag::new(Mat::Wall, "wall_top").wall(wall),
            );
            m.add(
                &[b, a, a + side, b + side],
                PartTag::new(Mat::Base, "wall_foot").wall(wall),
            );
        }
    }
    m.finish_solid(solid);
    for h in &hole_list {
        opening_parts(
            &mut m,
            &frames[h.edge],
            &h.outline,
            &h.spec,
            reveal,
            h.room,
            h.tag,
        );
    }
    let mut openings = hole_list.len();
    // ---- bands ----
    if spec.base_course {
        let z = spec.plinth - 0.05;
        band(
            &mut m,
            &loops,
            &[
                [0.05, -spec.foundation],
                [0.05, z - 0.05],
                [-0.02, z],
                [-0.02, -spec.foundation],
            ],
            room,
            PartTag::new(Mat::Base, "base_course"),
        );
    }
    let ledge = |z: f64, h: f64, d: f64| [[d, z], [d, z + h], [-0.02, z + h], [-0.02, z]];
    if spec.belts {
        for k in 1..storeys {
            let tag = PartTag::new(Mat::Trim, "belt").storey(k as i32);
            band(
                &mut m,
                &loops,
                &ledge(floor(k) - 0.09, 0.16, 0.06),
                room,
                tag,
            );
        }
    }
    if spec.cornice > 0.0 {
        let d = spec.cornice;
        // a flat roof has its cornice at the roof deck, others right under the eaves
        let z = eaves - if parapet > 0.0 { 0.1 } else { 0.42 };
        band(
            &mut m,
            &loops,
            &[
                [d * 0.35, z],
                [d * 0.35, z + 0.14],
                [d * 0.7, z + 0.2],
                [d, z + 0.28],
                [d, z + 0.38],
                [-0.02, z + 0.38],
                [-0.02, z],
            ],
            room,
            PartTag::new(Mat::Trim, "cornice"),
        );
    }
    if spec.sign_board && cuts[entry].len() > 2 {
        let c = &cuts[entry];
        let (a, b) = (c[1], c[c.len() - 2]);
        let f = frames[entry];
        let z = floor(1) - 0.62;
        m.block(
            f.at(a, z, -0.09),
            f.along.extend(0.0) * (b - a),
            f.inward.extend(0.0) * 0.12,
            DVec3::Z * 0.5,
            PartTag::new(Mat::Fabric, "sign_board").wall(wall_id(0, labels[0][entry])),
        );
    }
    // ---- floors ----
    let pitched = parapet <= 0.0;
    let inner_tris = triangulate_region(&inner);
    let deck = |m: &mut PartMesh, z: f64, h: f64, top: PartTag| {
        let under = PartTag {
            material: Mat::WallInner,
            part: "ceiling",
            ..top
        };
        let mut cut = inner.clone();
        for (_, hole) in spec
            .floor_holes
            .iter()
            .filter(|(k, _)| *k as i32 == top.storey)
        {
            let mut p: Vec<DVec2> = hole.iter().map(|c| DVec2::from_array(*c)).collect();
            if signed_area(&p) > 0.0 {
                p.reverse();
            }
            cut.push(p);
        }
        let cut_tris;
        let (inner, inner_tris) = if cut.len() > inner.len() {
            cut_tris = triangulate_region(&cut);
            (&cut, &cut_tris)
        } else {
            (&inner, &inner_tris)
        };
        m.slab(
            inner,
            inner_tris,
            &|p| p.extend(z - h),
            &|p| p.extend(z),
            [top, under, under],
        );
    };
    if spec.floors {
        for k in 0..storeys + usize::from(pitched) {
            let tag = PartTag::new(Mat::Floor, "floor").storey(k as i32);
            deck(
                &mut m,
                floor(k) - if k == storeys { 0.02 } else { 0.0 },
                0.2,
                tag,
            );
        }
    }
    if parapet > 0.0 {
        deck(&mut m, eaves, 0.25, PartTag::new(Mat::Roof, "roof_top"));
        let z = eaves + parapet;
        let back = (t + 0.05).min(0.9 * first.min(1e6));
        band(
            &mut m,
            &loops,
            &[
                [0.06, z - 0.01],
                [0.06, z + 0.08],
                [-back, z + 0.08],
                [-back, z - 0.01],
            ],
            room,
            PartTag::new(Mat::Trim, "coping"),
        );
    }
    // ---- roof ----
    let mut roof = spec.roof.clone();
    // caller's edge numbers to ours
    roof.flush = roof
        .flush
        .iter()
        .filter_map(|&(l, e)| {
            let i = labels
                .get(l as usize)?
                .iter()
                .position(|&x| x == e as usize)?;
            Some((l, i as u32))
        })
        .collect();
    roof.edges = roof
        .edges
        .iter()
        .filter_map(|&(l, e, k)| {
            let i = labels
                .get(l as usize)?
                .iter()
                .position(|&x| x == e as usize)?;
            Some((l, i as u32, k))
        })
        .collect();
    let plan = plan_checked(&loops, &roof, entry, &mut notes)?;
    if let Some(plan) = plan {
        let s = &plan.surface;
        let th = roof.thickness;
        s.add_covering(&mut m, eaves + th, th, &|w| {
            flat_labels.get(w).map_or(-1, |&(l, e)| wall_id(l, e))
        });
        if roof.trims {
            s.add_trims(&mut m, eaves + th, th);
        }
        for (flat, f) in frames.iter().enumerate() {
            openings += usize::from(gable_wall(
                &mut m,
                &plan,
                spec,
                f,
                &cuts[flat],
                eaves,
                t,
                flat_labels[flat],
                storeys,
            ));
        }
        chimneys(&mut m, &plan, spec, eaves);
    }
    // ---- steps ----
    if spec.steps && spec.plinth >= 0.12 {
        for h in hole_list
            .iter()
            .filter(|h| h.spec.kind == OpeningKind::Door)
        {
            let f = frames[h.edge];
            let (a, b) = (h.outline[0].x - 0.3, h.outline[1].x + 0.3);
            let n = (spec.plinth / 0.18).ceil() as u32;
            let rise = spec.plinth / f64::from(n);
            for i in 0..n {
                let out = 0.7 + 0.28 * f64::from(i);
                let wide = 0.14 * f64::from(i);
                m.block(
                    f.at(a - wide, -0.2, -out),
                    f.along.extend(0.0) * (b - a + 2.0 * wide),
                    f.inward.extend(0.0) * (out + 0.02),
                    DVec3::Z * (0.2 + spec.plinth - rise * f64::from(i) - 0.004),
                    PartTag::new(Mat::Masonry, "step").wall(h.tag.wall),
                );
            }
        }
    }
    Ok(Building {
        mesh: m,
        openings,
        wall_thickness: t,
        notes,
    })
}

/// Puts the chosen openings of one wall into `holes` and cuts its columns around them.
/// `run` is whether the caller's edge runs the other way, the wall length and the usable range.
#[allow(clippy::too_many_arguments)]
fn place_openings(
    spec: &BuildingSpec,
    (l, label): (usize, usize),
    flat: usize,
    (turned, length, near, far): (bool, f64, f64, f64),
    floor: &dyn Fn(usize) -> f64,
    cuts: &mut Vec<f64>,
    holes: &mut Vec<Hole>,
    notes: &mut Vec<String>,
) {
    let margin = 0.06;
    let mut mine: Vec<Hole> = Vec::new();
    for (i, p) in spec.placed.iter().enumerate() {
        if p.wall != (l as u32, label as u32) {
            continue;
        }
        let row = p.storey as usize;
        let mid = if turned { length - p.along } else { p.along };
        let (a, b) = (
            mid - 0.5 * p.spec.width - margin,
            mid + 0.5 * p.spec.width + margin,
        );
        let height = if row == 0 {
            spec.ground_height
        } else {
            spec.storey_height
        };
        let top = p.spec.sill_height + p.spec.height;
        let clash = mine.iter().any(|h| {
            let (c, d) = (h.outline[0].x, h.outline[1].x);
            h.row == row + 1 && a < d && b > c
        });
        if row >= spec.storeys as usize || a < near || b > far || top > height - 0.05 || clash {
            notes.push(format!(
                "placed opening {i} was left out: it does not fit its wall or meets another one"
            ));
            continue;
        }
        mine.push(Hole {
            edge: flat,
            cell: 0,
            row: row + 1,
            outline: opening_outline(
                mid,
                floor(row) + p.spec.sill_height,
                p.spec.width,
                p.spec.height,
                p.spec.head,
                spec.arch_segments,
            ),
            spec: p.spec.clone(),
            room: p.spec.width + 0.2,
            tag: PartTag::new(Mat::Wall, "reveal")
                .wall(wall_id(l, label))
                .storey(row as i32)
                .opening(opening_id(l, label, row, i.min(1023))),
        });
    }
    // openings above each other share a column as wide as all of them
    mine.sort_by(|a, b| a.outline[0].x.total_cmp(&b.outline[0].x));
    let mut end = f64::MIN;
    for h in &mut mine {
        let (a, b) = (h.outline[0].x - margin, h.outline[1].x + margin);
        if a > end + 1e-6 {
            cuts.push(a);
            cuts.push(b);
            end = b;
        } else if b > end {
            end = b;
            if let Some(last) = cuts.last_mut() {
                *last = b;
            }
        }
        h.cell = cuts.len() - 2;
    }
    holes.append(&mut mine);
}

/// Wall panel between four grid points with several holes in it.
/// `grid` is the outer corners, the step to the inner ones and the wall thickness.
fn panel_with_holes(
    m: &mut PartMesh,
    f: &WallFrame,
    (corner, side, t): ([u32; 4], u32, f64),
    ([u0, u1], [z0, z1]): ([f64; 2], [f64; 2]),
    holes: &[&Hole],
    tags: [PartTag; 2],
) {
    let mut loops = vec![vec![
        DVec2::new(u0, z0),
        DVec2::new(u1, z0),
        DVec2::new(u1, z1),
        DVec2::new(u0, z1),
    ]];
    loops.extend(
        holes
            .iter()
            .map(|h| h.outline.iter().rev().copied().collect::<Vec<_>>()),
    );
    let tris = triangulate_region(&loops);
    for (d, shift, tag) in [(0.0, 0, tags[0]), (t, side, tags[1])] {
        let mut ids: Vec<u32> = corner.iter().map(|c| c + shift).collect();
        for h in holes {
            let base = m.points.len() as u32;
            ids.extend(base..base + h.outline.len() as u32);
            let ring: Vec<DVec3> = h.outline.iter().rev().map(|p| f.at(p.x, p.y, d)).collect();
            m.points.extend(ring);
        }
        for tri in &tris {
            let mut q = tri.map(|i| ids[i as usize]);
            if d > 0.0 {
                q.reverse();
            }
            m.add(&q, tag);
        }
        if d > 0.0 {
            continue;
        }
        // rims once the inner points are known: they follow the outer ones in the same order
        let count: u32 = holes.iter().map(|h| h.outline.len() as u32).sum();
        let mut at = ids[4];
        for h in holes {
            let k = h.outline.len() as u32;
            for i in 0..k {
                let j = (i + 1) % k;
                // stored backwards, so the ring already runs the way a rim needs
                m.add(&[at + j, at + i, at + count + i, at + count + j], h.tag);
            }
            at += k;
        }
    }
}

/// Plans the roof and checks that it covers its outline; falls back to simpler roofs on
/// outlines where the wanted one cannot be made.
fn plan_checked(
    loops: &[Vec<DVec2>],
    roof: &BuildingRoof,
    entry: usize,
    notes: &mut Vec<String>,
) -> Result<Option<RoofPlan>, OffsetError> {
    let covers = |p: &RoofPlan| {
        let want: f64 = p.outline.iter().map(|l| signed_area(l)).sum();
        let got: f64 = p
            .surface
            .faces
            .iter()
            .map(|f| {
                let ring: Vec<DVec2> = f
                    .ring
                    .iter()
                    .map(|&i| p.surface.points[i as usize].truncate())
                    .collect();
                signed_area(&ring)
            })
            .sum();
        (want - got).abs() <= 1e-6 * want.abs()
    };
    match plan_roof(loops, roof, entry) {
        Ok(None) => return Ok(None),
        Ok(Some(p)) if covers(&p) => {
            if p.surface.simplified {
                notes.push("the upper part of the roof was made flat".into());
            }
            return Ok(Some(p));
        }
        Err(e @ OffsetError::BadSlope { .. }) => return Err(e),
        Err(e) if !roof.edges.is_empty() => return Err(e),
        _ => {}
    }
    let deg = match roof.shape {
        RoofShape::Gambrel { high_deg, .. } | RoofShape::Mansard { high_deg, .. } => high_deg,
        RoofShape::Hip { deg } | RoofShape::Gable { deg } | RoofShape::HalfHip { deg, .. } => deg,
        _ => 30.0,
    };
    for (shape, name) in [
        (RoofShape::Hip { deg: deg.max(1.0) }, "hip"),
        (RoofShape::Flat { parapet: 0.0 }, "flat"),
    ] {
        let simple = BuildingRoof {
            shape,
            edges: Vec::new(),
            ..roof.clone()
        };
        if let Ok(Some(p)) = plan_roof(loops, &simple, entry)
            && covers(&p)
        {
            notes.push(format!(
                "the roof was changed to {name}: the outline does not allow the wanted shape"
            ));
            return Ok(Some(p));
        }
    }
    Err(OffsetError::NotConverged(0))
}

/// Fills the wall between its top and the roof. Returns whether it got a window.
#[allow(clippy::too_many_arguments)]
fn gable_wall(
    m: &mut PartMesh,
    plan: &RoofPlan,
    spec: &BuildingSpec,
    f: &WallFrame,
    cuts: &[f64],
    eaves: f64,
    t: f64,
    (l, label): (usize, usize),
    storeys: usize,
) -> bool {
    let len = *cuts.last().unwrap_or(&0.0);
    let sec = plan.surface.section(f.origin, f.origin + f.along * len);
    let peak = sec
        .iter()
        .copied()
        .fold(DVec2::ZERO, |a, b| if b.y > a.y + 1e-9 { b } else { a });
    if peak.y < 0.03 {
        return false;
    }
    let mut outline = vec![DVec2::new(0.0, eaves), DVec2::new(len, eaves)];
    for p in sec.iter().rev() {
        let end = p.x < 1e-6 || p.x > len - 1e-6;
        if !end || p.y > 2e-3 {
            outline.push(DVec2::new(p.x, eaves + p.y.max(2e-3)));
        }
    }
    if outline.len() < 3 {
        return false;
    }
    // With slanted neighbours the roof comes down behind the wall: stay thin there.
    let mut d = t;
    for u in [0.0, 0.25, 0.5, 0.75, 1.0] {
        let u = (u * len).clamp(1e-3, len - 1e-3);
        let here = |d: f64| plan.surface.height_at(f.at(u, 0.0, d).truncate());
        while d > 0.03 {
            match (here(0.0), here(d)) {
                (Some(a), Some(b)) if b < a - 0.6 * spec.roof.thickness => d *= 0.7,
                _ => break,
            }
        }
    }
    let tag = PartTag::new(Mat::Wall, "gable")
        .wall(wall_id(l, label))
        .storey(storeys as i32);
    // widest place for the window: the middle of the top run
    let top: Vec<f64> = sec
        .iter()
        .filter(|p| p.y > peak.y - 0.02)
        .map(|p| p.x)
        .collect();
    let mid = (top.iter().copied().fold(f64::MAX, f64::min)
        + top.iter().copied().fold(0.0, f64::max))
        * 0.5;
    let blind = spec.blind_edges.contains(&(l as u32, label as u32));
    let window = spec
        .gable_window
        .as_ref()
        .filter(|_| !blind && d >= 0.1)
        .and_then(|o| {
            let hole = opening_outline(
                mid,
                eaves + o.sill_height,
                o.width,
                o.height,
                o.head,
                spec.arch_segments,
            );
            let clear = crate::building_openings::inset_outline(&hole, -0.14);
            let fits = clear.iter().all(|p| {
                p.x > 0.0
                    && p.x < len
                    && sec.windows(2).any(|w| {
                        p.x >= w[0].x && p.x <= w[1].x && {
                            let k = (p.x - w[0].x) / (w[1].x - w[0].x).max(1e-12);
                            p.y < eaves + w[0].y + (w[1].y - w[0].y) * k
                        }
                    })
            });
            fits.then_some((hole, o))
        });
    let mut region = vec![outline];
    if let Some((h, _)) = &window {
        region.push(h.iter().rev().copied().collect());
    }
    let tris = triangulate_region(&region);
    m.slab(
        &region,
        &tris,
        &|p| f.at(p.x, p.y, d),
        &|p| f.at(p.x, p.y, 0.0),
        [
            tag,
            PartTag {
                material: Mat::WallInner,
                part: "wall_inner",
                ..tag
            },
            tag,
        ],
    );
    if let Some((h, o)) = &window {
        let tag = tag.opening(opening_id(l, label, storeys, 0));
        let reveal = spec.reveal.min(d - 0.08).max(0.0);
        opening_parts(m, f, h, o, reveal, o.width + 0.24, tag);
    }
    window.is_some()
}

fn chimneys(m: &mut PartMesh, plan: &RoofPlan, spec: &BuildingSpec, eaves: f64) {
    if spec.chimneys == 0 {
        return;
    }
    let s = &plan.surface;
    let at = |i: u32| s.points[i as usize];
    let ridge = s
        .classed_edges()
        .into_iter()
        .filter(|e| matches!(e.class, RoofEdgeClass::Ridge | RoofEdgeClass::Break))
        .max_by(|x, y| {
            let q = |e: &crate::building_roof::ClassedEdge| {
                let (a, b) = (at(e.a), at(e.b));
                (a.z.min(b.z) * 10.0 + a.distance(b)).to_bits()
            };
            q(x).cmp(&q(y)).then(y.a.cmp(&x.a))
        });
    let Some(e) = ridge else { return };
    let (a, b) = (at(e.a), at(e.b));
    let len = a.distance(b);
    if len < 1.5 {
        return;
    }
    let u = ((b - a) / len).truncate().normalize_or(DVec2::X);
    let v = u.perp();
    let top = eaves + spec.roof.thickness + s.top() + 0.75;
    for i in 0..spec.chimneys.min(8) {
        // first at one end, second at the other, more in between
        let k = match (i, spec.chimneys) {
            (0, _) => 0.0,
            (1, _) => 1.0,
            (i, n) => f64::from(i - 1) / f64::from(n - 1),
        };
        let along = 0.75 + (len - 1.5) * k;
        let c = a.truncate() + u * along;
        let mut box_at = |w: f64, d: f64, z: [f64; 2], tag: PartTag| {
            let o = c - u * (w * 0.5) - v * (d * 0.5);
            m.block(
                o.extend(z[0]),
                u.extend(0.0) * w,
                v.extend(0.0) * d,
                DVec3::Z * (z[1] - z[0]),
                tag,
            );
        };
        box_at(
            0.62,
            0.86,
            [eaves, top],
            PartTag::new(Mat::Masonry, "chimney"),
        );
        box_at(
            0.76,
            1.0,
            [top - 0.12, top],
            PartTag::new(Mat::Masonry, "chimney"),
        );
        for side in [-0.2, 0.2] {
            let o = c + v * side;
            let ring: Vec<DVec3> = (0..8)
                .map(|k| {
                    (o + DVec2::from_angle(f64::from(k) * std::f64::consts::FRAC_PI_4) * 0.12)
                        .extend(top - 0.01)
                })
                .collect();
            m.prism(
                &ring,
                DVec3::Z * 0.32,
                PartTag::new(Mat::RoofTrim, "chimney_pot"),
            );
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Graph operator
// ---------------------------------------------------------------------------------------------

/// Parameters of the `BuildingShell` operator.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BuildingShellParams {
    pub spec: BuildingSpec,
    /// Read `style` (text) and `storeys` (number) from each footprint polygon.
    pub read_attributes: bool,
}

/// Attributes and groups the operator writes itself.
const AUTHORED: [&str; 6] = [
    "material_id",
    "part",
    "wall_id",
    "storey",
    "opening_id",
    "building_id",
];

/// Turns every closed polygon of `src`, seen from above, into a building. A polygon inside
/// another one is its courtyard. The ground is the highest point of the polygon; walls reach
/// below its lowest. Primitive and detail data of the footprint go to all faces of the
/// building.
pub fn building_shell(
    src: &GeoDetail,
    p: &BuildingShellParams,
) -> Result<GeoDetail, BuildingError> {
    struct Foot {
        prim: usize,
        ring: Vec<[f64; 2]>,
        area: f64,
        ground: f64,
        low: f64,
    }
    let mut feet: Vec<Foot> = Vec::new();
    for (prim, kind) in src.primitives.iter().enumerate() {
        let GeoPrimKind::Polygon {
            vert_start,
            vert_count,
        } = kind
        else {
            continue;
        };
        let pts: Vec<_> = (0..*vert_count as usize)
            .map(|i| {
                src.point_position(src.vertex_point_ref(*vert_start as usize + i) as usize)
                    .as_dvec3()
            })
            .collect();
        let ring: Vec<[f64; 2]> = pts.iter().map(|q| [q.x, -q.z]).collect();
        let flat: Vec<DVec2> = ring.iter().map(|c| DVec2::from_array(*c)).collect();
        if let Some(point) = pts.iter().position(|q| !q.is_finite()) {
            return Err(BuildingError::AtPrim {
                prim,
                source: Box::new(
                    OffsetError::NotFinite {
                        loop_index: 0,
                        point,
                    }
                    .into(),
                ),
            });
        }
        let area = if flat.len() < 3 {
            0.0
        } else {
            signed_area(&flat).abs()
        };
        if area < 1e-4 {
            continue;
        }
        feet.push(Foot {
            prim,
            ring,
            area,
            ground: pts.iter().fold(f64::MIN, |a, q| a.max(q.y)),
            low: pts.iter().fold(f64::MAX, |a, q| a.min(q.y)),
        });
    }
    if feet.is_empty() {
        return if src.prim_count == 0 {
            Ok(src.clone())
        } else {
            Err(BuildingError::NoFootprint)
        };
    }
    // nesting: odd depth is a courtyard of the smallest polygon around it
    let boxes: Vec<[f64; 4]> = feet
        .iter()
        .map(|f| {
            f.ring
                .iter()
                .fold([f64::MAX, f64::MAX, f64::MIN, f64::MIN], |b, q| {
                    [
                        b[0].min(q[0]),
                        b[1].min(q[1]),
                        b[2].max(q[0]),
                        b[3].max(q[1]),
                    ]
                })
        })
        .collect();
    let hosts: Vec<Vec<usize>> = (0..feet.len())
        .into_par_iter()
        .map(|i| {
            let mut h: Vec<usize> = (0..feet.len())
                .filter(|&j| {
                    let (a, b) = (boxes[i], boxes[j]);
                    j != i
                        && feet[j].area > feet[i].area * (1.0 + 1e-6)
                        && b[0] <= a[0]
                        && b[1] <= a[1]
                        && b[2] >= a[2]
                        && b[3] >= a[3]
                        && feet[i].ring.iter().all(|q| {
                            point_inside(
                                DVec2::from_array(*q),
                                feet[j].ring.iter().map(|c| DVec2::from_array(*c)),
                            )
                        })
                })
                .collect();
            h.sort_by(|&a, &b| feet[a].area.total_cmp(&feet[b].area).then(a.cmp(&b)));
            h
        })
        .collect();
    let bodies: Vec<usize> = (0..feet.len())
        .filter(|&i| hosts[i].len() % 2 == 0)
        .collect();
    let attr = |name: &str, prim: usize| -> Option<AttrValue> {
        src.prim_attrs.get(name)?.get_value(prim, &src.interner)
    };
    let built: Vec<Result<(PartMesh, [f64; 3], Vec<String>), BuildingError>> = bodies
        .par_iter()
        .map(|&i| {
            let f = &feet[i];
            let mut spec = p.spec.clone();
            if p.read_attributes {
                if let Some(AttrValue::InternedStr(_, s)) = attr("style", f.prim)
                    && !s.is_empty()
                {
                    let style = BuildingStyle::from_name(&s).ok_or(BuildingError::BadParam {
                        name: "style",
                        value: s,
                        range: "cottage, barn, townhouse, corner_shop, villa, workshop, chapel, office_block or farmhouse",
                    });
                    spec = BuildingSpec::preset(style.map_err(|e| BuildingError::AtPrim {
                        prim: f.prim,
                        source: Box::new(e),
                    })?);
                }
                let n = match attr("storeys", f.prim) {
                    Some(AttrValue::I32(v)) => i64::from(v),
                    Some(AttrValue::U32(v)) => i64::from(v),
                    Some(AttrValue::F32(v)) => v.round() as i64,
                    _ => 0,
                };
                if n > 0 {
                    spec.storeys = n.min(i64::from(u32::MAX)) as u32;
                }
            }
            spec.foundation += f.ground - f.low;
            // local zero keeps texture coordinates and roof planes precise far out
            let o = f.ring[0];
            let local = |r: &[[f64; 2]]| -> Vec<[f64; 2]> {
                r.iter().map(|q| [q[0] - o[0], q[1] - o[1]]).collect()
            };
            let holes: Vec<Vec<[f64; 2]>> = (0..feet.len())
                .filter(|&j| hosts[j].len() % 2 == 1 && hosts[j][0] == i)
                .map(|j| local(&feet[j].ring))
                .collect();
            build_building(&local(&f.ring), &holes, &spec)
                .map(|b| (b.mesh, [o[0], f.ground, -o[1]], b.notes))
                .map_err(|e| BuildingError::AtPrim {
                    prim: f.prim,
                    source: Box::new(e),
                })
        })
        .collect();
    let mut parts = Vec::with_capacity(built.len());
    let mut notes = Vec::new();
    let mut source: Vec<usize> = Vec::new();
    for (k, r) in built.into_iter().enumerate() {
        let (mesh, origin, n) = r?;
        source.extend(std::iter::repeat_n(feet[bodies[k]].prim, mesh.face_count()));
        notes.extend(n.into_iter().map(|n| format!("building {k}: {n}")));
        parts.push((mesh, origin));
    }
    let mut out = to_geo(&parts);
    for (name, col) in &src.prim_attrs {
        if AUTHORED.contains(&name.as_str()) || name == "fracture_piece_id" {
            continue;
        }
        let own = import_column(col, &src.interner, &mut out.interner);
        let mut dst = blank_like(&own, out.prim_count);
        for (f, &s) in source.iter().enumerate() {
            dst.copy_from(f, &own, s);
        }
        out.set_attr_interp_rule(
            AttrDomain::Primitive,
            name,
            src.get_attr_interp_rule(AttrDomain::Primitive, name),
        );
        out.prim_attrs.insert(name.clone(), dst);
    }
    for (name, g) in &src.prim_groups {
        for (f, &s) in source.iter().enumerate() {
            if g.contains(s) {
                out.set_group_member(GroupDomain::Prim, name, f, true);
            }
        }
        if let Some(g) = out.prim_groups.get_mut(name) {
            g.resize(out.prim_count);
        }
    }
    carry_detail(&mut out, src);
    crate::sop_kit::write_report(
        &mut out,
        &serde_json::json!({ "op": "BuildingShell", "buildings": parts.len(), "notes": notes }),
    );
    Ok(out)
}
