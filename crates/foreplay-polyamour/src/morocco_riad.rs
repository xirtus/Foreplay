// SPDX-License-Identifier: MPL-2.0
//! A courtyard house of old Fes (`dar`), with its insides (`foreplay-polyamour::morocco_riad`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Built the way such houses are described: blind outside walls, a bent entrance passage
//! (`skifa`) from the street door, an open court in the middle with a fountain, and on each side
//! of the court a long narrow room whose depth is set by the cedar beams that span it. Each room
//! opens to the court through one tall arched doorway with two big cedar leaves, between two
//! grilled windows. Tiled dados (`zellij`) run round the court at the foot of the walls, carved
//! plaster (`gebs`) frames the arches, painted cedar beams carry the floors, and an upper storey
//! looks down on the court over cedar balustrades. The roof is a walled terrace with stepped
//! merlons, and a little awning of green glazed tiles runs round the court at the eaves.
//!
//! Measures are those typical of Fes houses (Wikipedia, "Historic house architecture in Morocco",
//! and "Riad"): rooms about 3 m deep because cedar beams rarely span more, courts of 6 to 10 m,
//! a tall ground storey of 5 to 6 m and a lower upper storey. They are typical, not measured from
//! one house.
//!
//! Every part a mason, a tiler or a joiner would set is a piece: wall panels of each storey,
//! each floor tile, beam, board, spindle, grille bar, roof tile, merlon and cushion.

use crate::building_model::{BuildingModel, Storey, Stuff};
use crate::building_trim::soft_box;
use crate::classical::turned;
use crate::handmade_kit::{carpet_tint, cord, cushion, noise2, rug, slab, v2, v3, vessel, Rng};
use crate::landmark_set::{built, Landmark};
use crate::moorish_arch::{
    arch_band, arch_band_solid, merlon, muqarnas_cornice, opening, pierced, MoorishHead,
};
use crate::wall_layup::{whole, Core, Layup, Skin, Wall};
use bevy_math::{DMat3, DVec2, DVec3};
use std::f64::consts::{PI, TAU};

mod outside;
pub use outside::{ADDED, FRONT, RAW, SHUTTER};

/// Measures of the house, in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RiadSpec {
    pub seed: u64,
    /// Side of the open court, between the wall faces.
    pub court: f64,
    /// Inside depth of the rooms round the court (the span of the cedar beams).
    pub room: f64,
    /// Thickness of the court walls and of the outside walls.
    pub wall: f64,
    pub outer_wall: f64,
    /// Floor to floor of the ground storey and of the upper storey.
    pub ground_storey: f64,
    pub upper_storey: f64,
    /// Width of the big arched doorway in the middle of each side of the court.
    pub door: f64,
    /// Banquettes, rugs, tables and lanterns in the rooms.
    pub furnished: bool,
    /// The near version, made of what a demolition would find: brickwork walls in panels about
    /// a metre long under lime plaster in bay-wide panels, floor beds a bay long. The far
    /// version (false) keeps each storey of a wall as one piece.
    pub near: bool,
    /// Lived in for centuries: tops at many heights, rooms on the terrace, an upper room over the
    /// lane, windows of all sizes, steps along the wall. The street door looks to the lane at +Z.
    pub grown: bool,
    /// How much deeper the walls go into the ground, for a house on a slope.
    pub roots: f64,
}

impl Default for RiadSpec {
    fn default() -> Self {
        Self {
            seed: 5,
            court: 8.0,
            room: 3.0,
            wall: 0.55,
            outer_wall: 0.65,
            ground_storey: 5.6,
            upper_storey: 3.9,
            door: 2.6,
            furnished: true,
            near: false,
            grown: false,
            roots: 0.0,
        }
    }
}

impl RiadSpec {
    /// Half the outside width of the house.
    pub fn half(&self) -> f64 {
        self.court * 0.5 + self.wall + self.room + self.outer_wall
    }
    /// Uneven street ground the house stands on when none is given: falls gently to +Z.
    pub fn ground(&self, x: f64, z: f64) -> f64 {
        -0.035 * z + 0.012 * x + 0.10 * (noise2(x * 0.2, z * 0.2, self.seed) - 0.5)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RiadError {
    TooSmall,
}

impl std::error::Error for RiadError {}

impl std::fmt::Display for RiadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "the court, rooms or storeys are too small for the doorways"
        )
    }
}

/// One side of the court, as a frame: `u` along the side, `w` out from the middle of the court.
#[derive(Clone, Copy)]
struct Side {
    a: DVec3,
    n: DVec3,
}

impl Side {
    fn of(k: usize) -> Self {
        let n = [DVec3::Z, DVec3::X, -DVec3::Z, -DVec3::X][k % 4];
        Self {
            a: DVec3::Y.cross(n),
            n,
        }
    }
    fn p(&self, u: f64, y: f64, w: f64) -> DVec3 {
        self.a * u + DVec3::Y * y + self.n * w
    }
    fn turn(&self) -> DMat3 {
        DMat3::from_cols(self.a, DVec3::Y, self.n)
    }
}

fn rect(u0: f64, u1: f64, y0: f64, y1: f64) -> Vec<DVec2> {
    vec![v2(u0, y0), v2(u1, y0), v2(u1, y1), v2(u0, y1)]
}

fn moved(p: Vec<DVec2>, by: DVec2) -> Vec<DVec2> {
    p.into_iter().map(|q| q + by).collect()
}

fn top_of(p: &[DVec2]) -> f64 {
    p.iter().map(|q| q.y).fold(f64::MIN, f64::max)
}

/// Heights worked out once, all absolute.
struct Levels {
    /// Footing under the lowest ground, room floor, court floor, upper floor, roof terrace.
    foot: f64,
    floor: f64,
    court: f64,
    upper: f64,
    roof: f64,
}

/// The house on its own street ground.
pub fn fes_riad(s: &RiadSpec) -> Result<BuildingModel, RiadError> {
    riad_on(s, &|x, z| s.ground(x, z))
}

/// The house on ground of your own; `ground(x, z)` is the height of the land.
pub fn riad_on(s: &RiadSpec, ground: &dyn Fn(f64, f64) -> f64) -> Result<BuildingModel, RiadError> {
    if s.court < 4.0
        || s.room < 2.0
        || s.ground_storey < 3.5
        || s.upper_storey < 2.6
        || s.door > s.court * 0.5
    {
        return Err(RiadError::TooSmall);
    }
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let mut rng = Rng::new(s.seed);
    let o = s.half();
    let (lo, hi) = {
        let (mut lo, mut hi) = (f64::MAX, f64::MIN);
        for i in 0..=10 {
            for j in 0..=10 {
                let (x, z) = (
                    -o + 2.0 * o * i as f64 / 10.0,
                    -o + 2.0 * o * j as f64 / 10.0,
                );
                let g = ground(x, z);
                lo = lo.min(g);
                hi = hi.max(g);
            }
        }
        (lo, hi)
    };
    let floor = hi + 0.28;
    let upper = floor + s.ground_storey;
    let roof = upper + s.upper_storey;
    let lv = Levels {
        foot: lo - 0.45 - s.roots,
        floor,
        court: floor - 0.14,
        upper,
        roof,
    };

    let grown = s.grown.then(|| outside::Outside::of(s, &lv));

    // what carries the house to the ground bears; tiles, carving, doors and things in the
    // rooms hang on it
    walls(&mut m, &mut rng, s, &lv, grown.as_ref());
    m.bears = false;
    court(&mut m, &mut rng, s, &lv);
    m.bears = true;
    floors(&mut m, &mut rng, s, &lv);
    stair(&mut m, s, &lv);
    m.bears = false;
    roof_terrace(&mut m, &mut rng, s, &lv);
    doors_and_windows(&mut m, &mut rng, s, &lv, ground, grown.as_ref());
    if let Some(g) = &grown {
        g.build(&mut m, s, &lv);
        m.bears = false;
    }
    if s.furnished {
        for k in 0..4 {
            furnish(&mut m, &mut rng, s, &lv, Side::of(k), k);
        }
    }

    // storeys: inside faces of the outside walls, with the court as a hole
    let inner = o - s.outer_wall;
    let c = s.court * 0.5;
    let sq = |h: f64| vec![v2(-h, -h), v2(h, -h), v2(h, h), v2(-h, h)];
    for (elevation, height) in [
        (lv.floor, s.ground_storey),
        (lv.upper + 0.25, s.upper_storey),
    ] {
        let mut hole = sq(c);
        hole.reverse();
        m.storeys.push(Storey {
            outline: sq(inner),
            holes: vec![hole],
            elevation,
            height,
        });
    }
    Ok(m)
}

/// Where the arch of the upper gallery springs.
fn gallery_spring(s: &RiadSpec) -> f64 {
    let spring = (s.upper_storey * 0.55).max(1.9);
    if !s.grown {
        return spring;
    }
    // the arch ends under the roof beams: no parapet stands on this wall to hide it
    let rise = top_of(&opening(s.door * 0.86, 1.0, MoorishHead::LOBED)) - 1.0;
    spring.min(s.upper_storey - 0.45 - rise)
}

/// The court wall's big doorway and its two windows, on one storey.
fn court_openings(s: &RiadSpec, upper: bool) -> Vec<(Vec<DVec2>, f64)> {
    let side_u = (s.door * 0.5 + s.court * 0.5) * 0.5 + 0.1;
    if !upper {
        let spring = (s.ground_storey * 0.58).max(2.4);
        let door = opening(s.door, spring, MoorishHead::ALMOHAD);
        let win = opening(0.9, 1.25, MoorishHead::ROUND);
        vec![
            (door, 0.0),
            (moved(win.clone(), v2(-side_u, 1.55)), side_u),
            (moved(win, v2(side_u, 1.55)), side_u),
        ]
    } else {
        let spring = gallery_spring(s);
        let gallery = opening(s.door * 0.86, spring, MoorishHead::LOBED);
        let win = opening(0.72, 1.15, MoorishHead::ROUND);
        vec![
            (moved(gallery, v2(0.0, 0.25)), 0.0),
            (moved(win.clone(), v2(-side_u, 0.85)), side_u),
            (moved(win, v2(side_u, 0.85)), side_u),
        ]
    }
}

fn walls(m: &mut BuildingModel, rng: &mut Rng, s: &RiadSpec, lv: &Levels, grown: Option<&outside::Outside>) {
    let c = s.court * 0.5;
    let t = s.wall;
    let o = s.half();
    let inner = o - s.outer_wall;
    let mid_room = c + t + s.room * 0.5;
    let part_door = |y: f64| moved(opening(0.95, 2.0, MoorishHead::ROUND), v2(0.0, y));
    // a grown house brings the tops of its walls itself
    let (par_out, par_in) = if grown.is_some() { (0.0, 0.0) } else { (1.15, 0.85) };
    let mut layup = Layup::default();
    for k in 0..4 {
        let sd = Side::of(k);
        let even = k % 2 == 0;
        // ----- court walls with the partitions that carry on to the outside walls
        for (storey, y0, y1) in [(0, lv.foot, lv.upper), (1, lv.upper, lv.roof + par_in)] {
            let base = if storey == 0 { lv.floor } else { lv.upper };
            let mut holes: Vec<Vec<DVec2>> = court_openings(s, storey == 1)
                .into_iter()
                .map(|(h, _)| moved(h, v2(0.0, base - y0)))
                .collect();
            // the walls on the even sides run right through to the outside walls; the odd ones
            // stop at them, so each crossing is one wall's
            let spans: Vec<(f64, f64)> = if even {
                vec![(-inner, inner)]
            } else {
                vec![(-inner, -c - t), (-c, c), (c + t, inner)]
            };
            // doorways from the long rooms into the corner rooms, through the partitions
            let pd: Vec<Vec<DVec2>> = [-mid_room, mid_room]
                .iter()
                .map(|&u| {
                    moved(
                        part_door(base - y0 + if storey == 1 { 0.25 } else { 0.0 }),
                        v2(u, 0.0),
                    )
                })
                .collect();
            for (u0, u1) in spans {
                let outer = rect(u0, u1, 0.0, y1 - y0);
                let mut mine: Vec<Vec<DVec2>> = holes
                    .iter()
                    .chain(pd.iter())
                    .filter(|h| h.iter().all(|p| p.x > u0 + 0.05 && p.x < u1 - 0.05))
                    .cloned()
                    .collect();
                // the court openings only cut the court part
                if !even && (u0, u1) != (-c, c) {
                    mine.retain(|h| h.iter().all(|p| p.x.abs() > c + t));
                }
                m.tint = 0.0;
                m.storey = storey;
                let w = Wall {
                    outer: &outer,
                    holes: &mine,
                    thick: t,
                    at: sd.p(0.0, y0, c + t * 0.5),
                    turn: sd.turn(),
                    core: Core::brickwork(),
                    skins: [Some(Skin::lime(0.0)), Some(Skin::lime(0.0))],
                };
                if s.near {
                    layup.lay(m, rng, &w);
                } else {
                    whole(m, &w, Stuff::Plaster);
                }
            }
            holes.clear();
        }
        // ----- outside walls: blind but for small grilled windows above and the street door
        let (u0, u1) = if even { (-o, o) } else { (-inner, inner) };
        for (storey, y0, y1) in [(0, lv.foot, lv.upper), (1, lv.upper, lv.roof + par_out)] {
            let base = if storey == 0 { lv.floor } else { lv.upper };
            let mut holes = Vec::new();
            if let (1, Some(g)) = (storey, grown) {
                holes.extend(g.holes(k).into_iter().map(|h| moved(h, v2(0.0, base - y0))));
            } else if storey == 1 {
                for u in [-c * 0.55, c * 0.55] {
                    holes.push(moved(
                        opening(0.55, 0.75, MoorishHead::ROUND),
                        v2(u, base - y0 + 1.15),
                    ));
                }
            } else if k == 0 {
                // the street door opens into the corner room: the start of the bent passage
                holes.push(moved(
                    opening(1.25, 2.35, MoorishHead::ROUND),
                    v2(mid_room, base - y0),
                ));
                // and a slit high up for light in the passage
                if grown.is_none() {
                    holes.push(rect(
                        mid_room - 0.12,
                        mid_room + 0.12,
                        base - y0 + 3.6,
                        base - y0 + 4.3,
                    ));
                }
            } else if grown.is_none() {
                holes.push(rect(-0.14, 0.14, base - y0 + 3.4, base - y0 + 4.0));
            }
            m.tint = if grown.is_some() && k == 0 { FRONT } else { RAW };
            m.storey = storey;
            let outer = rect(u0, u1, 0.0, y1 - y0);
            let w = Wall {
                outer: &outer,
                holes: &holes,
                thick: s.outer_wall,
                at: sd.p(0.0, y0, o - s.outer_wall * 0.5),
                turn: sd.turn(),
                core: Core::brickwork(),
                skins: [Some(Skin::lime(0.0)), Some(Skin::lime(1.0))],
            };
            if s.near {
                layup.lay(m, rng, &w);
            } else {
                whole(m, &w, Stuff::Plaster);
            }
        }
        m.storey = 1;
        if grown.is_some() && k % 2 == 1 {
            continue; // neighbours stand there
        }
        // stepped merlons along the outside parapet
        let mer = m.shape(merlon(0.5, 0.55, 2, s.outer_wall * 0.7), Stuff::Plaster);
        let n = if grown.is_some() { 0 } else { ((u1 - u0) / 0.95).floor() as i32 };
        for i in 0..n {
            let u = u0 + (u1 - u0) * (i as f64 + 0.5) / n as f64;
            m.place(
                mer,
                sd.p(u, lv.roof + par_out - 0.002, o - s.outer_wall * 0.5),
                sd.turn(),
                DVec3::ONE,
            );
        }
        // cedar water spouts through the parapet at the roof
        m.tint = 0.0;
        for u in [-o * 0.45, o * 0.45] {
            let spout = soft_box(v3(-0.07, -0.07, -0.2), v3(0.07, 0.05, 0.55), 0.01);
            let id = m.shape(spout, Stuff::PaintedWood);
            m.place(id, sd.p(u, lv.roof + 0.12, o), sd.turn(), DVec3::ONE);
        }
    }
    m.tint = 0.0;
    m.storey = 0;
}

/// Court floor, fountain, zellij dados, carved plaster, cornices and the green tile awning.
fn court(m: &mut BuildingModel, rng: &mut Rng, s: &RiadSpec, lv: &Levels) {
    let c = s.court * 0.5;
    let fr = (s.court * 0.13).clamp(0.6, 1.4); // fountain basin radius
                                               // floor tiles: dished a little to the fountain, which takes the rain
    let tile = 0.25;
    let n = (s.court / tile).round() as i32;
    let step = s.court / n as f64;
    m.tint = 0.0;
    let variants: Vec<u32> = (0..4)
        .map(|i| {
            let th = 0.022 + 0.003 * i as f64;
            m.shape(
                soft_box(
                    v3(-step * 0.5 + 0.003, -th, -step * 0.5 + 0.003),
                    v3(step * 0.5 - 0.003, 0.0, step * 0.5 - 0.003),
                    0.003,
                ),
                Stuff::GlazedTile,
            )
        })
        .collect();
    m.tint = 3.0;
    for i in 0..n {
        for j in 0..n {
            let (x, z) = (-c + step * (i as f64 + 0.5), -c + step * (j as f64 + 0.5));
            let r = (x * x + z * z).sqrt();
            if r < fr + 0.32 {
                continue;
            }
            let dish = -0.035 * (1.0 - (r / (c * 1.42)).min(1.0));
            let tilt =
                DMat3::from_rotation_x(rng.pm(0.004)) * DMat3::from_rotation_z(rng.pm(0.004));
            m.place(
                variants[rng.below(4)],
                v3(x, lv.court + dish + rng.pm(0.0015), z),
                tilt,
                DVec3::ONE,
            );
        }
    }
    fountain(m, rng, fr, v3(0.0, lv.court, 0.0));

    let pier = 0.42;
    for k in 0..4 {
        let sd = Side::of(k);
        let face = c - 0.004; // court face of the wall, a hair proud
                              // ----- zellij dado on the court face: two panels either side of the doorway
        let dado = 1.35;
        for (u0, u1) in [
            (-c + pier, -s.door * 0.5 - 0.14),
            (s.door * 0.5 + 0.14, c - pier),
        ] {
            if u1 - u0 < 0.1 {
                continue;
            }
            m.tint = 0.0;
            m.once(
                at_side(
                    soft_box(v3(u0, 0.0, -0.025), v3(u1, dado, 0.0), 0.004),
                    sd,
                    v3(0.0, lv.floor, face),
                ),
                Stuff::GlazedTile,
            );
            // the blue border along the top
            m.tint = 1.0;
            m.once(
                at_side(
                    soft_box(v3(u0, dado, -0.03), v3(u1, dado + 0.09, 0.0), 0.006),
                    sd,
                    v3(0.0, lv.floor, face),
                ),
                Stuff::GlazedTile,
            );
            // and a band of carved plaster above it
            m.tint = 3.0;
            m.once(
                at_side(
                    soft_box(v3(u0, dado + 0.09, -0.02), v3(u1, dado + 0.42, 0.0), 0.004),
                    sd,
                    v3(0.0, lv.floor, face),
                ),
                Stuff::Plaster,
            );
        }
        // ----- tiled piers in the court's corners: zellij to the dado, carved plaster above
        let cu = c - pier * 0.5;
        let corner = sd.p(-cu, 0.0, cu);
        m.tint = 0.0;
        m.block(
            v3(corner.x - pier * 0.5, lv.court, corner.z - pier * 0.5),
            v3(
                corner.x + pier * 0.5,
                lv.floor + dado,
                corner.z + pier * 0.5,
            ),
            0.01,
            Stuff::GlazedTile,
        );
        m.tint = 1.0;
        m.block(
            v3(
                corner.x - pier * 0.5 - 0.01,
                lv.floor + dado,
                corner.z - pier * 0.5 - 0.01,
            ),
            v3(
                corner.x + pier * 0.5 + 0.01,
                lv.floor + dado + 0.09,
                corner.z + pier * 0.5 + 0.01,
            ),
            0.01,
            Stuff::GlazedTile,
        );
        m.tint = 0.0;
        // the pier itself bears: brick under its plaster in the near version
        m.bears = true;
        if s.near {
            // brick from the footing up, the tiles and plaster round it
            m.block(
                v3(
                    corner.x - pier * 0.5 + 0.03,
                    lv.foot,
                    corner.z - pier * 0.5 + 0.03,
                ),
                v3(
                    corner.x + pier * 0.5 - 0.03,
                    lv.upper - 0.5,
                    corner.z + pier * 0.5 - 0.03,
                ),
                0.01,
                Stuff::Brick,
            );
            m.bears = false;
            let (y0, y1, h) = (lv.floor + dado + 0.09, lv.upper - 0.5, pier * 0.5);
            for (lo, hi) in [
                (v3(-h, y0, -h), v3(h, y1, -h + 0.03)),
                (v3(-h, y0, h - 0.03), v3(h, y1, h)),
                (v3(-h, y0, -h + 0.03), v3(-h + 0.03, y1, h - 0.03)),
                (v3(h - 0.03, y0, -h + 0.03), v3(h, y1, h - 0.03)),
            ] {
                m.block(
                    lo + v3(corner.x, 0.0, corner.z),
                    hi + v3(corner.x, 0.0, corner.z),
                    0.006,
                    Stuff::Plaster,
                );
            }
        } else {
            m.block(
                v3(
                    corner.x - pier * 0.5,
                    lv.floor + dado + 0.09,
                    corner.z - pier * 0.5,
                ),
                v3(corner.x + pier * 0.5, lv.upper - 0.5, corner.z + pier * 0.5),
                0.015,
                Stuff::Plaster,
            );
        }
        m.bears = false;
        m.tint = 3.0;
        m.block(
            v3(
                corner.x - pier * 0.5 - 0.02,
                lv.upper - 0.5,
                corner.z - pier * 0.5 - 0.02,
            ),
            v3(
                corner.x + pier * 0.5 + 0.02,
                lv.upper - 0.12,
                corner.z + pier * 0.5 + 0.02,
            ),
            0.01,
            Stuff::Plaster,
        );

        // ----- carved plaster round each court arch, and a frieze over it
        for (storey, base) in [(0, lv.floor), (1, lv.upper)] {
            let ops = court_openings(s, storey == 1);
            for (i, (h, u)) in ops.iter().enumerate() {
                let w = h.iter().map(|p| p.x).fold(f64::MIN, f64::max)
                    - h.iter().map(|p| p.x).fold(f64::MAX, f64::min);
                let low = h.iter().map(|p| p.y).fold(f64::MAX, f64::min);
                let top = top_of(h);
                let head = if storey == 0 && i == 0 {
                    MoorishHead::ALMOHAD
                } else if i == 0 {
                    MoorishHead::LOBED
                } else {
                    MoorishHead::ROUND
                };
                let spring = match (storey, i) {
                    (0, 0) => (s.ground_storey * 0.58).max(2.4),
                    (1, 0) => gallery_spring(s),
                    (0, _) => 1.25,
                    _ => 1.15,
                };
                let band = if i == 0 { 0.32 } else { 0.16 };
                let x0 = if i == 0 {
                    0.0
                } else if i == 1 {
                    -u
                } else {
                    *u
                };
                let mut mesh = arch_band_solid(w, spring, head, band, 0.04);
                for v in &mut mesh.vertices {
                    v.pos[0] += x0 as f32;
                    v.pos[1] += low as f32;
                }
                m.tint = 3.0;
                m.once(
                    at_side(mesh, sd, v3(0.0, base, face - 0.02)),
                    Stuff::Plaster,
                );
                if i == 0 {
                    // a rectangular frame (alfiz) round the big arch, with carved spandrels
                    let fw = w * 0.5 + band + 0.12;
                    let ftop = (top + band + 0.18).min(
                        if storey == 0 {
                            s.ground_storey
                        } else {
                            s.upper_storey
                        } - 0.8,
                    );
                    for (a0, a1, b0, b1) in [
                        (-fw, -fw + 0.12, spring + low - 0.2, ftop),
                        (fw - 0.12, fw, spring + low - 0.2, ftop),
                        (-fw, fw, ftop - 0.12, ftop),
                    ] {
                        m.tint = 1.0;
                        m.once(
                            at_side(
                                soft_box(v3(a0, b0, -0.06), v3(a1, b1, 0.0), 0.01),
                                sd,
                                v3(0.0, base, face),
                            ),
                            Stuff::GlazedTile,
                        );
                    }
                }
            }
            // painted cedar beam and corbels at the head of each storey
            let head_y = if storey == 0 { lv.upper } else { lv.roof };
            m.tint = 1.0;
            m.once(
                at_side(
                    soft_box(v3(-c + pier, -0.42, -0.14), v3(c - pier, -0.12, 0.0), 0.012),
                    sd,
                    v3(0.0, head_y, face),
                ),
                Stuff::PaintedWood,
            );
            if storey == 0 {
                // two tiers of cedar muqarnas under the beam, stepping out into the court
                muqarnas_cornice(
                    m,
                    sd.p(c - pier, lv.upper - 0.42 - 2.0 * 0.16 * 0.8, face),
                    -sd.a,
                    s.court - 2.0 * pier,
                    2,
                    0.16,
                    0.06,
                    Stuff::PaintedWood,
                );
            }
        }
        // ----- green tile awning on cedar brackets, round the court at the roof
        awning(m, rng, s, lv, sd);
    }
    m.tint = 0.0;
}

/// The court fountain, as in the courts of Fes: a basin with a lobed rim, clad outside in zellij
/// and capped with marble, a tiled floor under the water; a turned marble shaft carrying a
/// fluted bowl and a smaller bowl above it; a bronze spout throwing a jet, and the water falling
/// from bowl to bowl in threads. `fr` is the basin's radius, `c` the middle of its foot.
fn fountain(m: &mut BuildingModel, rng: &mut Rng, fr: f64, c: DVec3) {
    let flat = DMat3::from_cols(DVec3::X, DVec3::NEG_Z, DVec3::Y); // a plate in XY lies flat, z up
    let lobed = |r: f64, lobes: f64, depth: f64, n: usize| -> Vec<DVec2> {
        (0..n)
            .map(|q| {
                let a = TAU * q as f64 / n as f64;
                // round lobes with sharp cusps between them, like the carved rims
                let k = (a * lobes * 0.5).sin().abs().powf(0.6);
                let rr = r * (1.0 - depth + depth * k);
                v2(rr * a.cos(), rr * a.sin())
            })
            .collect()
    };
    let n = 160;
    let lobes = 16.0;
    let mut hole = lobed(fr - 0.14, lobes, 0.05, n);
    hole.reverse();
    // the wall of the basin, plastered brick inside
    let wall = pierced(&lobed(fr, lobes, 0.05, n), &[hole.clone()], 0.38);
    m.tint = 0.0;
    let id = m.shape(wall, Stuff::Plaster);
    m.place(id, c + DVec3::Y * 0.19, flat, DVec3::ONE);
    // zellij cladding on the outside, with a blue band at the top
    let mut clad_in = lobed(fr - 0.005, lobes, 0.05, n);
    clad_in.reverse();
    let clad = pierced(&lobed(fr + 0.025, lobes, 0.05, n), &[clad_in.clone()], 0.30);
    let id = m.shape(clad, Stuff::GlazedTile);
    m.place(id, c + DVec3::Y * 0.15, flat, DVec3::ONE);
    m.tint = 1.0;
    let band = pierced(&lobed(fr + 0.03, lobes, 0.05, n), &[clad_in], 0.06);
    let id = m.shape(band, Stuff::GlazedTile);
    m.place(id, c + DVec3::Y * 0.33, flat, DVec3::ONE);
    // marble coping, overhanging a little both ways, with a rounded edge
    m.tint = 0.0;
    let mut cin = lobed(fr - 0.17, lobes, 0.05, n);
    cin.reverse();
    let coping = pierced(&lobed(fr + 0.06, lobes, 0.05, n), &[cin], 0.07);
    let id = m.shape(coping, Stuff::Marble);
    m.place(id, c + DVec3::Y * 0.405, flat, DVec3::ONE);
    // the tiled floor of the basin and the water over it
    m.tint = 1.0;
    let floor = pierced(&lobed(fr - 0.13, lobes, 0.05, n), &[], 0.03);
    let id = m.shape(floor, Stuff::GlazedTile);
    m.place(id, c + DVec3::Y * 0.03, flat, DVec3::ONE);
    m.tint = 0.0;
    let water = pierced(&lobed(fr - 0.142, lobes, 0.05, n), &[], 0.27);
    let id = m.shape(water, Stuff::Water);
    m.place(id, c + DVec3::Y * 0.18, flat, DVec3::ONE);
    // the shaft: a moulded base, a baluster, rings, and a cushion under the bowl
    let shaft = [
        v2(0.0, 0.0),
        v2(0.22, 0.0),
        v2(0.22, 0.06),
        v2(0.19, 0.08),
        v2(0.19, 0.12),
        v2(0.14, 0.16),
        v2(0.10, 0.22),
        v2(0.09, 0.30),
        v2(0.12, 0.40),
        v2(0.13, 0.46),
        v2(0.11, 0.52),
        v2(0.075, 0.58),
        v2(0.07, 0.66),
        v2(0.095, 0.68),
        v2(0.095, 0.71),
        v2(0.07, 0.73),
        v2(0.075, 0.80),
        v2(0.12, 0.86),
        v2(0.0, 0.86),
    ];
    let mut sm = turned(&shaft, 24);
    // fluting on the baluster
    for v in &mut sm.vertices {
        let (x, z) = (v.pos[0] as f64, v.pos[2] as f64);
        let y = v.pos[1] as f64;
        if y > 0.26 && y < 0.54 {
            let a = z.atan2(x);
            let k = 1.0 - 0.06 * (a * 12.0).cos().abs();
            v.pos[0] = (x * k) as f32;
            v.pos[2] = (z * k) as f32;
        }
    }
    m.once(at(sm, c + DVec3::Y * 0.03), Stuff::Marble);
    // the big bowl, its lip cut into scallops
    let big = scalloped(
        vessel(
            &[
                v2(0.08, 0.0),
                v2(0.30, 0.06),
                v2(0.50, 0.15),
                v2(0.56, 0.20),
                v2(0.58, 0.215),
            ],
            0.035,
            96,
        ),
        12.0,
        0.06,
        0.12,
    );
    m.once(at(big, c + DVec3::Y * 0.88), Stuff::Marble);
    m.once(
        at(
            turned(
                &[v2(0.0, 0.0), v2(0.53, 0.0), v2(0.53, 0.15), v2(0.0, 0.15)],
                48,
            ),
            c + DVec3::Y * 0.92,
        ),
        Stuff::Water,
    );
    // the upper shaft and the small bowl
    let up = [
        v2(0.0, 0.0),
        v2(0.07, 0.0),
        v2(0.05, 0.08),
        v2(0.045, 0.22),
        v2(0.065, 0.25),
        v2(0.04, 0.28),
        v2(0.05, 0.34),
        v2(0.0, 0.34),
    ];
    m.once(at(turned(&up, 16), c + DVec3::Y * 1.05), Stuff::Marble);
    let small = scalloped(
        vessel(
            &[
                v2(0.05, 0.0),
                v2(0.16, 0.04),
                v2(0.25, 0.10),
                v2(0.27, 0.12),
            ],
            0.025,
            72,
        ),
        8.0,
        0.07,
        0.06,
    );
    m.once(at(small, c + DVec3::Y * 1.37), Stuff::Marble);
    m.once(
        at(
            turned(
                &[v2(0.0, 0.0), v2(0.24, 0.0), v2(0.24, 0.09), v2(0.0, 0.09)],
                32,
            ),
            c + DVec3::Y * 1.39,
        ),
        Stuff::Water,
    );
    // a bronze spout and its jet, falling back into the small bowl
    m.once(
        at(
            turned(
                &[
                    v2(0.0, 0.0),
                    v2(0.03, 0.0),
                    v2(0.026, 0.06),
                    v2(0.012, 0.12),
                    v2(0.016, 0.14),
                    v2(0.0, 0.15),
                ],
                12,
            ),
            c + DVec3::Y * 1.47,
        ),
        Stuff::Bronze,
    );
    let jet: Vec<DVec3> = (0..=6)
        .map(|q| c + DVec3::Y * (1.6 + 0.16 * (q as f64 / 6.0)))
        .collect();
    m.tint = 1.0;
    m.once(cord(&jet, 0.006), Stuff::Water);
    // threads of water from the lips of both bowls
    for (r0, y0, y1, count) in [(0.27, 1.49, 1.07, 8), (0.58, 1.09, 0.45, 12)] {
        for q in 0..count {
            let a = TAU * (q as f64 + 0.5) / count as f64 + rng.pm(0.04);
            let d = v3(a.cos(), 0.0, a.sin());
            let path: Vec<DVec3> = (0..=8)
                .map(|t| {
                    let t = t as f64 / 8.0;
                    c + d * (r0 + 0.02 + 0.09 * t) + DVec3::Y * (y0 + (y1 - y0) * t * t)
                })
                .collect();
            m.once(cord(&path, 0.0045), Stuff::Water);
        }
    }
    m.tint = 0.0;
}

/// Cuts a turned bowl's lip into `n` round scallops `depth` deep (share of the radius), on the
/// part of the bowl above `from`.
fn scalloped(
    mut mesh: crate::building_pieces::PieceMesh,
    n: f64,
    depth: f64,
    from: f64,
) -> crate::building_pieces::PieceMesh {
    let top = mesh
        .vertices
        .iter()
        .map(|v| v.pos[1] as f64)
        .fold(f64::MIN, f64::max);
    for v in &mut mesh.vertices {
        let y = v.pos[1] as f64;
        if y > from {
            let (x, z) = (v.pos[0] as f64, v.pos[2] as f64);
            let a = z.atan2(x);
            let t = ((y - from) / (top - from)).clamp(0.0, 1.0);
            let k = 1.0 + depth * t * ((a * n * 0.5).sin().abs().powf(0.5) - 0.5);
            v.pos[0] = (x * k) as f32;
            v.pos[2] = (z * k) as f32;
        }
    }
    mesh
}

/// Moves a mesh by `by`.
fn at(mut mesh: crate::building_pieces::PieceMesh, by: DVec3) -> crate::building_pieces::PieceMesh {
    for v in &mut mesh.vertices {
        v.pos = (DVec3::from(v.pos.map(f64::from)) + by)
            .as_vec3()
            .to_array();
    }
    mesh
}

/// A mesh drawn in a side's frame (u, y, w) put into the house's frame, `by` in that frame too.
fn at_side(
    mut mesh: crate::building_pieces::PieceMesh,
    sd: Side,
    by: DVec3,
) -> crate::building_pieces::PieceMesh {
    // drawing z is the side's w: negative comes out of a court face into the court
    for v in &mut mesh.vertices {
        let p = DVec3::from(v.pos.map(f64::from));
        v.pos = sd
            .p(p.x + by.x, p.y + by.y, p.z + by.z)
            .as_vec3()
            .to_array();
        let n = DVec3::from(v.normal.map(f64::from));
        v.normal = (sd.a * n.x + DVec3::Y * n.y + sd.n * n.z)
            .as_vec3()
            .to_array();
    }
    mesh
}

fn awning(m: &mut BuildingModel, rng: &mut Rng, s: &RiadSpec, lv: &Levels, sd: Side) {
    let c = s.court * 0.5;
    let depth = 0.75;
    let fall = 0.42;
    let y = lv.roof + 0.05;
    // cedar brackets every metre
    m.tint = 1.0;
    let nb = (s.court / 1.0).round() as i32;
    let bracket = m.shape(
        soft_box(v3(-0.05, -0.35, 0.0), v3(0.05, 0.0, depth * 0.95), 0.01),
        Stuff::PaintedWood,
    );
    for i in 0..=nb {
        let u = -c + s.court * i as f64 / nb as f64;
        m.place(
            bracket,
            sd.p(u, y, c),
            DMat3::from_cols(-sd.a, DVec3::Y, -sd.n),
            DVec3::ONE,
        );
    }
    // a board deck, then barrel tiles: pans (concave) and covers (convex), in two courses
    let slope = (fall / depth).atan();
    let tile_len = 0.42;
    let pitch_w = 0.17;
    let pan = m.shape(barrel(tile_len, 0.085, 0.012, false), Stuff::GlazedTile);
    let cover = m.shape(barrel(tile_len, 0.07, 0.012, true), Stuff::GlazedTile);
    let n = (s.court / pitch_w).floor() as i32;
    m.tint = 2.0;
    // tile frame: x along the slope (into the court and down), y up off the roof, z along the side
    let along_slope = (-sd.n * slope.cos() - DVec3::Y * slope.sin()).normalize();
    let up = along_slope.cross(sd.a).normalize();
    let up = if up.y < 0.0 { -up } else { up };
    let turn = DMat3::from_cols(along_slope, up, along_slope.cross(up));
    for row in 0..2 {
        let start = sd.p(0.0, y + 0.02, c + 0.05) + along_slope * (row as f64 * (tile_len - 0.08));
        for i in 0..n {
            let u = -c + pitch_w * (i as f64 + 0.5) + (s.court - n as f64 * pitch_w) * 0.5;
            let wob = DMat3::from_rotation_x(rng.pm(0.02));
            m.place(pan, start + sd.a * u, turn * wob, DVec3::ONE);
            if i + 1 < n {
                m.place(
                    cover,
                    start + sd.a * (u + pitch_w * 0.5) + up * 0.045,
                    turn * wob,
                    DVec3::ONE,
                );
            }
        }
    }
    m.tint = 0.0;
}

/// A barrel tile along +X, `len` long, half-round of radius `r`, open side up for a pan (down
/// for a cover), tapering a little.
fn barrel(len: f64, r: f64, thick: f64, cover: bool) -> crate::building_pieces::PieceMesh {
    let rows: Vec<Vec<DVec3>> = (0..=6)
        .map(|i| {
            let t = i as f64 / 6.0;
            let rr = r * (1.0 - 0.12 * t);
            (0..=10)
                .map(|j| {
                    let a = PI * j as f64 / 10.0;
                    let (y, z) = if cover {
                        (a.sin() * rr, a.cos() * rr)
                    } else {
                        (-a.sin() * rr + rr, a.cos() * rr)
                    };
                    v3(t * len, y, z)
                })
                .collect()
        })
        .collect();
    slab(&rows, thick)
}

/// Floor tiles of the rooms, cedar beams and painted boards of the upper floor and the roof.
fn floors(m: &mut BuildingModel, rng: &mut Rng, s: &RiadSpec, lv: &Levels) {
    let c = s.court * 0.5;
    let t = s.wall;
    let inner = s.half() - s.outer_wall;
    // ground floor: a bed of earth and terracotta tiles in every room
    let tile = 0.30;
    let shapes: Vec<u32> = (0..3)
        .map(|i| {
            m.shape(
                soft_box(
                    v3(
                        -tile * 0.5 + 0.004,
                        -0.03 - 0.003 * i as f64,
                        -tile * 0.5 + 0.004,
                    ),
                    v3(tile * 0.5 - 0.004, 0.0, tile * 0.5 - 0.004),
                    0.004,
                ),
                Stuff::Terracotta,
            )
        })
        .collect();
    let foot = lv.foot;
    let lay = |m: &mut BuildingModel, rng: &mut Rng, x0: f64, x1: f64, z0: f64, z1: f64, y: f64| {
        let (nx, nz) = (
            ((x1 - x0) / tile).floor() as i32,
            ((z1 - z0) / tile).floor() as i32,
        );
        let (sx, sz) = ((x1 - x0) / nx as f64, (z1 - z0) / nz as f64);
        for i in 0..nx {
            for j in 0..nz {
                let (x, z) = (x0 + sx * (i as f64 + 0.5), z0 + sz * (j as f64 + 0.5));
                m.bears = false;
                m.place(
                    shapes[rng.below(3)],
                    v3(x, y + rng.pm(0.002), z),
                    DMat3::from_rotation_y(rng.pm(0.01)),
                    v3(sx / tile, 1.0, sz / tile),
                );
            }
        }
        // the bed of rammed earth and lime the tiles are set in, down to the footings, in
        // pieces about 3 m square
        m.bears = true;
        let (bx, bz) = (
            ((x1 - x0) / 3.0).ceil().max(1.0) as usize,
            ((z1 - z0) / 3.0).ceil().max(1.0) as usize,
        );
        for i in 0..bx {
            for j in 0..bz {
                let (a0, a1) = (
                    x0 + (x1 - x0) * i as f64 / bx as f64,
                    x0 + (x1 - x0) * (i + 1) as f64 / bx as f64,
                );
                let (b0, b1) = (
                    z0 + (z1 - z0) * j as f64 / bz as f64,
                    z0 + (z1 - z0) * (j + 1) as f64 / bz as f64,
                );
                m.block(v3(a0, foot, b0), v3(a1, y - 0.033, b1), 0.01, Stuff::Earth);
            }
        }
    };
    m.tint = 0.0;
    // the four long rooms and the four corner rooms
    let band = (c + t, inner);
    for k in 0..4 {
        let sd = Side::of(k);
        let (p0, p1) = (sd.p(-c, 0.0, band.0), sd.p(c, 0.0, band.1));
        lay(
            m,
            rng,
            p0.x.min(p1.x),
            p0.x.max(p1.x),
            p0.z.min(p1.z),
            p0.z.max(p1.z),
            lv.floor,
        );
        let (q0, q1) = (sd.p(c + t, 0.0, band.0), sd.p(inner, 0.0, band.1));
        lay(
            m,
            rng,
            q0.x.min(q1.x),
            q0.x.max(q1.x),
            q0.z.min(q1.z),
            q0.z.max(q1.z),
            lv.floor,
        );
        // a marble sill in the big doorway, a step up from the court
        m.tint = 0.0;
        m.once(
            at_side(
                soft_box(
                    v3(-s.door * 0.5, -0.16, -t * 0.5 - 0.02),
                    v3(s.door * 0.5, 0.0, t * 0.5 + 0.02),
                    0.012,
                ),
                sd,
                v3(0.0, lv.floor, c + t * 0.5),
            ),
            Stuff::Marble,
        );
    }
    // beams and boards over every room, for the upper floor and for the roof
    for (y, painted) in [(lv.upper, 1.0), (lv.roof, 0.0)] {
        m.storey = 1;
        for k in 0..4 {
            let sd = Side::of(k);
            // long room: beams span from the court wall to the outside wall
            let spacing = 0.42;
            let half_len = (inner - c - t) * 0.5 + 0.18;
            let beam_w = (inner + c + t) * 0.5;
            let n = (s.court / spacing).floor() as i32;
            m.tint = painted;
            let beam = m.shape(
                soft_box(v3(-0.08, -0.2, -half_len), v3(0.08, 0.0, half_len), 0.012),
                Stuff::PaintedWood,
            );
            for i in 0..n {
                let u = -c + s.court * (i as f64 + 0.5) / n as f64;
                let p = sd.p(u, y + rng.pm(0.006), beam_w);
                m.place(beam, p, sd.turn(), DVec3::ONE);
            }
            // painted boards across the beams: the ceiling below
            let nb = (s.room / 0.24).floor() as i32;
            // near: boards in lengths that end on a beam, about 2.7 m, joints staggered
            let lengths = if s.near { 3 } else { 1 };
            let piece = (2.0 * c + 0.2) / lengths as f64;
            let board = m.shape(
                soft_box(
                    v3(-piece * 0.5 + 0.002, 0.0, 0.0),
                    v3(piece * 0.5 - 0.002, 0.025, s.room / nb as f64 - 0.004),
                    0.003,
                ),
                Stuff::PaintedWood,
            );
            for j in 0..nb {
                let w = c + t + s.room * j as f64 / nb as f64;
                for l in 0..lengths {
                    let u = -c - 0.1 + piece * (l as f64 + 0.5);
                    m.place(board, sd.p(u, y, w), sd.turn(), DVec3::ONE);
                }
            }
            // corner room: beams the other way
            let corner_n = (s.room / spacing).floor() as i32;
            let cb = m.shape(
                soft_box(v3(-0.08, -0.2, -half_len), v3(0.08, 0.0, half_len), 0.012),
                Stuff::PaintedWood,
            );
            for i in 0..corner_n {
                let u = c + t + s.room * (i as f64 + 0.5) / corner_n as f64;
                if k == 3 && y < lv.roof - 0.1 {
                    continue; // the stair well
                }
                m.place(cb, sd.p(u, y, beam_w), sd.turn(), DVec3::ONE);
            }
            m.tint = 0.0;
            // the bed over the boards: earth for the roof terrace (falling outwards), a tiled
            // bed for the upper floor
            let (stuff, th) = if y > lv.upper + 0.1 {
                (Stuff::Adobe, 0.26)
            } else {
                (Stuff::Terracotta, 0.22)
            };
            // near: one bed a bay, about 3 m
            let bays = if s.near { 4 } else { 1 };
            for bay in 0..bays {
                let rows: Vec<Vec<DVec3>> = (0..=4)
                    .map(|j| {
                        let w = c + t + s.room * j as f64 / 4.0;
                        (bay * 8 / bays..=(bay + 1) * 8 / bays)
                            .map(|i| {
                                let u = -c - t
                                    + (s.court
                                        + 2.0 * t
                                        + if k == 3 && y < lv.roof - 0.1 {
                                            0.0
                                        } else {
                                            s.room
                                        })
                                        * i as f64
                                        / 8.0;
                                let fall = if stuff == Stuff::Adobe {
                                    -0.06 * (w - c - t) / s.room
                                } else {
                                    0.0
                                };
                                sd.p(
                                    u,
                                    y + 0.025 + th * 0.5 + fall + 0.004 * (noise2(u, w, 3) - 0.5),
                                    w,
                                )
                            })
                            .collect()
                    })
                    .collect();
                m.once(slab(&rows, th), stuff);
            }
        }
    }
    m.tint = 0.0;
    m.storey = 0;
}

fn roof_terrace(m: &mut BuildingModel, rng: &mut Rng, s: &RiadSpec, lv: &Levels) {
    // a few pots and a clothes line on the terrace
    let c = s.court * 0.5;
    let w = c + s.wall + s.room * 0.5;
    let pot = vessel(
        &[
            v2(0.1, 0.0),
            v2(0.2, 0.12),
            v2(0.22, 0.3),
            v2(0.15, 0.42),
            v2(0.16, 0.46),
        ],
        0.02,
        18,
    );
    let pot = m.shape(pot, Stuff::Terracotta);
    for (x, z) in [(w, w), (w - 0.6, w + 0.3), (-w, w * 0.4)] {
        m.place(
            pot,
            v3(x, lv.roof + 0.3, z),
            DMat3::from_rotation_y(rng.pm(PI)),
            DVec3::ONE,
        );
    }
    m.tint = 7.0;
    m.once(
        cord(
            &crate::handmade_kit::hang(
                v3(-w, lv.roof + 1.6, -w),
                v3(w * 0.3, lv.roof + 1.6, -w),
                0.12,
                12,
            ),
            0.006,
        ),
        Stuff::Rope,
    );
    m.tint = 0.0;
    for x in [-w, w * 0.3] {
        m.once(
            crate::handmade_kit::pole(
                v3(x, lv.roof + 0.25, -w),
                v3(x, lv.roof + 1.65, -w),
                0.025,
                rng.seed(),
            ),
            Stuff::Timber,
        );
    }
}

fn doors_and_windows(
    m: &mut BuildingModel,
    rng: &mut Rng,
    s: &RiadSpec,
    lv: &Levels,
    ground: &dyn Fn(f64, f64) -> f64,
    grown: Option<&outside::Outside>,
) {
    let c = s.court * 0.5;
    let t = s.wall;
    let o = s.half();
    let side_u = (s.door * 0.5 + c) * 0.5 + 0.1;
    for k in 0..4 {
        let sd = Side::of(k);
        // ----- the two big cedar leaves of the doorway, folded back into the room
        let spring = (s.ground_storey * 0.58).max(2.4);
        let leaf_w = s.door * 0.5;
        let leaf = leaf_mesh(leaf_w, spring, 0.07);
        m.tint = 1.0;
        let id = m.shape(leaf, Stuff::PaintedWood);
        for sg in [-1.0, 1.0] {
            let hinge = sd.p(sg * leaf_w, lv.floor + 0.005, c + t);
            let open: f64 = 2.75; // radians from closed: nearly folded back
            let closed = -sd.a * sg;
            let d = closed * open.cos() + sd.n * open.sin();
            let d = d.normalize();
            let z = d.cross(DVec3::Y);
            m.place(id, hinge, DMat3::from_cols(d, DVec3::Y, z), DVec3::ONE);
        }
        // ----- iron grilles in the ground floor windows
        m.tint = 0.0;
        let bar = m.shape(
            crate::building_trim::tube(&[v3(0.0, 0.0, 0.0), v3(0.0, 1.9, 0.0)], 0.012, 6),
            Stuff::WroughtIron,
        );
        let rail = m.shape(
            crate::building_trim::tube(&[v3(-0.45, 0.0, 0.0), v3(0.45, 0.0, 0.0)], 0.011, 6),
            Stuff::WroughtIron,
        );
        for su in [-side_u, side_u] {
            for i in 0..7 {
                let u = su - 0.36 + 0.12 * i as f64;
                m.place(
                    bar,
                    sd.p(u, lv.floor + 1.5, c + t * 0.5),
                    DMat3::IDENTITY,
                    DVec3::ONE,
                );
            }
            for yy in [1.9, 2.5, 3.0] {
                m.place(
                    rail,
                    sd.p(su, lv.floor + yy, c + t * 0.5),
                    sd.turn(),
                    DVec3::ONE,
                );
            }
            // a carved cedar screen in the upper window
            let screen = lattice(0.72, 2.0, 0.09, 0.03);
            m.tint = 0.0;
            m.once(
                at_side(screen, sd, v3(su, lv.upper + 0.85, c + t * 0.5)),
                Stuff::PaintedWood,
            );
        }
        // ----- cedar balustrade in the upper gallery opening
        let gw = s.door * 0.86;
        let y0 = lv.upper + 0.25;
        m.tint = 0.0;
        m.once(
            at_side(
                soft_box(v3(-gw * 0.5, 0.0, -0.07), v3(gw * 0.5, 0.08, 0.07), 0.01),
                sd,
                v3(0.0, y0, c + t * 0.5),
            ),
            Stuff::PaintedWood,
        );
        m.once(
            at_side(
                soft_box(v3(-gw * 0.5, 0.86, -0.08), v3(gw * 0.5, 0.95, 0.08), 0.015),
                sd,
                v3(0.0, y0, c + t * 0.5),
            ),
            Stuff::PaintedWood,
        );
        let sp = [
            v2(0.0, 0.0),
            v2(0.03, 0.0),
            v2(0.03, 0.06),
            v2(0.018, 0.1),
            v2(0.032, 0.25),
            v2(0.016, 0.4),
            v2(0.03, 0.55),
            v2(0.018, 0.7),
            v2(0.03, 0.72),
            v2(0.03, 0.78),
            v2(0.0, 0.78),
        ];
        let spindle = m.shape(turned(&sp, 10), Stuff::PaintedWood);
        let ns = (gw / 0.11).floor() as i32;
        for i in 0..ns {
            let u = -gw * 0.5 + gw * (i as f64 + 0.5) / ns as f64;
            m.place(
                spindle,
                sd.p(u, y0 + 0.08, c + t * 0.5),
                DMat3::from_rotation_y(rng.pm(PI)),
                DVec3::ONE,
            );
        }
        // ----- doors between the long rooms and the corner rooms
        let mid_room = c + t + s.room * 0.5;
        if k == 1 {
            // the passage turns here: a plain cedar door, half open
            let dl = leaf_mesh(0.95, 2.0, 0.06);
            m.tint = 0.0;
            let id = m.shape(dl, Stuff::PaintedWood);
            let hinge = sd.p(-c - t * 0.5, lv.floor + 0.005, mid_room - 0.475);
            let d = (sd.n * 1.0f64.cos() - sd.a * 1.0f64.sin()).normalize();
            m.place(
                id,
                hinge,
                DMat3::from_cols(d, DVec3::Y, d.cross(DVec3::Y)),
                DVec3::ONE,
            );
        }
        // ----- upper windows on the street: small and grilled
        if grown.is_some() {
            continue;
        }
        let id = m.shape(
            crate::building_trim::tube(&[v3(0.0, 0.0, 0.0), v3(0.0, 1.05, 0.0)], 0.01, 6),
            Stuff::WroughtIron,
        );
        for u in [-c * 0.55, c * 0.55] {
            for i in 0..4 {
                let uu = u - 0.18 + 0.12 * i as f64;
                m.place(
                    id,
                    sd.p(uu, lv.upper + 1.15, o - s.outer_wall * 0.5),
                    DMat3::IDENTITY,
                    DVec3::ONE,
                );
            }
        }
    }
    // ----- the street door: two cedar leaves with iron studs, a knocker, a carved frame and steps
    let sd = Side::of(0);
    let mid_room = c + t + s.room * 0.5;
    let leaf = leaf_mesh(0.62, 2.35, 0.09);
    m.tint = 1.0;
    let id = m.shape(leaf, Stuff::PaintedWood);
    for sg in [-1.0, 1.0] {
        let hinge = sd.p(
            mid_room + sg * 0.625,
            lv.floor + 0.005,
            o - s.outer_wall * 0.5,
        );
        let open: f64 = if sg < 0.0 { 0.35 } else { 1.3 };
        let d = (-sd.a * sg * open.cos() - sd.n * open.sin()).normalize();
        m.place(
            id,
            hinge,
            DMat3::from_cols(d, DVec3::Y, d.cross(DVec3::Y)),
            DVec3::ONE,
        );
    }
    m.tint = 0.0;
    let band = pierced(&arch_band(1.25, 2.35, MoorishHead::ROUND, 0.28), &[], 0.06);
    m.once(
        at_side(band, sd, v3(mid_room, lv.floor, o + 0.03)),
        Stuff::Sandstone,
    );
    let style = grown.map_or(0, |g| g.door);
    if style == 0 {
        // a frame of zellij round the door, with a blue border, standing out of the plaster
        // the frame comes down to the threshold either side and runs up past the crown of the
        // stone arch to the canopy, so it is drawn round the doorway rather than with it as a hole
        let way = opening(1.25 + 0.56, 2.35, MoorishHead::ROUND);
        let outline = crate::wall_layup::round_doorway(&rect(-1.25, 1.25, 0.0, 4.02), &way);
        m.tint = 0.0;
        m.once(
            at_side(
                crate::wall_layup::prism(&outline, 0.05),
                sd,
                v3(mid_room, lv.floor, o + 0.025),
            ),
            Stuff::GlazedTile,
        );
        m.tint = 1.0;
        for (a0, a1, b0, b1) in [
            (-1.35, -1.25, -0.02, 4.12),
            (1.25, 1.35, -0.02, 4.12),
            (-1.35, 1.35, 4.02, 4.12),
        ] {
            m.once(
                at_side(
                    soft_box(v3(a0, b0, 0.0), v3(a1, b1, 0.07), 0.006),
                    sd,
                    v3(mid_room, lv.floor, o),
                ),
                Stuff::GlazedTile,
            );
        }
    }
    if style != 1 {
        // a little roof of green tiles over the door on two carved cedar brackets
        m.tint = 1.0;
        let brk = m.shape(
            soft_box(v3(-0.07, -0.45, 0.0), v3(0.07, 0.0, 0.62), 0.015),
            Stuff::PaintedWood,
        );
        for u in [-1.15, 1.15] {
            m.place(
                brk,
                sd.p(mid_room + u, lv.floor + 4.15, o),
                sd.turn(),
                DVec3::ONE,
            );
        }
        m.once(
            at_side(
                soft_box(v3(-1.35, 0.0, 0.0), v3(1.35, 0.06, 0.68), 0.01),
                sd,
                v3(mid_room, lv.floor + 4.15, o),
            ),
            Stuff::PaintedWood,
        );
        let pan = m.shape(barrel(0.5, 0.085, 0.012, false), Stuff::GlazedTile);
        let cover = m.shape(barrel(0.5, 0.07, 0.012, true), Stuff::GlazedTile);
        let slope = 0.42f64;
        let along_slope = (sd.n * slope.cos() - DVec3::Y * slope.sin()).normalize();
        let up = sd.a.cross(along_slope).normalize();
        let up = if up.y < 0.0 { -up } else { up };
        let turn = DMat3::from_cols(along_slope, up, along_slope.cross(up));
        m.tint = 2.0;
        let n = 15;
        for i in 0..n {
            let u = -1.3 + 2.6 * (i as f64 + 0.5) / n as f64;
            let start = sd.p(mid_room + u, lv.floor + 4.42, o - 0.02);
            let wob = DMat3::from_rotation_x(rng.pm(0.03));
            m.place(pan, start, turn * wob, DVec3::ONE);
            if i + 1 < n {
                m.place(
                    cover,
                    start + sd.a * (1.3 / n as f64) + up * 0.045,
                    turn * wob,
                    DVec3::ONE,
                );
            }
        }
    }
    m.tint = 0.0;
    if grown.is_some() {
        m.bears = true;
        outside::landing(m, rng, s, lv, s.roots.min(2.8));
        return;
    }
    // steps down to the street, following the ground
    let g = ground(mid_room, o + 0.6);
    let mut y = lv.floor;
    let mut w = o;
    while y > g + 0.06 {
        let rise = ((y - g) / ((y - g) / 0.17).ceil()).max(0.06);
        let st = soft_box(
            v3(-0.85 + rng.pm(0.03), -(rise + 0.08) * 0.5, -0.17),
            v3(
                0.85 + rng.pm(0.03),
                (rise + 0.08) * 0.5 - rng.span(0.0, 0.015),
                0.17 + rng.pm(0.02),
            ),
            0.025,
        );
        let id = m.shape(st, Stuff::Sandstone);
        m.place(
            id,
            sd.p(mid_room, y - rise * 0.5 - 0.04, w + 0.17),
            sd.turn(),
            DVec3::ONE,
        );
        y -= rise;
        w += 0.32;
    }
}

/// A door leaf from its hinge along +X, `w` wide, `h` high, `th` thick: framed boards with
/// raised panels and a row of nail heads.
fn leaf_mesh(w: f64, h: f64, th: f64) -> crate::building_pieces::PieceMesh {
    let mut out = soft_box(v3(0.0, 0.0, -th * 0.5), v3(w, h, th * 0.5), 0.008);
    // raised, carved panels on both faces
    let rows = ((h - 0.3) / 0.55).floor().max(1.0) as i32;
    for side in [-1.0, 1.0] {
        for r in 0..rows {
            let y0 = 0.18 + r as f64 * (h - 0.3) / rows as f64;
            let y1 = y0 + (h - 0.3) / rows as f64 - 0.1;
            let z = side * th * 0.5;
            let (za, zb) = if side > 0.0 {
                (z - 0.005, z + 0.018)
            } else {
                (z - 0.018, z + 0.005)
            };
            crate::building_trim::join(
                &mut out,
                &soft_box(v3(0.1, y0, za), v3(w - 0.1, y1, zb), 0.012),
            );
        }
    }
    out
}

/// A carved cedar screen: a panel `w` by `h` pierced with a grid of small square holes, standing
/// on its foot, centred across.
fn lattice(w: f64, h: f64, cell: f64, th: f64) -> crate::building_pieces::PieceMesh {
    let outer = rect(-w * 0.5, w * 0.5, 0.0, h);
    let (nx, ny) = (
        ((w - 0.08) / cell).floor() as i32,
        ((h - 0.08) / cell).floor() as i32,
    );
    let (x0, y0) = (-(nx as f64) * cell * 0.5, (h - ny as f64 * cell) * 0.5);
    let mut holes = Vec::new();
    for i in 0..nx {
        for j in 0..ny {
            let (cx, cy) = (x0 + cell * (i as f64 + 0.5), y0 + cell * (j as f64 + 0.5));
            let r = cell * 0.32;
            // diamonds
            holes.push(vec![
                v2(cx, cy - r),
                v2(cx + r, cy),
                v2(cx, cy + r),
                v2(cx - r, cy),
            ]);
        }
    }
    pierced(&outer, &holes, th)
}

/// A turning stair round a plastered newel in the corner room of side 3.
fn stair(m: &mut BuildingModel, s: &RiadSpec, lv: &Levels) {
    let c = s.court * 0.5;
    let sd = Side::of(3);
    let mid = c + s.wall + s.room * 0.5;
    let centre = sd.p(mid, 0.0, mid);
    let rise_total = lv.upper + 0.27 - lv.floor;
    let n = (rise_total / 0.19).ceil() as i32;
    let rise = rise_total / n as f64;
    let per_turn = 12.0;
    let a = TAU / per_turn;
    let (r0, r1) = (0.17, s.room * 0.5 - 0.06);
    let wedge = |r0: f64, r1: f64, a: f64| -> Vec<DVec2> {
        let mut p = vec![v2(r0, 0.0)];
        for i in 0..=6 {
            let t = a * i as f64 / 6.0;
            p.push(v2(r1 * t.cos(), r1 * t.sin()));
        }
        p.push(v2(r0 * a.cos(), r0 * a.sin()));
        p
    };
    let tread = crate::building_trim::plate(&wedge(r0, r1, a * 1.04), -rise - 0.05, 0.0, 0.008);
    // the plate lies in XY; stand it flat: x stays, plate y -> -z, plate z -> y
    let flat = DMat3::from_cols(DVec3::X, DVec3::NEG_Z, DVec3::Y);
    let id = m.shape(tread, Stuff::Terracotta);
    for i in 0..n {
        let turn = DMat3::from_rotation_y(a * i as f64) * flat;
        m.place(
            id,
            centre + DVec3::Y * (lv.floor + rise * (i + 1) as f64),
            turn,
            DVec3::ONE,
        );
    }
    m.once(
        at(
            turned(
                &[
                    v2(0.0, 0.0),
                    v2(r0 + 0.02, 0.0),
                    v2(r0 + 0.02, rise_total + 1.0),
                    v2(0.0, rise_total + 1.0),
                ],
                12,
            ),
            centre + DVec3::Y * lv.floor,
        ),
        Stuff::Plaster,
    );
}

/// Banquettes along three walls of a long room, a rug, a low table set for tea and a brass
/// lantern on a chain.
fn furnish(m: &mut BuildingModel, rng: &mut Rng, s: &RiadSpec, lv: &Levels, sd: Side, k: usize) {
    let c = s.court * 0.5;
    let back = c + s.wall + s.room; // inside face of the outside wall
    let ends = c - 0.02;
    let f = lv.floor;
    let deep = 0.78;
    // banquette bases and mattresses along the back wall
    let n = ((2.0 * ends) / 1.9).floor().max(1.0) as i32;
    let seg = 2.0 * ends / n as f64;
    m.tint = 0.0;
    let base = m.shape(
        soft_box(
            v3(-seg * 0.5 + 0.01, 0.0, -deep * 0.5),
            v3(seg * 0.5 - 0.01, 0.2, deep * 0.5),
            0.02,
        ),
        Stuff::PaintedWood,
    );
    for i in 0..n {
        let u = -ends + seg * (i as f64 + 0.5);
        m.place(base, sd.p(u, f, back - deep * 0.5), sd.turn(), DVec3::ONE);
        m.tint = 6.0;
        let mat = m.shape(
            cushion(v3(seg - 0.04, 0.15, deep - 0.04), rng.seed()),
            Stuff::Cloth,
        );
        m.place(
            mat,
            sd.p(u, f + 0.27, back - deep * 0.5),
            sd.turn(),
            DVec3::ONE,
        );
        // back cushions against the wall
        let nb = (seg / 0.62).floor().max(1.0) as i32;
        for j in 0..nb {
            let uu = u - seg * 0.5 + seg * (j as f64 + 0.5) / nb as f64;
            let cu = m.shape(
                cushion(v3(seg / nb as f64 - 0.05, 0.42, 0.18), rng.seed()),
                Stuff::Cloth,
            );
            let lean = DMat3::from_axis_angle(sd.a, -0.18);
            m.place(
                cu,
                sd.p(uu, f + 0.56, back - 0.12),
                lean * sd.turn(),
                DVec3::ONE,
            );
        }
        m.tint = 0.0;
    }
    // banquettes at the two ends of the room
    let depth_avail = s.room - deep - 0.05;
    for sg in [-1.0, 1.0] {
        // short, so the doorways into the corner rooms stay free
        let len = (s.room * 0.5 - 0.5).clamp(0.5, depth_avail);
        let u = sg * (ends - deep * 0.5);
        let w = c + s.wall + 0.05 + len * 0.5;
        let turn = DMat3::from_cols(sd.n, DVec3::Y, sd.n.cross(DVec3::Y));
        let b = m.shape(
            soft_box(
                v3(-len * 0.5, 0.0, -deep * 0.5),
                v3(len * 0.5, 0.2, deep * 0.5),
                0.02,
            ),
            Stuff::PaintedWood,
        );
        m.place(b, sd.p(u, f, w), turn, DVec3::ONE);
        m.tint = 6.0;
        let mat = m.shape(
            cushion(v3(len - 0.04, 0.15, deep - 0.04), rng.seed()),
            Stuff::Cloth,
        );
        m.place(mat, sd.p(u, f + 0.27, w), turn, DVec3::ONE);
        m.tint = 0.0;
    }
    // a zellij dado on the back wall, behind the banquettes
    m.tint = 0.0;
    m.once(
        at_side(
            soft_box(v3(-ends, 0.0, -0.02), v3(ends, 1.2, 0.0), 0.004),
            sd,
            v3(0.0, f, back),
        ),
        Stuff::GlazedTile,
    );
    m.tint = 1.0;
    m.once(
        at_side(
            soft_box(v3(-ends, 1.2, -0.025), v3(ends, 1.29, 0.0), 0.005),
            sd,
            v3(0.0, f, back),
        ),
        Stuff::GlazedTile,
    );
    m.tint = 3.0;
    m.once(
        at_side(
            soft_box(v3(-ends, 1.29, -0.018), v3(ends, 1.6, 0.0), 0.004),
            sd,
            v3(0.0, f, back),
        ),
        Stuff::Plaster,
    );
    // fresh limewash over the rest of the back wall inside
    m.tint = 0.0;
    m.once(
        at_side(
            soft_box(
                v3(-ends, 1.6, -0.012),
                v3(ends, s.ground_storey - 0.25, 0.0),
                0.003,
            ),
            sd,
            v3(0.0, f, back),
        ),
        Stuff::Plaster,
    );
    // rug, a low round table, brass tray, tea pot and glasses
    let mid_w = c + s.wall + s.room * 0.5;
    let centre = sd.p(0.0, f, mid_w);
    // a Persian carpet: a medallion in one salon, blossoms in the next
    m.tint = carpet_tint(if sd.n.x.abs() > 0.5 { 1 } else { 0 }, rng.seed());
    let flat = |_x: f64, _z: f64| f;
    let (rw, rd) = if sd.n.x.abs() > 0.5 {
        (s.room * 0.6, s.court * 0.55)
    } else {
        (s.court * 0.55, s.room * 0.6)
    };
    m.once(
        rug(centre, rw, rd, rng.pm(0.04), &flat, rng.seed()),
        Stuff::Cloth,
    );
    m.tint = 1.0;
    let table = [
        v2(0.0, 0.0),
        v2(0.30, 0.0),
        v2(0.30, 0.04),
        v2(0.26, 0.06),
        v2(0.24, 0.30),
        v2(0.42, 0.32),
        v2(0.42, 0.36),
        v2(0.0, 0.36),
    ];
    m.once(
        at(turned(&table, 16), centre + sd.a * 0.4),
        Stuff::PaintedWood,
    );
    m.tint = 0.0;
    let tray = [
        v2(0.0, 0.0),
        v2(0.38, 0.0),
        v2(0.40, 0.025),
        v2(0.39, 0.03),
        v2(0.0, 0.012),
    ];
    let tc = centre + sd.a * 0.4 + DVec3::Y * 0.36;
    m.once(at(turned(&tray, 24), tc), Stuff::Bronze);
    let pot = vessel(
        &[
            v2(0.04, 0.0),
            v2(0.07, 0.03),
            v2(0.075, 0.08),
            v2(0.04, 0.13),
            v2(0.03, 0.17),
            v2(0.035, 0.19),
        ],
        0.004,
        16,
    );
    m.once(at(pot, tc + v3(0.05, 0.012, -0.08)), Stuff::Bronze);
    m.once(
        cord(
            &[
                tc + v3(0.11, 0.08, -0.08),
                tc + v3(0.2, 0.13, -0.08),
                tc + v3(0.24, 0.16, -0.08),
            ],
            0.008,
        ),
        Stuff::Bronze,
    );
    let glass = vessel(
        &[v2(0.022, 0.0), v2(0.026, 0.03), v2(0.03, 0.09)],
        0.002,
        14,
    );
    let g = m.shape(glass, Stuff::Glass);
    for i in 0..(3 + k % 3) {
        let a = TAU * i as f64 / 5.0 + 0.4;
        m.place(
            g,
            tc + v3(0.24 * a.cos(), 0.012, 0.24 * a.sin()),
            DMat3::IDENTITY,
            DVec3::ONE,
        );
    }
    // the lantern: a pierced brass body on a chain from a beam
    let top = lv.upper - 0.2;
    let lp = centre + DVec3::Y * 2.1;
    m.once(
        cord(&[v3(lp.x, top, lp.z), v3(lp.x, lp.y + 0.62, lp.z)], 0.006),
        Stuff::Bronze,
    );
    let body = vessel(
        &[
            v2(0.05, 0.0),
            v2(0.16, 0.12),
            v2(0.19, 0.34),
            v2(0.12, 0.5),
            v2(0.05, 0.6),
        ],
        0.006,
        8,
    );
    m.once(at(body, lp), Stuff::Bronze);
    m.tint = 1.0;
    m.once(
        at(
            turned(
                &[
                    v2(0.0, 0.0),
                    v2(0.1, 0.0),
                    v2(0.13, 0.22),
                    v2(0.08, 0.4),
                    v2(0.0, 0.4),
                ],
                12,
            ),
            lp + DVec3::Y * 0.08,
        ),
        Stuff::Glass,
    );
    m.tint = 0.0;
    // a big clay water jar in the corner
    let jar = vessel(
        &[
            v2(0.12, 0.0),
            v2(0.26, 0.2),
            v2(0.28, 0.45),
            v2(0.15, 0.68),
            v2(0.11, 0.74),
            v2(0.13, 0.76),
        ],
        0.02,
        20,
    );
    m.once(
        at(jar, sd.p(-ends + 0.35, f, c + s.wall + 0.35)),
        Stuff::Terracotta,
    );
}

pub const SET: &[Landmark] = &[Landmark {
    id: "fes_riad",
    name: "Courtyard house of Fes",
    place: "Fes el-Bali, Morocco",
    year: 1700,
    style: "Moroccan courtyard house",
    build: || built(fes_riad(&RiadSpec { near: true, ..RiadSpec::default() })),
}];

#[cfg(test)]
mod tests {
    #[test]
    fn near_riad_can_be_demolished() {
        let m = super::fes_riad(&super::RiadSpec { near: true, ..super::RiadSpec::default() }).unwrap();
        crate::demolish::demolishable(&m).unwrap();
    }

    use super::*;

    #[test]
    fn a_grown_house_can_be_demolished_and_no_two_are_alike() {
        let look = |seed: u64| {
            let s = RiadSpec { seed, court: 4.2 + 0.5 * (seed % 9) as f64, room: 2.6, ground_storey: 4.4, upper_storey: 3.1, door: 2.0, furnished: false, grown: true, roots: 1.5, near: seed == 9, ..RiadSpec::default() };
            let m = fes_riad(&s).unwrap();
            crate::demolish::demolishable(&m).unwrap_or_else(|e| panic!("{seed}: {e}"));
            let (lo, hi) = m.bounds().unwrap();
            // neighbours can stand wall to wall
            assert!(hi.x - lo.x < 2.0 * s.half() + 0.3, "{seed}: {}", hi.x - lo.x);
            (hi.y * 100.0) as i32
        };
        let tops: std::collections::HashSet<i32> = std::thread::scope(|t| (5..10).map(|seed| t.spawn(move || look(seed))).collect::<Vec<_>>().into_iter().map(|h| h.join().unwrap()).collect());
        assert!(tops.len() > 3, "{tops:?}");
    }

    #[test]
    fn riad_has_court_rooms_and_measured_size() {
        let s = RiadSpec::default();
        let m = fes_riad(&s).unwrap();
        let (lo, hi) = m.bounds().unwrap();
        // 8 m court + two 3 m rooms + walls = 16.4 m outside (typical Fes house, see top of file)
        let want = 2.0 * s.half();
        // the storey outline is the inside face of the outside walls
        let inside = m.storeys[0]
            .outline
            .iter()
            .map(|p| p.x)
            .fold(f64::MIN, f64::max)
            * 2.0
            + 2.0 * s.outer_wall;
        assert!((inside - want).abs() / want < 0.02, "{inside} vs {want}");
        // the walls themselves, plus water spouts out of the parapet
        let got = hi.x - lo.x;
        assert!(got > want - 0.01 && got < want + 1.2, "{got} vs {want}");
        assert!(
            m.pieces.len() > 3000 && m.pieces.len() < 40_000,
            "{}",
            m.pieces.len()
        );
        assert_eq!(m.storeys.len(), 2);
        // the court is open: nothing over its middle above the fountain
        let c = s.court * 0.5;
        let over = m
            .pieces
            .iter()
            .filter(|p| {
                p.m[0][3].abs() < (c - 0.8) as f32
                    && p.m[2][3].abs() < (c - 0.8) as f32
                    && p.m[1][3] > m.storeys[1].elevation as f32
            })
            .count();
        assert_eq!(over, 0);
        // same input, same output; 40 % bigger still builds
        assert_eq!(fes_riad(&s).unwrap().pieces.len(), m.pieces.len());
        let big = RiadSpec {
            court: s.court * 1.4,
            room: s.room * 1.4,
            ground_storey: s.ground_storey * 1.4,
            upper_storey: s.upper_storey * 1.4,
            door: s.door * 1.4,
            ..s
        };
        assert!(fes_riad(&big).unwrap().pieces.len() > m.pieces.len());
        let stuffs: std::collections::HashSet<_> = m.shapes.iter().map(|x| x.stuff).collect();
        for st in [
            Stuff::Plaster,
            Stuff::GlazedTile,
            Stuff::PaintedWood,
            Stuff::Marble,
            Stuff::Water,
            Stuff::Cloth,
            Stuff::WroughtIron,
            Stuff::Terracotta,
        ] {
            assert!(stuffs.contains(&st), "{st:?}");
        }
    }
}
