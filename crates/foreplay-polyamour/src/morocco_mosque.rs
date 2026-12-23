// SPDX-License-Identifier: MPL-2.0
//! The Koutoubia mosque of Marrakesh with its minaret (`foreplay-polyamour::morocco_mosque`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Measures from Wikipedia, "Koutoubia Mosque": a prayer hall of 17 naves running towards the
//! qibla wall, about 90 m wide; a court of about 45 by 23 m on the far side; brick piers and
//! walls under plaster; pointed horseshoe arches between the piers; a transverse aisle along
//! the qibla wall with lobed arches and five muqarnas cupolas (over the mihrab, at both ends and
//! two between); green glazed tile roofs, one gable over each nave. The minaret is of sandstone
//! rubble, 12.8 m square at the base and 77 m high with its finial; its faces carry arched
//! windows, blind lobed arcades and a net of lozenges (`sebka`) in relief, a band of glazed
//! tile under the stepped merlons; the lantern on top is about 6.9 m square with a ribbed
//! cupola and three gilt balls.
//!
//! The real plan is an irregular four-sided figure (57 m deep on the west, 66 m on the east);
//! this one is a rectangle of the mean depth. Trees of the court are left to the map's flora.

use crate::building_model::{BuildingModel, Storey, Stuff};
use crate::building_pieces::PieceMesh;
use crate::building_trim::soft_box;
use crate::classical::turned;
use crate::handmade_kit::{Rng, carpet_tint, noise2, rug, slab, v2, v3};
use crate::landmark_set::{Landmark, built};
use crate::moorish_arch::{MoorishHead, arch_band, merlon, muqarnas_vault, opening, pierced};
use crate::wall_layup::{Core, Layup, Skin, Wall, whole};
use bevy_math::{DMat3, DVec2, DVec3};
use std::f64::consts::{FRAC_PI_4, PI, TAU};

/// Measures of the mosque, in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MosqueSpec {
    pub seed: u64,
    /// Outside width along the qibla wall and depth away from it.
    pub width: f64,
    pub depth: f64,
    /// Naves running towards the qibla wall, and bays along each.
    pub naves: u32,
    pub bays: u32,
    /// Bays at the far end that are open court in the middle naves.
    pub court_bays: u32,
    /// Naves on each side of the court that stay roofed.
    pub side_naves: u32,
    pub wall: f64,
    /// Springing of the arcade arches above the floor, and the top of the arcade walls.
    pub spring: f64,
    pub arcade: f64,
    /// Minaret: base side, top of the shaft's merlons, lantern side, top of the finial.
    pub minaret_base: f64,
    pub shaft: f64,
    pub lantern: f64,
    pub minaret_top: f64,
    /// Build the near version, as a demolition would find it: walls and arcades laid in brick
    /// panels under plaster panels, the minaret in rubble lifts, floors on earth beds, roofs on
    /// cedar tie beams, ornament hung on what carries it. The far version keeps each wall a
    /// single piece.
    pub near: bool,
}

impl Default for MosqueSpec {
    fn default() -> Self {
        Self {
            seed: 11,
            width: 90.0,
            depth: 61.5,
            naves: 17,
            bays: 13,
            court_bays: 5,
            side_naves: 4,
            wall: 1.2,
            spring: 3.7,
            arcade: 7.2,
            minaret_base: 12.8,
            shaft: 55.7,
            lantern: 6.88,
            minaret_top: 77.0,
            near: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MosqueError {
    BadPlan,
}

impl std::error::Error for MosqueError {}

impl std::fmt::Display for MosqueError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "the naves, bays or court do not fit the plan")
    }
}

impl MosqueSpec {
    /// Gently rolling ground when none is given.
    pub fn ground(&self, x: f64, z: f64) -> f64 {
        0.012 * x - 0.01 * z + 0.6 * (noise2(x * 0.03, z * 0.03, self.seed) - 0.5)
    }
}

fn rect(u0: f64, u1: f64, y0: f64, y1: f64) -> Vec<DVec2> {
    vec![v2(u0, y0), v2(u1, y0), v2(u1, y1), v2(u0, y1)]
}

fn moved(p: Vec<DVec2>, by: DVec2) -> Vec<DVec2> {
    p.into_iter().map(|q| q + by).collect()
}

fn at(mut mesh: PieceMesh, by: DVec3) -> PieceMesh {
    for v in &mut mesh.vertices {
        v.pos = (DVec3::from(v.pos.map(f64::from)) + by)
            .as_vec3()
            .to_array();
    }
    mesh
}

/// A wall frame: `along` level, the panel's z out of the wall to the right of `along`.
/// A wall as `pierced` makes it, laid up in courses in the near version, one piece in the far.
#[allow(clippy::too_many_arguments)]
fn wall(
    m: &mut BuildingModel,
    layup: &mut Layup,
    rng: &mut Rng,
    near: bool,
    outer: &[DVec2],
    holes: &[Vec<DVec2>],
    thick: f64,
    at: DVec3,
    turn: DMat3,
    core: Core,
    skins: [Option<Skin>; 2],
    far: Stuff,
) {
    let w = Wall {
        outer,
        holes,
        thick,
        at,
        turn,
        core,
        skins,
    };
    if near {
        layup.lay(m, rng, &w);
    } else {
        whole(m, &w, far);
    }
}

/// Brickwork of the hall in panels up to 1.8 m by 1.4 m: the mosque is 90 m by 61 m, and with
/// the 1 m panels of a house it would need about 40,000 bearing pieces, twice what the
/// demolition guide allows a near version.
fn hall_brick() -> Core {
    Core {
        length: 1.8,
        course: 1.4,
        ..Core::brickwork()
    }
}

/// Sets what `f` adds as hung (not bearing): ornament, finishes, roof covering.
fn hung<R>(m: &mut BuildingModel, f: impl FnOnce(&mut BuildingModel) -> R) -> R {
    let bears = m.bears;
    m.bears = false;
    let r = f(m);
    m.bears = bears;
    r
}

/// Bearing blocks filling the box `lo`..`hi`, cut into pieces no more than `most` on a side.
fn blocks(m: &mut BuildingModel, lo: DVec3, hi: DVec3, most: f64, bevel: f64, stuff: Stuff) {
    let n = |d: f64| ((d / most).ceil() as usize).max(1);
    let (nx, ny, nz) = (n(hi.x - lo.x), n(hi.y - lo.y), n(hi.z - lo.z));
    let d = (hi - lo) / DVec3::new(nx as f64, ny as f64, nz as f64);
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let a = lo + d * DVec3::new(i as f64, j as f64, k as f64);
                m.block(a, a + d, bevel, stuff);
            }
        }
    }
}

fn wall_turn(along: DVec3) -> DMat3 {
    let along = along.normalize();
    DMat3::from_cols(along, DVec3::Y, along.cross(DVec3::Y))
}

/// Plan of the hall worked out once.
struct Plan {
    /// Nave lines along X (naves + 1 of them, the outer two on the walls' inner faces).
    x: Vec<f64>,
    /// Bay lines along Z from the qibla wall's inner face (bays + 1).
    z: Vec<f64>,
    floor: f64,
    foot: f64,
    /// The minaret's footprint: centre (x, z) and half side, with nothing of the hall inside it.
    tower: (f64, f64, f64),
}

impl Plan {
    fn court(&self, s: &MosqueSpec, nave: usize, bay: usize) -> bool {
        let n = s.naves as usize;
        let sn = s.side_naves as usize;
        nave >= sn && nave < n - sn && bay >= (s.bays - s.court_bays) as usize
    }
    /// Whether a box round (x, z), `rx` and `rz` either side, runs into the minaret.
    fn tower_hits(&self, x: f64, z: f64, rx: f64, rz: f64) -> bool {
        let (tx, tz, h) = self.tower;
        (x - tx).abs() < h + rx - 0.05 && (z - tz).abs() < h + rz - 0.05
    }
}

/// The mosque and minaret on their own ground.
pub fn koutoubia(s: &MosqueSpec) -> Result<BuildingModel, MosqueError> {
    koutoubia_on(s, &|x, z| s.ground(x, z))
}

/// The mosque on ground of your own; `ground(x, z)` is the height of the land. The qibla wall
/// faces -Z, the court is towards +Z, the minaret stands at the +X end of the court side.
pub fn koutoubia_on(
    s: &MosqueSpec,
    ground: &dyn Fn(f64, f64) -> f64,
) -> Result<BuildingModel, MosqueError> {
    if s.naves < 5 || s.bays < 4 || s.court_bays + 2 > s.bays || 2 * s.side_naves + 1 > s.naves {
        return Err(MosqueError::BadPlan);
    }
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let mut rng = Rng::new(s.seed);
    let (hw, hd) = (s.width * 0.5, s.depth * 0.5);
    let (mut lo, mut hi) = (f64::MAX, f64::MIN);
    for i in 0..=16 {
        for j in 0..=16 {
            let g = ground(
                -hw + s.width * i as f64 / 16.0,
                -hd + s.depth * j as f64 / 16.0,
            );
            lo = lo.min(g);
            hi = hi.max(g);
        }
    }
    let (iw, id) = (hw - s.wall, hd - s.wall);
    let plan = Plan {
        x: (0..=s.naves)
            .map(|i| -iw + 2.0 * iw * i as f64 / s.naves as f64)
            .collect(),
        z: (0..=s.bays)
            .map(|j| -id + 2.0 * id * j as f64 / s.bays as f64)
            .collect(),
        floor: hi + 0.45,
        foot: lo - 0.8,
        tower: (0.0, 0.0, 0.0),
    };
    let mut plan = plan;
    // the minaret at the +X end of the court side, flush with the outside wall
    let mb = s.minaret_base;
    let mc = v3(
        plan.x[s.naves as usize - s.side_naves as usize] + mb * 0.5 - 0.5,
        plan.floor,
        hd - mb * 0.5,
    );
    plan.tower = (mc.x, mc.z, mb * 0.5);
    hall(&mut m, &mut rng, s, &plan);
    outer_walls(&mut m, &mut rng, s, &plan, ground);
    court(&mut m, &mut rng, s, &plan);
    minaret(&mut m, &mut rng, s, mc, plan.foot);

    let sq = vec![v2(-iw, -id), v2(iw, -id), v2(iw, id), v2(-iw, id)]
        .into_iter()
        .map(|p| v2(p.x, -p.y))
        .rev()
        .collect::<Vec<_>>();
    let cz0 = plan.z[(s.bays - s.court_bays) as usize];
    let (cx0, cx1) = (
        plan.x[s.side_naves as usize],
        plan.x[(s.naves - s.side_naves) as usize],
    );
    let court_hole = vec![v2(cx0, -cz0), v2(cx0, -id), v2(cx1, -id), v2(cx1, -cz0)];
    m.storeys.push(Storey {
        outline: sq,
        holes: vec![court_hole],
        elevation: plan.floor,
        height: s.arcade,
    });
    Ok(m)
}

/// Piers and arches, ceilings, cupolas and roofs of the prayer hall.
fn hall(m: &mut BuildingModel, rng: &mut Rng, s: &MosqueSpec, p: &Plan) {
    let mut layup = Layup::default();
    let n = s.naves as usize;
    let b = s.bays as usize;
    let pier = 0.95;
    let f = p.floor;
    let domes = [0, n / 4, n / 2, n - 1 - n / 4, n - 1];
    // ----- arcades along the nave lines: one panel of brick under plaster for each bay
    for i in 1..n {
        let x = p.x[i];
        for j in 0..b {
            // open court on both sides: no arcade here
            if p.court(s, i - 1, j) && p.court(s, i, j) {
                continue;
            }
            let (z0, z1) = (p.z[j], p.z[j + 1]);
            if p.tower_hits(x, (z0 + z1) * 0.5, 0.5, (z1 - z0) * 0.5) {
                continue;
            }
            let len = z1 - z0;
            let head = if j == 0 {
                MoorishHead::LOBED
            } else {
                MoorishHead::ALMOHAD
            };
            let hole =
                crate::wall_layup::below(&opening(len - pier, s.spring, head), s.arcade - 0.25);
            // brick piers and arches under lime plaster (Wikipedia, "Koutoubia Mosque": the
            // arcades are of brick, plastered and whitewashed)
            m.tint = 0.0;
            wall(
                m,
                &mut layup,
                rng,
                s.near,
                &rect(-len * 0.5, len * 0.5, 0.0, s.arcade + f - p.foot),
                &[moved(hole, v2(0.0, f - p.foot))],
                pier * 0.85,
                v3(x, p.foot, (z0 + z1) * 0.5),
                wall_turn(DVec3::Z),
                hall_brick(),
                [Some(Skin::lime(0.0)), Some(Skin::lime(0.0))],
                Stuff::Plaster,
            );
            // a plaster band picking out the arch on both faces
            let band = crate::moorish_arch::arch_band_solid(len - pier, s.spring, head, 0.22, 0.03);
            m.tint = 3.0;
            hung(m, |m| {
                for side in [-1.0, 1.0] {
                    let sid = m.shape(band.clone(), Stuff::Plaster);
                    m.place(
                        sid,
                        v3(x + side * (pier * 0.425 + 0.015), f, (z0 + z1) * 0.5),
                        wall_turn(DVec3::Z),
                        DVec3::ONE,
                    );
                }
            });
        }
    }
    // ----- the transverse arcade that marks off the qibla aisle, with lobed arches, and the
    // arcade along the court
    let cb = (s.bays - s.court_bays) as usize;
    for (j, head) in [(1usize, MoorishHead::LOBED), (cb, MoorishHead::ALMOHAD)] {
        let z = p.z[j];
        for i in 0..n {
            if j == cb && !p.court(s, i, cb) {
                continue;
            }
            let (x0, x1) = (p.x[i], p.x[i + 1]);
            if p.tower_hits((x0 + x1) * 0.5, z, (x1 - x0) * 0.5, 0.5) {
                continue;
            }
            let len = x1 - x0;
            // the taller arches of the qibla aisle reach the beams: cut flat under them
            let hole = crate::wall_layup::below(
                &opening(len - pier, s.spring + 0.4, head),
                s.arcade - 0.25,
            );
            m.tint = 0.0;
            wall(
                m,
                &mut layup,
                rng,
                s.near,
                &rect(-len * 0.5, len * 0.5, 0.0, s.arcade + f - p.foot),
                &[moved(hole, v2(0.0, f - p.foot))],
                pier * 0.85,
                v3((x0 + x1) * 0.5, p.foot, z),
                wall_turn(DVec3::X),
                hall_brick(),
                [Some(Skin::lime(0.0)), Some(Skin::lime(0.0))],
                Stuff::Plaster,
            );
            let band =
                crate::moorish_arch::arch_band_solid(len - pier, s.spring + 0.4, head, 0.3, 0.03);
            m.tint = 3.0;
            hung(m, |m| {
                for side in [-1.0, 1.0] {
                    let sid = m.shape(band.clone(), Stuff::Plaster);
                    m.place(
                        sid,
                        v3((x0 + x1) * 0.5, f, z + side * (pier * 0.425 + 0.015)),
                        wall_turn(DVec3::X),
                        DVec3::ONE,
                    );
                }
            });
        }
    }
    // ----- floor of each bay: brick paving under reed mats; painted cedar ceilings; roofs
    let top = f + s.arcade;
    let pitch = 24f64.to_radians();
    for i in 0..n {
        let (x0, x1) = (p.x[i], p.x[i + 1]);
        let nw = x1 - x0;
        let rise = nw * 0.5 * pitch.tan();
        for j in 0..b {
            let (z0, z1) = (p.z[j], p.z[j + 1]);
            let len = z1 - z0;
            let (cx, cz) = ((x0 + x1) * 0.5, (z0 + z1) * 0.5);
            if p.court(s, i, j) || p.tower_hits(cx, cz, nw * 0.5, len * 0.5) {
                continue;
            }
            m.tint = 0.0;
            // brick paving on a bed of rammed earth down to the footing
            let pave = f - 0.25 + rng.pm(0.004);
            hung(m, |m| {
                m.block(
                    v3(x0, pave, z0),
                    v3(x1, f + rng.pm(0.004), z1),
                    0.01,
                    Stuff::Terracotta,
                )
            });
            blocks(
                m,
                v3(x0, p.foot, z0),
                v3(x1, pave + 0.002, z1),
                9.0,
                0.02,
                Stuff::Earth,
            );
            if j < 6 && (i + j) % 3 != 0 {
                // prayer carpets with the niche towards the qibla near the front, reed mats further back
                m.tint = if j < 3 {
                    carpet_tint(3, (i + j) as u64)
                } else {
                    7.0
                };
                let flat = |_x: f64, _z: f64| f;
                let r = rug(
                    v3(cx, f, cz),
                    nw * 0.7,
                    len * 0.8,
                    rng.pm(0.03),
                    &flat,
                    rng.seed(),
                );
                hung(m, |m| {
                    m.once(r, Stuff::Cloth);
                });
            }
            if j == 0 && domes.contains(&i) {
                // a muqarnas cupola on a drum, under a little tiled pyramid
                let r = (nw.min(len) - pier) * 0.5;
                m.tint = 0.0;
                hung(m, |m| {
                    muqarnas_vault(m, v3(cx, top, cz), r, r * 1.3, 6, 20, Stuff::Plaster);
                });
                // carved plaster closing the square round the ring of the cupola
                let ring: Vec<DVec2> = (0..32)
                    .map(|q| {
                        let a = TAU * q as f64 / 32.0;
                        v2(a.cos() * r, a.sin() * r)
                    })
                    .collect();
                let deck = pierced(
                    &rect(-nw * 0.5, nw * 0.5, -len * 0.5, len * 0.5),
                    &[ring],
                    0.22,
                );
                m.tint = 3.0;
                let did = m.shape(deck, Stuff::Plaster);
                m.place(
                    did,
                    v3(cx, top - 0.11, cz),
                    DMat3::from_cols(DVec3::X, DVec3::NEG_Z, DVec3::Y),
                    DVec3::ONE,
                );
                let drum_h = r * 1.4;
                for (a, w) in [(DVec3::X, len), (DVec3::Z, nw)] {
                    for side in [-1.0, 1.0] {
                        let off = if a == DVec3::X {
                            v3(0.0, 0.0, side * len * 0.5)
                        } else {
                            v3(side * nw * 0.5, 0.0, 0.0)
                        };
                        m.tint = 2.0;
                        wall(
                            m,
                            &mut layup,
                            rng,
                            s.near,
                            &rect(-w * 0.5, w * 0.5, 0.0, drum_h),
                            &[],
                            0.6,
                            v3(cx, top, cz) + off,
                            wall_turn(a),
                            hall_brick(),
                            [Some(Skin::lime(2.0)), Some(Skin::lime(0.0))],
                            Stuff::Plaster,
                        );
                    }
                }
                m.tint = 2.0;
                let pyr = turned(
                    &[
                        v2(0.0, 0.0),
                        v2(nw.max(len) * 0.74, 0.0),
                        v2(0.0, nw * 0.42),
                    ],
                    4,
                );
                hung(m, |m| {
                    let pid = m.shape(pyr, Stuff::GlazedTile);
                    m.place(
                        pid,
                        v3(cx, top + drum_h, cz),
                        DMat3::from_rotation_y(FRAC_PI_4),
                        DVec3::ONE,
                    );
                });
                continue;
            }
            // cedar tie beams from arcade to arcade carry the roof; the painted ceiling hangs
            // under them
            m.tint = 1.0;
            for zb in [z0 + 0.45, (z0 + z1) * 0.5, z1 - 0.45] {
                m.block(
                    v3(x0 - 0.3, top - 0.32, zb - 0.12),
                    v3(x1 + 0.3, top, zb + 0.12),
                    0.01,
                    Stuff::Timber,
                );
            }
            hung(m, |m| {
                m.block(
                    v3(x0 + 0.3, top - 0.5, z0 + 0.3),
                    v3(x1 - 0.3, top - 0.32, z1 - 0.3),
                    0.01,
                    Stuff::PaintedWood,
                )
            });
            // two slopes of green glazed barrel tiles
            m.tint = 2.0;
            for side in [-1.0, 1.0] {
                let rows: Vec<Vec<DVec3>> = (0..=4)
                    .map(|k| {
                        let t = k as f64 / 4.0;
                        let nz = (len / 0.09).round() as usize;
                        (0..=nz)
                            .map(|q| {
                                let z = z0 + len * q as f64 / nz as f64;
                                let corr = 0.035 * (PI * (z - z0) / 0.18).sin().abs();
                                let x = cx + side * (nw * 0.5 + 0.35) * (1.0 - t);
                                v3(x, top + 0.2 + rise * t + corr - 0.06 * (1.0 - t), z)
                            })
                            .collect()
                    })
                    .collect();
                hung(m, |m| {
                    m.once(slab(&rows, 0.03), Stuff::GlazedTile);
                });
            }
            // ridge tiles
            hung(m, |m| {
                m.once(
                    crate::building_trim::tube(
                        &[v3(cx, top + 0.24 + rise, z0), v3(cx, top + 0.24 + rise, z1)],
                        0.08,
                        8,
                    ),
                    Stuff::GlazedTile,
                );
            });
        }
    }
    // ----- the mihrab: a lobed arch in the qibla wall opening into an eight-sided chamber with a
    // muqarnas vault
    let cx = (p.x[n / 2] + p.x[n / 2 + 1]) * 0.5;
    let qz = p.z[0] - s.wall;
    let r = 1.55;
    let c = v3(cx, f, qz - r * 0.85);
    for k in 0..8 {
        let a = TAU * k as f64 / 8.0;
        if (a - 0.5 * PI).abs() < 0.5 {
            continue; // the side that opens to the hall
        }
        let w = 2.0 * r * (PI / 8.0).tan();
        let dir = v3(a.cos(), 0.0, a.sin());
        m.tint = 3.0;
        wall(
            m,
            &mut layup,
            rng,
            s.near,
            &rect(-w * 0.5 - 0.1, w * 0.5 + 0.1, 0.0, f - p.foot + 5.2),
            &[],
            0.5,
            v3(c.x, p.foot, c.z) + dir * (r + 0.25),
            wall_turn(dir.cross(DVec3::Y) * -1.0),
            hall_brick(),
            [Some(Skin::lime(3.0)), Some(Skin::lime(3.0))],
            Stuff::Plaster,
        );
    }
    m.tint = 0.0;
    hung(m, |m| {
        muqarnas_vault(m, c + DVec3::Y * 5.2, r + 0.1, 1.9, 5, 16, Stuff::Plaster);
    });
    // a brick ring over the chamber walls carries the vault and its tiled cap
    m.tint = 3.0;
    blocks(
        m,
        c + v3(-r - 0.5, 5.2, -r - 0.5),
        c + v3(r + 0.5, 5.6, r + 0.5),
        3.0,
        0.01,
        Stuff::Brick,
    );
    m.tint = 2.0;
    hung(m, |m| {
        m.once(
            at(
                turned(&[v2(0.0, 0.0), v2(r + 0.9, 0.0), v2(0.0, 1.4)], 8),
                c + DVec3::Y * 5.6,
            ),
            Stuff::GlazedTile,
        );
    });
    m.tint = 0.0;
}

/// The outside walls: brick under ochre-pink plaster, with buttresses, gates and merlons.
fn outer_walls(
    m: &mut BuildingModel,
    rng: &mut Rng,
    s: &MosqueSpec,
    p: &Plan,
    ground: &dyn Fn(f64, f64) -> f64,
) {
    let (hw, hd) = (s.width * 0.5, s.depth * 0.5);
    let f = p.floor;
    let h = s.arcade + 2.6;
    let n = s.naves as usize;
    let cx = (p.x[n / 2] + p.x[n / 2 + 1]) * 0.5;
    // the four walls as panels of one nave or bay each
    let mut sides: Vec<(DVec3, DVec3, Vec<f64>, bool)> = Vec::new();
    // (start, along, cut points along, gates?)
    let xs: Vec<f64> = p.x.iter().map(|x| x + hw).collect();
    let zs: Vec<f64> = p.z.iter().map(|z| z + hd).collect();
    let mut xs_full = xs.clone();
    xs_full[0] = 0.0;
    *xs_full.last_mut().unwrap() = s.width;
    let mut zs_full = zs.clone();
    zs_full[0] = s.wall;
    *zs_full.last_mut().unwrap() = s.depth - s.wall;
    sides.push((
        v3(-hw, 0.0, -hd + s.wall * 0.5),
        DVec3::X,
        xs_full.clone(),
        false,
    )); // qibla
    sides.push((v3(-hw, 0.0, hd - s.wall * 0.5), DVec3::X, xs_full, true)); // court side
    sides.push((
        v3(-hw + s.wall * 0.5, 0.0, -hd),
        DVec3::Z,
        zs_full.clone(),
        true,
    ));
    sides.push((v3(hw - s.wall * 0.5, 0.0, -hd), DVec3::Z, zs_full, true));
    let mer = m.shape(merlon(0.62, 0.8, 2, s.wall * 0.6), Stuff::Plaster);
    let mut layup = Layup::default();
    for (k, (start, along, cuts, gates)) in sides.iter().enumerate() {
        for w in cuts.windows(2) {
            let (u0, u1) = (w[0], w[1]);
            let len = u1 - u0;
            let mid = start + *along * ((u0 + u1) * 0.5);
            if p.tower_hits(
                mid.x,
                mid.z,
                if k < 2 { len * 0.5 } else { 0.4 },
                if k < 2 { 0.4 } else { len * 0.5 },
            ) {
                continue;
            }
            let mut holes = Vec::new();
            let idx = cuts.iter().position(|c| *c == u0).unwrap_or(0);
            let gate = *gates && idx % 3 == 1 && idx + 2 < cuts.len();
            if gate {
                holes.push(moved(
                    opening(2.6, 3.6, MoorishHead::ROUND),
                    v2(0.0, f - p.foot),
                ));
            }
            if k == 0 && (mid.x - cx).abs() < 1.0 {
                holes.push(moved(
                    opening(1.9, 2.8, MoorishHead::ROUND),
                    v2(cx - mid.x, f - p.foot),
                ));
            }
            m.tint = 2.0;
            // brick under ochre-pink plaster outside and white inside; which face of the
            // panel is outside depends on the side
            let out_plus = k == 1 || k == 3;
            let skins = if out_plus {
                [Some(Skin::lime(0.0)), Some(Skin::lime(2.0))]
            } else {
                [Some(Skin::lime(2.0)), Some(Skin::lime(0.0))]
            };
            wall(
                m,
                &mut layup,
                rng,
                s.near,
                &rect(-len * 0.5, len * 0.5, 0.0, h + f - p.foot),
                &holes,
                s.wall,
                v3(mid.x, p.foot, mid.z),
                wall_turn(*along),
                hall_brick(),
                skins,
                Stuff::Plaster,
            );
            // the plaster skin inside is white
            if holes.is_empty() && !s.near {
                m.tint = 0.0;
                let inward = [DVec3::Z, -DVec3::Z, DVec3::X, -DVec3::X][k];
                let skin = soft_box(
                    v3(-len * 0.5, 0.0, -0.01),
                    v3(len * 0.5, s.arcade, 0.01),
                    0.004,
                );
                let sid = m.shape(skin, Stuff::Plaster);
                m.place(
                    sid,
                    v3(mid.x, f, mid.z) + inward * (s.wall * 0.5 + 0.012),
                    wall_turn(*along),
                    DVec3::ONE,
                );
            }
            if gate {
                // a frame of brick round the gate arch and cedar leaves standing open
                let band = pierced(&arch_band(2.6, 3.6, MoorishHead::ROUND, 0.45), &[], 0.12);
                m.tint = 0.0;
                let out = if k == 1 || k == 3 { 1.0 } else { -1.0 };
                let normal = if k < 2 { DVec3::Z } else { DVec3::X };
                hung(m, |m| {
                    let bid = m.shape(band, Stuff::Brick);
                    m.place(
                        bid,
                        v3(mid.x, f, mid.z) + normal * out * (s.wall * 0.5 + 0.05),
                        wall_turn(*along),
                        DVec3::ONE,
                    );
                    m.tint = 1.0;
                    let leaf = soft_box(v3(0.0, 0.0, -0.05), v3(1.3, 3.6, 0.05), 0.01);
                    let lid = m.shape(leaf, Stuff::PaintedWood);
                    for sg in [-1.0, 1.0] {
                        let hinge = v3(mid.x, f, mid.z) + *along * (sg * 1.3)
                            - normal * out * (s.wall * 0.5);
                        let d = (-normal * out * 0.9 + *along * sg * 0.3).normalize();
                        m.place(lid, hinge, wall_turn(d), DVec3::ONE);
                    }
                });
                // steps down to the ground outside
                let g = ground(mid.x + normal.x * out * 1.5, mid.z + normal.z * out * 1.5);
                let mut y = f;
                let mut d = s.wall * 0.5 + 0.2;
                while y > g + 0.05 {
                    let rise = ((y - g) / ((y - g) / 0.17).ceil()).max(0.05);
                    // each step a stone on its own footing down to the ground
                    let st = soft_box(
                        v3(-1.7, -(y - rise + 0.02 - p.foot), -0.2),
                        v3(1.7, 0.0, 0.2),
                        0.03,
                    );
                    let sid = m.shape(st, Stuff::Sandstone);
                    m.place(
                        sid,
                        v3(mid.x, y - rise + 0.02, mid.z) + normal * out * d,
                        wall_turn(*along),
                        DVec3::ONE,
                    );
                    y -= rise;
                    d += 0.36;
                }
            }
            // merlons along the top
            let nm = (len / 1.05).floor().max(1.0) as i32;
            m.tint = 2.0;
            for q in 0..nm {
                let u = -len * 0.5 + len * (q as f64 + 0.5) / nm as f64;
                m.place(
                    mer,
                    v3(mid.x, f + h - 0.002 - rng.next() * 0.01, mid.z) + *along * u,
                    wall_turn(*along),
                    DVec3::ONE,
                );
            }
        }
    }
    // buttresses on every other nave line along the long walls
    for (z, out) in [(-hd, -1.0), (hd, 1.0)] {
        for (i, x) in p.x.iter().enumerate() {
            if i == 0 || i == n || i % 2 == 1 {
                continue;
            }
            m.tint = 2.0;
            let (lo, hi) = (
                v3(x - 0.75, p.foot, z - if out < 0.0 { 1.0 } else { 0.0 }),
                v3(x + 0.75, f + h - 0.6, z + if out > 0.0 { 1.0 } else { 0.0 }),
            );
            if s.near {
                // brick in lifts no higher than a storey
                blocks(m, lo, hi, 3.0, 0.01, Stuff::Brick);
            } else {
                m.block(lo, hi, 0.04, Stuff::Plaster);
            }
        }
    }
    m.tint = 0.0;
}

/// The court: brick paving round planting pits on a grid, and a basin for ablutions.
fn court(m: &mut BuildingModel, rng: &mut Rng, s: &MosqueSpec, p: &Plan) {
    let n = s.naves as usize;
    let (x0, x1) = (p.x[s.side_naves as usize], p.x[n - s.side_naves as usize]);
    let (z0, z1) = (p.z[(s.bays - s.court_bays) as usize], p.z[s.bays as usize]);
    let f = p.floor - 0.15;
    let pave = 0.6;
    let (nx, nz) = (
        ((x1 - x0) / pave).floor() as i32,
        ((z1 - z0) / pave).floor() as i32,
    );
    let (sx, sz) = ((x1 - x0) / nx as f64, (z1 - z0) / nz as f64);
    let shapes: Vec<u32> = (0..3)
        .map(|k| {
            m.shape(
                soft_box(
                    v3(
                        -sx * 0.5 + 0.006,
                        -0.06 - 0.005 * k as f64,
                        -sz * 0.5 + 0.006,
                    ),
                    v3(sx * 0.5 - 0.006, 0.0, sz * 0.5 - 0.006),
                    0.008,
                ),
                Stuff::Terracotta,
            )
        })
        .collect();
    // pits for trees, five across and three deep
    let pit = |x: f64, z: f64| -> bool {
        let gx = (x - x0) / (x1 - x0) * 5.0;
        let gz = (z - z0) / (z1 - z0) * 3.0;
        let (fx, fz) = (gx.fract() - 0.5, gz.fract() - 0.5);
        fx.abs() < 0.12 && fz.abs() < 0.17 && !(gx > 2.0 && gx < 3.0)
    };
    m.tint = 0.0;
    for i in 0..nx {
        for j in 0..nz {
            let (x, z) = (x0 + sx * (i as f64 + 0.5), z0 + sz * (j as f64 + 0.5));
            if pit(x, z) {
                m.block(
                    v3(x - sx * 0.5, p.foot, z - sz * 0.5),
                    v3(x + sx * 0.5, f - 0.08 + rng.pm(0.02), z + sz * 0.5),
                    0.05,
                    Stuff::Earth,
                );
                continue;
            }
            // the court falls a little towards its middle
            let fall = -0.06 * (1.0 - ((x - (x0 + x1) * 0.5).abs() / ((x1 - x0) * 0.5)).min(1.0));
            let at = v3(x, f + fall + rng.pm(0.003), z);
            hung(m, |m| {
                m.place(
                    shapes[rng.below(3)],
                    at,
                    DMat3::from_rotation_y(rng.pm(0.01)),
                    DVec3::ONE,
                );
            });
        }
    }
    // the paving lies on rammed earth over the whole court
    let nb = |d: f64| ((d / 9.0).ceil() as usize).max(1);
    let (bx, bz) = (nb(x1 - x0), nb(z1 - z0));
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
            m.block(v3(a0, p.foot, b0), v3(a1, f - 0.18, b1), 0.02, Stuff::Earth);
        }
    }
    // the basin
    let c = v3((x0 + x1) * 0.5, f, (z0 + z1) * 0.5);
    let (bw, bd) = (4.2, 2.6);
    for (a, b) in [
        (
            v3(-bw * 0.5, 0.0, -bd * 0.5),
            v3(bw * 0.5, 0.55, -bd * 0.5 + 0.2),
        ),
        (
            v3(-bw * 0.5, 0.0, bd * 0.5 - 0.2),
            v3(bw * 0.5, 0.55, bd * 0.5),
        ),
        (
            v3(-bw * 0.5, 0.0, -bd * 0.5 + 0.2),
            v3(-bw * 0.5 + 0.2, 0.55, bd * 0.5 - 0.2),
        ),
        (
            v3(bw * 0.5 - 0.2, 0.0, -bd * 0.5 + 0.2),
            v3(bw * 0.5, 0.55, bd * 0.5 - 0.2),
        ),
    ] {
        m.block(c + a - DVec3::Y * 0.19, c + b, 0.03, Stuff::Marble);
    }
    hung(m, |m| {
        m.block(
            c + v3(-bw * 0.5 + 0.2, -0.1, -bd * 0.5 + 0.2),
            c + v3(bw * 0.5 - 0.2, 0.42, bd * 0.5 - 0.2),
            0.01,
            Stuff::Water,
        )
    });
}

/// The minaret: a hollow shaft of rubble lifts with windows, relief panels, a tile band and
/// merlons; the lantern; the ribbed cupola and the gilt balls.
fn minaret(m: &mut BuildingModel, rng: &mut Rng, s: &MosqueSpec, c: DVec3, foot: f64) {
    let mut layup = Layup::default();
    let b = s.minaret_base;
    let wall = 2.3;
    let band_top = s.shaft - 1.1; // merlons stand above the tile band
    let lifts = ((band_top - (foot - c.y)) / 3.9).round().max(4.0) as i32;
    let y0 = foot;
    let lh = (c.y + band_top - y0) / lifts as f64;
    let faces = [
        (DVec3::Z, DVec3::X),
        (DVec3::X, -DVec3::Z),
        (-DVec3::Z, -DVec3::X),
        (-DVec3::X, DVec3::Z),
    ];
    // window lifts differ face to face, as on the tower, lighting the ramp inside
    for (k, (out, along)) in faces.iter().enumerate() {
        for l in 0..lifts {
            let ya = y0 + lh * l as f64;
            let above = ya - c.y;
            let mut holes = Vec::new();
            let mut windows = Vec::new();
            if above > 4.0 && above < s.shaft * 0.72 && (l as usize + k) % 2 == 0 {
                let u = if (l as usize / 2 + k) % 2 == 0 {
                    0.0
                } else {
                    b * 0.22
                };
                let head = if l % 3 == 0 {
                    MoorishHead::LOBED
                } else {
                    MoorishHead::ROUND
                };
                holes.push(moved(opening(0.75, 1.9, head), v2(u, 0.9)));
                windows.push((u, head));
            }
            let len = b - if k % 2 == 1 { 2.0 * wall } else { 0.0 };
            m.tint = 0.0;
            let at_face = v3(c.x, ya, c.z) + *out * (b * 0.5 - wall * 0.5);
            self::wall(
                m,
                &mut layup,
                rng,
                s.near,
                &rect(-len * 0.5, len * 0.5, 0.0, lh),
                &holes,
                wall,
                at_face,
                wall_turn(*along),
                Core {
                    length: 2.0,
                    course: 1.3,
                    ..Core::rubble()
                },
                [None, None],
                Stuff::Sandstone,
            );
            // a frame of cut stone round each window
            let bears = m.bears;
            m.bears = false;
            for (u, head) in windows {
                let band = crate::moorish_arch::arch_band_solid(0.75, 1.9, head, 0.22, 0.12);
                let bid = m.shape(band, Stuff::Sandstone);
                m.place(
                    bid,
                    at_face + *out * (wall * 0.5 + 0.03) + *along * u + DVec3::Y * 0.9,
                    wall_turn(*along),
                    DVec3::ONE,
                );
                let mut frame = PieceMesh::default();
                let hole = rect(-0.62, 0.62, 0.72, 3.22);
                let fr = pierced(&rect(-0.75, 0.75, 0.6, 3.35), &[hole], 0.08);
                crate::building_trim::join(&mut frame, &fr);
                let fid = m.shape(frame, Stuff::Sandstone);
                m.place(
                    fid,
                    at_face + *out * (wall * 0.5 + 0.08) + *along * u,
                    wall_turn(*along),
                    DVec3::ONE,
                );
            }
            m.bears = bears;
        }
        // carving and tile on the face of the top: hung on the shaft
        let bears = m.bears;
        m.bears = false;
        // the decorated top of each face: a blind arcade of lobed arches with a net of lozenges
        let face = v3(c.x, c.y, c.z) + *out * (b * 0.5);
        let panel_w = b - 2.2;
        let arc_y = s.shaft * 0.74;
        let net_h = band_top - 1.3 - arc_y - 4.2;
        let arches = if k % 2 == 0 { 3 } else { 5 };
        let aw = panel_w / arches as f64;
        let holes: Vec<Vec<DVec2>> = (0..arches)
            .map(|a| {
                moved(
                    crate::wall_layup::below(&opening(aw * 0.72, 2.4, MoorishHead::LOBED), 3.45),
                    v2(-panel_w * 0.5 + aw * (a as f64 + 0.5), 0.35),
                )
            })
            .collect();
        let arcade = pierced(&rect(-panel_w * 0.5, panel_w * 0.5, 0.0, 4.0), &holes, 0.18);
        let aid = m.shape(arcade, Stuff::Sandstone);
        m.place(
            aid,
            face + *out * 0.09 + DVec3::Y * arc_y,
            wall_turn(*along),
            DVec3::ONE,
        );
        if net_h > 1.5 {
            sebka(
                m,
                face + *out * 0.08 + DVec3::Y * (arc_y + 4.2),
                *along,
                panel_w,
                net_h,
                1.05,
                0.16,
                0.16,
            );
        }
        // tile band of glazed turquoise and white
        m.tint = 4.0;
        m.once(
            at(
                rotate_panel(
                    soft_box(
                        v3(-b * 0.5 - 0.06, 0.0, -0.04),
                        v3(b * 0.5 + 0.06, 1.25, 0.06),
                        0.01,
                    ),
                    *along,
                ),
                face + DVec3::Y * (band_top - 1.3),
            ),
            Stuff::GlazedTile,
        );
        m.bears = bears;
        // merlons above it
        m.tint = 0.0;
        let mer = m.shape(merlon(1.0, 1.15, 2, 0.6), Stuff::Sandstone);
        for q in 0..6 {
            let u = -b * 0.5 + b * (q as f64 + 0.5) / 6.0;
            m.place(
                mer,
                face - *out * 0.3 + *along * u + DVec3::Y * band_top,
                wall_turn(*along),
                DVec3::ONE,
            );
        }
    }
    // the platform at the top of the shaft
    blocks(
        m,
        v3(
            c.x - b * 0.5 + 0.2,
            c.y + band_top - 0.4,
            c.z - b * 0.5 + 0.2,
        ),
        v3(c.x + b * 0.5 - 0.2, c.y + band_top, c.z + b * 0.5 - 0.2),
        4.5,
        0.02,
        Stuff::Sandstone,
    );
    // ----- the lantern
    let lb = s.lantern;
    let lw = 0.85;
    let l_base = c.y + band_top;
    let l_top = c.y + s.minaret_top - 10.2;
    let l_band = l_top - 1.0;
    for (k, (out, along)) in faces.iter().enumerate() {
        let len = lb - if k % 2 == 1 { 2.0 * lw } else { 0.0 };
        let holes = vec![moved(opening(0.9, 2.0, MoorishHead::ROUND), v2(0.0, 1.0))];
        m.tint = 0.0;
        let at_face = v3(c.x, l_base, c.z) + *out * (lb * 0.5 - lw * 0.5);
        self::wall(
            m,
            &mut layup,
            rng,
            s.near,
            &rect(-len * 0.5, len * 0.5, 0.0, l_top - l_base),
            &holes,
            lw,
            at_face,
            wall_turn(*along),
            Core {
                length: 2.0,
                course: 1.3,
                ..Core::rubble()
            },
            [None, None],
            Stuff::Sandstone,
        );
        let face = v3(c.x, l_base, c.z) + *out * (lb * 0.5);
        hung(m, |m| {
            sebka(
                m,
                face + *out * 0.06 + DVec3::Y * 4.0,
                *along,
                lb - 1.0,
                l_band - l_base - 4.4,
                0.8,
                0.12,
                0.12,
            );
            m.tint = 4.0;
            m.once(
                at(
                    rotate_panel(
                        soft_box(
                            v3(-lb * 0.5 - 0.04, 0.0, -0.03),
                            v3(lb * 0.5 + 0.04, 0.9, 0.05),
                            0.01,
                        ),
                        *along,
                    ),
                    face + DVec3::Y * (l_band - l_base),
                ),
                Stuff::GlazedTile,
            );
        });
        m.tint = 0.0;
        let mer = m.shape(merlon(0.7, 0.8, 2, 0.45), Stuff::Sandstone);
        for q in 0..4 {
            let u = -lb * 0.5 + lb * (q as f64 + 0.5) / 4.0;
            m.place(
                mer,
                face - *out * 0.25 + *along * u + DVec3::Y * (l_top - l_base),
                wall_turn(*along),
                DVec3::ONE,
            );
        }
    }
    // the ribbed cupola on the lantern
    let dome_r = lb * 0.5 - 0.8; // resting on the lantern walls
    let base_y = l_top;
    let profile: Vec<DVec2> = (0..=10)
        .map(|i| {
            let a = FRAC_PI_4 * 2.0 * i as f64 / 10.0;
            v2(dome_r * a.cos(), dome_r * 1.05 * a.sin())
        })
        .collect();
    let mut dome_p = vec![v2(0.0, -0.3), v2(dome_r, -0.3)];
    dome_p.extend(profile);
    m.tint = 2.0;
    m.once(
        at(turned(&dome_p, 32), v3(c.x, base_y, c.z)),
        Stuff::Plaster,
    );
    for r in 0..8 {
        let a = TAU * r as f64 / 8.0;
        let path: Vec<DVec3> = (0..=8)
            .map(|i| {
                let t = FRAC_PI_4 * 2.0 * i as f64 / 8.0;
                v3(
                    c.x + a.cos() * (dome_r + 0.05) * t.cos(),
                    base_y + (dome_r * 1.05 + 0.05) * t.sin(),
                    c.z + a.sin() * (dome_r + 0.05) * t.cos(),
                )
            })
            .collect();
        hung(m, |m| {
            m.once(crate::building_trim::tube(&path, 0.07, 6), Stuff::Plaster);
        });
    }
    m.tint = 0.0;
    // the finial: a gilt spire through three balls, largest at the foot, and a little crescent,
    // hung on the cupola
    let bears = m.bears;
    m.bears = false;
    let spire_base = base_y + dome_r * 1.05;
    let top = c.y + s.minaret_top;
    m.once(
        crate::building_trim::tube(
            &[v3(c.x, spire_base - 0.3, c.z), v3(c.x, top - 0.4, c.z)],
            0.09,
            8,
        ),
        Stuff::Gilt,
    );
    let mut y = spire_base + 0.4;
    for (i, d) in [2.0, 1.6, 1.15].iter().enumerate() {
        let r = d * 0.5;
        let ball: Vec<DVec2> = (0..=12)
            .map(|q| {
                let a = -PI * 0.5 + PI * q as f64 / 12.0;
                v2(r * a.cos(), r + r * a.sin())
            })
            .collect();
        m.once(at(turned(&ball, 24), v3(c.x, y, c.z)), Stuff::Gilt);
        y += d + 0.35 + 0.1 * i as f64;
    }
    let _ = rng;
    m.once(
        at(
            turned(
                &[v2(0.0, 0.0), v2(0.18, 0.0), v2(0.22, 0.25), v2(0.0, 0.4)],
                12,
            ),
            v3(c.x, top - 0.4, c.z),
        ),
        Stuff::Gilt,
    );
    m.bears = bears;
}

/// Turns a panel drawn along +X to run along `along`.
fn rotate_panel(mut mesh: PieceMesh, along: DVec3) -> PieceMesh {
    let t = wall_turn(along);
    for v in &mut mesh.vertices {
        v.pos = (t * DVec3::from(v.pos.map(f64::from))).as_vec3().to_array();
        v.normal = (t * DVec3::from(v.normal.map(f64::from)))
            .as_vec3()
            .to_array();
    }
    mesh
}

/// A net of lozenges in relief (`sebka`) over a panel `w` by `h`, its foot at `at` on a wall
/// running along `along`: each lozenge is a carved ring of its own, `cell` wide, its ribs `bar`
/// wide and `thick` deep; neighbouring rings share their ribs, so the net interlaces.
#[allow(clippy::too_many_arguments)]
fn sebka(
    m: &mut BuildingModel,
    at: DVec3,
    along: DVec3,
    w: f64,
    h: f64,
    cell: f64,
    bar: f64,
    thick: f64,
) {
    let ch = cell * 1.5;
    let (rx, ry) = (cell * 0.5 + bar * 0.5, ch * 0.5 + bar * 0.5);
    let lozenge = |rx: f64, ry: f64| -> Vec<DVec2> {
        (0..24)
            .map(|q| {
                let a = TAU * q as f64 / 24.0;
                let (ca, sa) = (a.cos(), a.sin());
                let k = 1.0 / (ca.abs() / rx + sa.abs() / ry);
                // sides curve in, tips swell into small lobes
                let pinch = 1.0 - 0.16 * (2.0 * a).sin().abs();
                v2(ca * k * pinch, sa * k * pinch)
            })
            .collect()
    };
    let mut inner = lozenge(rx - bar * 1.4, ry - bar * 1.6);
    inner.reverse();
    let ring = pierced(&lozenge(rx, ry), &[inner], thick);
    let id = m.shape(ring, Stuff::Sandstone);
    let turn = wall_turn(along);
    let along = along.normalize();
    let nx = (w / cell).floor() as i32;
    let ny = (h / (ch * 0.5)).floor() as i32;
    for j in 0..ny {
        let y = ry + ch * 0.5 * j as f64;
        if y + ry > h {
            break;
        }
        let shift = if j % 2 == 0 { 0.5 } else { 0.0 };
        for i in 0..=nx {
            let x = -w * 0.5 + cell * (i as f64 + shift);
            if x - rx < -w * 0.5 - 1e-6 || x + rx > w * 0.5 + 1e-6 {
                continue;
            }
            m.place(id, at + along * x + DVec3::Y * y, turn, DVec3::ONE);
        }
    }
}

pub const SET: &[Landmark] = &[Landmark {
    id: "koutoubia",
    name: "Koutoubia Mosque and minaret",
    place: "Marrakesh, Morocco",
    year: 1158,
    style: "Almohad",
    build: || {
        built(koutoubia(&MosqueSpec {
            near: true,
            ..MosqueSpec::default()
        }))
    },
}];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn near_koutoubia_can_be_demolished() {
        let m = koutoubia(&MosqueSpec {
            near: true,
            ..MosqueSpec::default()
        })
        .unwrap();
        crate::demolish::demolishable(&m).unwrap();
    }

    #[test]
    fn koutoubia_has_published_measures() {
        let s = MosqueSpec::default();
        let m = koutoubia(&s).unwrap();
        let (lo, hi) = m.bounds().unwrap();
        let floor = m.storeys[0].elevation;
        // the minaret is 77 m to the top of its finial (Wikipedia, "Koutoubia Mosque")
        let height = hi.y - floor;
        assert!((height - 77.0).abs() / 77.0 < 0.02, "{height}");
        // about 90 m wide: inside faces plus the walls
        let inside = m.storeys[0]
            .outline
            .iter()
            .map(|p| p.x)
            .fold(f64::MIN, f64::max)
            * 2.0;
        assert!(
            ((inside + 2.0 * s.wall) - 90.0).abs() / 90.0 < 0.02,
            "{inside}"
        );
        // walls, buttresses and the steps down from the gates
        assert!(hi.x - lo.x < 100.0, "{}", hi.x - lo.x);
        assert!(
            m.pieces.len() > 2000 && m.pieces.len() < 40_000,
            "{}",
            m.pieces.len()
        );
        // same input, same output; 40 % bigger still builds
        assert_eq!(koutoubia(&s).unwrap().pieces.len(), m.pieces.len());
        let big = MosqueSpec {
            width: s.width * 1.4,
            depth: s.depth * 1.4,
            minaret_base: s.minaret_base * 1.4,
            shaft: s.shaft * 1.4,
            lantern: s.lantern * 1.4,
            minaret_top: s.minaret_top * 1.4,
            spring: s.spring * 1.4,
            arcade: s.arcade * 1.4,
            ..s
        };
        assert!(koutoubia(&big).is_ok());
        let stuffs: std::collections::HashSet<_> = m.shapes.iter().map(|x| x.stuff).collect();
        for st in [
            Stuff::Plaster,
            Stuff::Sandstone,
            Stuff::GlazedTile,
            Stuff::Gilt,
            Stuff::PaintedWood,
            Stuff::Terracotta,
        ] {
            assert!(stuffs.contains(&st), "{st:?}");
        }
    }
}
