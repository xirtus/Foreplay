// SPDX-License-Identifier: MPL-2.0
//! A fortified earth house of the southern valleys (`tighremt`), as at Ait Benhaddou or in the
//! Dades and Draa valleys (`foreplay-polyamour::morocco_kasbah`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Built as such houses are: a plinth of river stones, then walls of rammed earth (`pisé`)
//! poured lift by lift in wooden forms about 2 m long and 0.8 m high, each lift a little
//! narrower than the one below so the walls lean in; four corner towers rising above the walls
//! and tapering to their tops; the upper parts in sun-dried mud brick, laid in relief into
//! lozenges and chevrons; stepped merlons and corner horns; small windows with palm-wood lintels
//! and grilles; palm-trunk beams whose ends show through the walls; a light well in the middle.
//!
//! Measures typical of these houses (Wikipedia, "Tighremt" and "Kasbah"): 12 to 15 m square,
//! towers 15 to 20 m high, lifts of 0.6 to 0.9 m. They are typical, not taken from one house.

use crate::building_model::{BuildingModel, Storey, Stuff};
use crate::building_pieces::PieceMesh;
use crate::building_trim::soft_box;
use crate::handmade_kit::{Rng, log, noise2, rug, stone, v2, v3, vessel};
use crate::landmark_set::{Landmark, built};
use crate::moorish_arch::{MoorishHead, merlon, opening, pierced};
use bevy_math::{DMat3, DVec2, DVec3};

/// Measures of the house, in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KasbahSpec {
    pub seed: u64,
    /// Side of the square plan at the foot of the walls.
    pub side: f64,
    /// Side of a corner tower at its foot, and its height above the plinth.
    pub tower: f64,
    pub tower_height: f64,
    /// Height of the walls between the towers.
    pub wall_height: f64,
    /// Wall thickness at the foot, and how far each lift steps in.
    pub wall: f64,
    pub batter: f64,
    /// Height of one lift of rammed earth and length of one form.
    pub lift: f64,
    pub form: f64,
    /// Side of the light well in the middle.
    pub well: f64,
}

impl Default for KasbahSpec {
    fn default() -> Self {
        Self {
            seed: 9,
            side: 14.0,
            tower: 3.8,
            tower_height: 17.0,
            wall_height: 11.6,
            wall: 0.75,
            batter: 0.035,
            lift: 0.82,
            form: 2.1,
            well: 3.6,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KasbahError {
    TooSmall,
}

impl std::error::Error for KasbahError {}

impl std::fmt::Display for KasbahError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "the towers, walls or light well do not fit the plan")
    }
}

impl KasbahSpec {
    /// A valley side falling to +X when no ground is given.
    pub fn ground(&self, x: f64, z: f64) -> f64 {
        -0.06 * x + 0.02 * z + 0.25 * (noise2(x * 0.12, z * 0.12, self.seed) - 0.5)
    }
}

fn rect(u0: f64, u1: f64, y0: f64, y1: f64) -> Vec<DVec2> {
    vec![v2(u0, y0), v2(u1, y0), v2(u1, y1), v2(u0, y1)]
}

fn turn_along(along: DVec3) -> DMat3 {
    DMat3::from_cols(along, DVec3::Y, along.cross(DVec3::Y))
}

fn moved(mut mesh: PieceMesh, by: DVec3) -> PieceMesh {
    for v in &mut mesh.vertices {
        v.pos = (DVec3::from(v.pos.map(f64::from)) + by)
            .as_vec3()
            .to_array();
    }
    mesh
}

/// The four faces of a square, each as (out, along) with `along x Y = out`.
const FACES: [(DVec3, DVec3); 4] = [
    (DVec3::Z, DVec3::X),
    (DVec3::X, DVec3::NEG_Z),
    (DVec3::NEG_Z, DVec3::NEG_X),
    (DVec3::NEG_X, DVec3::Z),
];

/// The house on its own valley side.
pub fn tighremt(s: &KasbahSpec) -> Result<BuildingModel, KasbahError> {
    tighremt_on(s, &|x, z| s.ground(x, z))
}

/// The house on ground of your own; `ground(x, z)` is the height of the land.
pub fn tighremt_on(
    s: &KasbahSpec,
    ground: &dyn Fn(f64, f64) -> f64,
) -> Result<BuildingModel, KasbahError> {
    if s.side < 2.0 * s.tower + 2.0
        || s.well > s.side - 2.0 * s.tower
        || s.tower_height < s.wall_height + 2.0
        || s.lift < 0.3
        || s.form < 0.8
    {
        return Err(KasbahError::TooSmall);
    }
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let mut rng = Rng::new(s.seed);
    let h = s.side * 0.5;
    let (mut lo, mut hi) = (f64::MAX, f64::MIN);
    for i in 0..=8 {
        for j in 0..=8 {
            let g = ground(-h + s.side * i as f64 / 8.0, -h + s.side * j as f64 / 8.0);
            lo = lo.min(g);
            hi = hi.max(g);
        }
    }
    // ----- plinth of river stones laid in clay, from below the lowest ground to above the highest
    let plinth_top = hi + 0.55;
    let shapes: Vec<u32> = (0..18)
        .map(|_| {
            let sz = v3(
                rng.span(0.28, 0.55),
                rng.span(0.16, 0.28),
                rng.span(0.25, 0.4),
            );
            m.shape(stone(sz, rng.span(0.05, 0.25), rng.seed()), Stuff::Granite)
        })
        .collect();
    for (out, along) in FACES {
        let mut y = lo - 0.25;
        let mut course = 0;
        while y < plinth_top - 0.08 {
            let mut u = -h - 0.1 + if course % 2 == 1 { 0.22 } else { 0.0 };
            while u < h + 0.1 {
                let p = along * u + out * (h - s.wall * 0.5 + rng.pm(0.04)) + DVec3::Y * (y + 0.1);
                // only where the stone is not buried
                if y + 0.3 > ground(p.x, p.z) - 0.1 {
                    m.place(
                        shapes[rng.below(shapes.len())],
                        p,
                        turn_along(along) * DMat3::from_rotation_y(rng.pm(0.15)),
                        DVec3::ONE,
                    );
                }
                u += rng.span(0.36, 0.5);
            }
            y += 0.2;
            course += 1;
        }
    }
    m.tint = 0.0;
    blocks(
        &mut m,
        v3(-h + s.wall * 0.2, lo - 0.25, -h + s.wall * 0.2),
        v3(h - s.wall * 0.2, plinth_top - 0.04, h - s.wall * 0.2),
        0.05,
        Stuff::Earth,
    );

    // ----- the walls: lifts of rammed earth, each pour a piece of its own
    let base = plinth_top;
    let lifts = (s.wall_height / s.lift).round() as i32;
    let tower_lifts = (s.tower_height / s.lift).round() as i32;
    let brick_from = lifts - 3; // the top of the walls is mud brick with relief
    let t = s.tower;
    let storey_h = s.wall_height / 3.0;
    m.tint = 0.0;
    for (k, (out, along)) in FACES.iter().enumerate() {
        for l in 0..lifts {
            let y = base + s.lift * l as f64;
            let inset = s.batter * l as f64;
            let half = h - inset;
            // the wall runs between the towers
            let (u0, u1) = (-half + t - inset * 0.5, half - t + inset * 0.5);
            let n = ((u1 - u0) / s.form).round().max(1.0) as i32;
            let fl = (u1 - u0) / n as f64;
            for f in 0..n {
                let (a, b) = (u0 + fl * f as f64, u0 + fl * (f + 1) as f64);
                let mut holes = Vec::new();
                // small windows high up; the door in the front face
                let mid = (a + b) * 0.5;
                let storey = ((y - base) / storey_h).floor() as i32;
                let in_lift = y - base - storey as f64 * storey_h;
                if l >= 4
                    && l < brick_from
                    && f % 2 == 1
                    && in_lift < s.lift * 0.9
                    && (l + k as i32) % 2 == 0
                {
                    holes.push(rect(mid - a - 0.22, mid - a + 0.22, 0.18, s.lift - 0.12));
                }
                let pieces_top = s.lift;
                let door_here = k == 0 && mid.abs() < fl * 0.51 && l < 3;
                if door_here {
                    continue; // the doorway cuts through three lifts; framed below
                }
                // the top lifts are mud brick rather than rammed earth: a paler earth
                let stuff = if l >= brick_from {
                    Stuff::Adobe
                } else {
                    Stuff::Earth
                };
                let mesh = pierced(
                    &rect(0.0, b - a - 0.002, 0.0, pieces_top),
                    &holes,
                    s.wall - inset * 0.3,
                );
                m.tint = if l >= brick_from { 1.0 } else { 0.0 };
                let id = m.shape(mesh, stuff);
                let at = *along * a + *out * (half - (s.wall - inset * 0.3) * 0.5) + DVec3::Y * y;
                m.place(
                    id,
                    at,
                    turn_along(*along) * DMat3::from_rotation_y(rng.pm(0.003)),
                    DVec3::ONE,
                );
                if !holes.is_empty() {
                    window(
                        &mut m,
                        &mut rng,
                        *along * mid + *out * half + DVec3::Y * (y + 0.18),
                        *along,
                        *out,
                    );
                }
            }
        }
        // relief of mud brick in the top band of each wall: lozenges and chevrons
        let top_half = h - s.batter * lifts as f64;
        let band_half = h - s.batter * (brick_from as f64 + 1.2);
        let y = base + s.lift * (brick_from as f64 + 0.2);
        let w = 2.0 * (top_half - t) - 0.3;
        m.tint = 1.0;
        m.once(
            moved(
                rotate(relief(w, s.lift * 2.4, 0.36, 0.09), *along),
                *out * (band_half - 0.01) + DVec3::Y * y,
            ),
            Stuff::Adobe,
        );
        // merlons along the wall top
        let mer = m.shape(merlon(0.5, 0.65, 2, 0.4), Stuff::Adobe);
        let nm = (w / 0.85).floor() as i32;
        for q in 0..nm {
            let u = -w * 0.5 + w * (q as f64 + 0.5) / nm as f64;
            m.place(
                mer,
                *along * u + *out * (top_half - 0.25) + DVec3::Y * (base + s.lift * lifts as f64),
                turn_along(*along),
                DVec3::ONE,
            );
        }
        // palm-trunk beam ends through the wall at each floor
        let beam = m.shape(log(0.7, 0.09, 0.08, 0.01, rng.seed()), Stuff::Bark);
        for storey in 1..3 {
            let yb = base + storey_h * storey as f64 - 0.1;
            let half = h - s.batter * ((yb - base) / s.lift);
            let nb = ((2.0 * (half - t)) / 0.7).floor() as i32;
            for q in 0..nb {
                let u = -(half - t) + 0.35 + 0.7 * q as f64;
                let p = *along * u + *out * (half - 0.4) + DVec3::Y * yb;
                m.place(
                    beam,
                    p,
                    DMat3::from_cols(*out, DVec3::Y, out.cross(DVec3::Y))
                        * DMat3::from_rotation_x(rng.pm(0.5)),
                    DVec3::ONE,
                );
            }
        }
    }
    // ----- the corner towers: taller, tapering, decorated at the top, with horns
    for (k, (out, along)) in FACES.iter().enumerate() {
        // the tower at the +along end of this face
        let corner = *along * h + *out * h;
        for l in 0..tower_lifts {
            let y = base + s.lift * l as f64;
            let shrink = s.batter * 1.4 * l as f64;
            let ts = t - shrink * 0.6;
            let mut holes = Vec::new();
            if l > 4 && l < tower_lifts - 4 && (l + k as i32) % 3 == 0 {
                holes.push(rect(ts * 0.5 - 0.2, ts * 0.5 + 0.2, 0.15, s.lift - 0.15));
            }
            // two faces of the tower belong to this corner: out and along
            for (face_out, face_along) in [(*out, *along), (*along, -*out)] {
                let c = corner - *along * (ts * 0.5 + shrink) - *out * (ts * 0.5 + shrink);
                let start = c + face_out * (ts * 0.5) - face_along * (ts * 0.5);
                let mesh = pierced(&rect(0.0, ts, 0.0, s.lift), &holes, 0.6);
                let decorated = l >= tower_lifts - 4;
                m.tint = if decorated { 1.0 } else { 0.0 };
                let id = m.shape(mesh, Stuff::Adobe);
                m.place(
                    id,
                    start - face_out * 0.3 + DVec3::Y * y,
                    turn_along(face_along),
                    DVec3::ONE,
                );
                if !holes.is_empty() {
                    window(
                        &mut m,
                        &mut rng,
                        start + face_along * (ts * 0.5) + DVec3::Y * (y + 0.15),
                        face_along,
                        face_out,
                    );
                }
            }
            // the two inner faces of the tower, towards the house
            for (face_out, face_along) in [(-*out, -*along), (-*along, *out)] {
                let c = corner - *along * (ts * 0.5 + shrink) - *out * (ts * 0.5 + shrink);
                let start = c + face_out * (ts * 0.5) - face_along * (ts * 0.5);
                let mesh = pierced(&rect(0.0, ts, 0.0, s.lift), &[], 0.6);
                m.tint = 0.0;
                let id = m.shape(mesh, Stuff::Adobe);
                m.place(
                    id,
                    start - face_out * 0.3 + DVec3::Y * y,
                    turn_along(face_along),
                    DVec3::ONE,
                );
            }
        }
        // relief panels on the outer faces of the tower top
        let shrink = s.batter * 1.4 * (tower_lifts - 4) as f64;
        let ts = t - shrink * 0.6;
        let c = corner - *along * (ts * 0.5 + shrink) - *out * (ts * 0.5 + shrink);
        for (face_out, face_along) in [(*out, *along), (*along, -*out)] {
            m.tint = 1.0;
            let p = relief(ts - 0.3, s.lift * 3.2, 0.3, 0.08);
            // carved into the face of the top lifts: ornament, hung on the tower
            let bears = m.bears;
            m.bears = false;
            m.once(
                moved(
                    rotate(p, face_along),
                    c + face_out * (ts * 0.5 + 0.02)
                        + DVec3::Y * (base + s.lift * (tower_lifts - 4) as f64 + 0.15),
                ),
                Stuff::Adobe,
            );
            m.bears = bears;
        }
        // merlons and the four horns at the top of the tower
        let top = base + s.lift * tower_lifts as f64;
        let mer = m.shape(merlon(0.45, 0.6, 2, 0.35), Stuff::Adobe);
        for (face_out, face_along) in FACES {
            for q in 0..3 {
                let u = -ts * 0.5 + ts * (q as f64 + 0.5) / 3.0;
                m.place(
                    mer,
                    c + face_out * (ts * 0.5 - 0.2) + face_along * u + DVec3::Y * top,
                    turn_along(face_along),
                    DVec3::ONE,
                );
            }
        }
        for (a, b) in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
            let p = c + DVec3::X * (a * (ts * 0.5 - 0.2)) + DVec3::Z * (b * (ts * 0.5 - 0.2));
            m.once(
                moved(
                    soft_box(v3(-0.2, 0.0, -0.2), v3(0.2, 1.05, 0.2), 0.08),
                    p + DVec3::Y * top,
                ),
                Stuff::Adobe,
            );
        }
        m.block(
            c + v3(-ts * 0.5 + 0.3, top - 0.3, -ts * 0.5 + 0.3),
            c + v3(ts * 0.5 - 0.3, top, ts * 0.5 - 0.3),
            0.03,
            Stuff::Earth,
        );
    }

    // ----- the front door: palm-wood lintel, earthen arch, a door of planks with iron studs
    let (fo, fa) = FACES[0];
    let door_w = 1.5;
    let door_h = s.lift * 3.0;
    let half0 = h;
    let around = crate::wall_layup::prism(
        &crate::wall_layup::round_doorway(
            &rect(-s.form * 0.5, s.form * 0.5, 0.0, door_h),
            &opening(door_w, door_h - 1.0, MoorishHead::ROUND),
        ),
        s.wall,
    );
    m.tint = 0.0;
    let did = m.shape(around, Stuff::Adobe);
    m.place(
        did,
        fo * (half0 - s.wall * 0.5) + DVec3::Y * base,
        turn_along(fa),
        DVec3::ONE,
    );
    m.tint = 1.0;
    let leaf = soft_box(
        v3(0.0, 0.0, -0.04),
        v3(door_w * 0.5, door_h - 1.0, 0.04),
        0.01,
    );
    let lid = m.shape(leaf, Stuff::Timber);
    for sg in [-1.0, 1.0] {
        let hinge = fa * (sg * door_w * 0.5) + fo * (half0 - s.wall * 0.7) + DVec3::Y * base;
        let d = (-fa * sg * 0.4 - fo * 0.9).normalize();
        m.place(lid, hinge, turn_along(d), DVec3::ONE);
    }
    // a step up from the ground
    let g = ground(0.0, half0 + 0.6);
    if base - g > 0.1 {
        m.block(
            fa * -1.1 + fo * (half0 - 0.1) + DVec3::Y * (g - 0.2),
            fa * 1.1 + fo * (half0 + 0.7) + DVec3::Y * (base - 0.02),
            0.06,
            Stuff::Granite,
        );
    }

    // ----- floors on palm beams and reed mats, the light well open in the middle
    let storey_h = s.wall_height / 3.0;
    let inner = h - s.wall;
    let wh = s.well * 0.5;
    m.tint = 0.0;
    for storey in 1..3 {
        let y = base + storey_h * storey as f64;
        for (u0, u1, v0, v1) in [
            (-inner, inner, -inner, -wh),
            (-inner, inner, wh, inner),
            (-inner, -wh, -wh, wh),
            (wh, inner, -wh, wh),
        ] {
            floor_bay(&mut m, &mut rng, [u0, u1, v0, v1], y, 0.28);
        }
    }
    // roof terrace
    let yr = base + s.wall_height - 0.2;
    for (u0, u1, v0, v1) in [
        (-inner, inner, -inner, -wh),
        (-inner, inner, wh, inner),
        (-inner, -wh, -wh, wh),
        (wh, inner, -wh, wh),
    ] {
        floor_bay(&mut m, &mut rng, [u0, u1, v0, v1], yr, 0.32);
    }
    // the light well's own walls, on the first storey and above
    for (out, along) in FACES {
        for storey in 0..3 {
            let y = base + storey_h * storey as f64;
            // mud brick in two panels either side of the doorway, the lintel over it
            let top = storey_h - 0.3;
            for (a, b) in [(-wh - 0.2, -0.5), (0.5, wh + 0.2)] {
                let id = m.shape(pierced(&rect(a, b, 0.0, top), &[], 0.4), Stuff::Adobe);
                m.place(
                    id,
                    out * (wh + 0.2) + DVec3::Y * y,
                    turn_along(along),
                    DVec3::ONE,
                );
            }
            let id = m.shape(pierced(&rect(-0.5, 0.5, 2.2, top), &[], 0.4), Stuff::Adobe);
            m.place(
                id,
                out * (wh + 0.2) + DVec3::Y * y,
                turn_along(along),
                DVec3::ONE,
            );
        }
    }
    // a few things inside on the ground floor: a rug, jars, a grinding stone; they bear nothing
    m.bears = false;
    let f = base;
    m.tint = 5.0;
    let flat = |_x: f64, _z: f64| f;
    m.once(
        rug(v3(0.0, f, -inner * 0.6), 2.6, 1.6, 0.05, &flat, rng.seed()),
        Stuff::Cloth,
    );
    m.tint = 0.0;
    let jar = vessel(
        &[
            v2(0.1, 0.0),
            v2(0.22, 0.18),
            v2(0.24, 0.42),
            v2(0.13, 0.62),
            v2(0.1, 0.66),
            v2(0.12, 0.68),
        ],
        0.02,
        18,
    );
    let jid = m.shape(jar, Stuff::Terracotta);
    for (x, z) in [
        (-inner + 0.4, -inner + 0.4),
        (-inner + 0.9, -inner + 0.35),
        (inner - 0.4, -inner + 0.5),
    ] {
        m.place(
            jid,
            v3(x, f, z),
            DMat3::from_rotation_y(rng.pm(3.0)),
            DVec3::ONE,
        );
    }

    let sq = |a: f64| vec![v2(-a, -a), v2(a, -a), v2(a, a), v2(-a, a)];
    let mut well = sq(wh);
    well.reverse();
    for storey in 0..3 {
        m.storeys.push(Storey {
            outline: sq(inner),
            holes: vec![well.clone()],
            elevation: base + storey_h * storey as f64,
            height: storey_h,
        });
    }
    Ok(m)
}

/// A small window: a palm-wood lintel and sill, and a grille of split palm, set at the outer
/// face; `at` is the bottom middle of the opening on the face.
/// A box laid as blocks no wider than 3 m each way, as a demolition would find a footing.
fn blocks(m: &mut BuildingModel, lo: DVec3, hi: DVec3, bevel: f64, stuff: Stuff) {
    let (nx, nz) = (
        ((hi.x - lo.x) / 3.0).ceil().max(1.0),
        ((hi.z - lo.z) / 3.0).ceil().max(1.0),
    );
    for i in 0..nx as usize {
        for j in 0..nz as usize {
            let x0 = lo.x + (hi.x - lo.x) * i as f64 / nx;
            let x1 = lo.x + (hi.x - lo.x) * (i + 1) as f64 / nx;
            let z0 = lo.z + (hi.z - lo.z) * j as f64 / nz;
            let z1 = lo.z + (hi.z - lo.z) * (j + 1) as f64 / nz;
            m.block(v3(x0, lo.y, z0), v3(x1, hi.y, z1), bevel, stuff);
        }
    }
}

/// One bay of an upper floor or the roof, `[u0, u1, v0, v1]` in plan, its top at `y`, `deep`
/// thick: palm trunks across the short way, a layer of split reeds, then rammed earth in
/// pieces about 3 m square. Palm trunks span 3 to 4 m in the oases (Wikipedia, "Kasbah").
fn floor_bay(m: &mut BuildingModel, rng: &mut Rng, [u0, u1, v0, v1]: [f64; 4], y: f64, deep: f64) {
    let bears = m.bears;
    m.bears = true;
    let along_x = (u1 - u0) < (v1 - v0);
    let span = if along_x { u1 - u0 } else { v1 - v0 };
    let run = if along_x { v1 - v0 } else { u1 - u0 };
    let n = (run / 0.55).floor().max(1.0) as usize;
    let r = 0.085;
    for i in 0..n {
        let t = (i as f64 + 0.5) / n as f64;
        let id = m.shape(log(span + 0.3, r, r * 0.85, 0.02, rng.seed()), Stuff::Bark);
        let (at, turn) = if along_x {
            (v3(u0 - 0.15, y - deep - r, v0 + run * t), DMat3::IDENTITY)
        } else {
            (
                v3(u0 + run * t, y - deep - r, v0 - 0.15),
                DMat3::from_rotation_y(-std::f64::consts::FRAC_PI_2),
            )
        };
        m.place(
            id,
            at,
            turn * DMat3::from_rotation_x(rng.pm(0.6)),
            DVec3::ONE,
        );
    }
    m.bears = false;
    blocks(
        m,
        v3(u0, y - deep, v0),
        v3(u1, y - deep + 0.04, v1),
        0.01,
        Stuff::Thatch,
    );
    m.bears = true;
    blocks(
        m,
        v3(u0, y - deep + 0.04, v0),
        v3(u1, y, v1),
        0.04,
        Stuff::Earth,
    );
    m.bears = bears;
}

fn window(m: &mut BuildingModel, rng: &mut Rng, at: DVec3, along: DVec3, out: DVec3) {
    let bears = m.bears;
    m.bears = false;
    window_in(m, rng, at, along, out);
    m.bears = bears;
}

fn window_in(m: &mut BuildingModel, rng: &mut Rng, at: DVec3, along: DVec3, out: DVec3) {
    let turn = turn_along(along);
    let lintel = soft_box(v3(-0.42, 0.0, -0.08), v3(0.42, 0.1, 0.12), 0.015);
    let lid = m.shape(lintel, Stuff::Timber);
    m.tint = 0.0;
    m.place(
        lid,
        at + DVec3::Y * (0.82 - 0.18 - 0.12 + rng.pm(0.01)),
        turn,
        DVec3::ONE,
    );
    let bar = soft_box(v3(-0.015, 0.0, -0.015), v3(0.015, 0.5, 0.015), 0.004);
    let bid = m.shape(bar, Stuff::Timber);
    for i in 0..4 {
        m.place(
            bid,
            at + along * (-0.15 + 0.1 * i as f64) - out * 0.15,
            turn,
            DVec3::ONE,
        );
    }
}

fn rotate(mut mesh: PieceMesh, along: DVec3) -> PieceMesh {
    let t = turn_along(along);
    for v in &mut mesh.vertices {
        v.pos = (t * DVec3::from(v.pos.map(f64::from))).as_vec3().to_array();
        v.normal = (t * DVec3::from(v.normal.map(f64::from)))
            .as_vec3()
            .to_array();
    }
    mesh
}

/// A band of mud-brick relief `w` wide and `h` high, centred across, its back on z = 0 and
/// standing out `depth`: rows of lozenges between two rows of chevron teeth, all as one skin
/// of projecting brick with the openings showing the wall behind.
fn relief(w: f64, h: f64, cell: f64, depth: f64) -> PieceMesh {
    let outer = rect(-w * 0.5, w * 0.5, 0.0, h);
    let mut holes = Vec::new();
    let n = ((w - 0.2) / cell).floor() as i32;
    let x0 = -(n as f64) * cell * 0.5;
    // teeth along the foot and the head
    for (yb, up) in [(0.06, true), (h - 0.06, false)] {
        for i in 0..n {
            let cx = x0 + cell * (i as f64 + 0.5);
            let r = cell * 0.32;
            let tri = if up {
                vec![v2(cx - r, yb), v2(cx + r, yb), v2(cx, yb + r * 1.2)]
            } else {
                vec![v2(cx + r, yb), v2(cx - r, yb), v2(cx, yb - r * 1.2)]
            };
            holes.push(tri);
        }
    }
    // lozenges in the middle, two rows offset
    let rows = (((h - 0.3 - cell * 1.2) / (cell * 0.9)).floor() as i32).max(1);
    for j in 0..rows {
        let cy = 0.15 + cell * 0.6 + cell * 0.45 + cell * 0.9 * j as f64;
        let shift = if j % 2 == 0 { 0.0 } else { 0.5 };
        for i in 0..n {
            let cx = x0 + cell * (i as f64 + 0.5 + shift);
            if cx + cell * 0.4 > w * 0.5 - 0.06 {
                continue;
            }
            let (rx, ry) = (cell * 0.3, cell * 0.4);
            holes.push(vec![
                v2(cx, cy - ry),
                v2(cx + rx, cy),
                v2(cx, cy + ry),
                v2(cx - rx, cy),
            ]);
        }
    }
    let mut mesh = pierced(&outer, &holes, depth);
    for v in &mut mesh.vertices {
        v.pos[2] += (depth * 0.5) as f32;
    }
    mesh
}

pub const SET: &[Landmark] = &[Landmark {
    id: "tighremt",
    name: "Earth tower house (tighremt)",
    place: "Draa valley, Morocco",
    year: 1850,
    style: "Southern Moroccan rammed earth",
    build: || built(tighremt(&KasbahSpec::default())),
}];

#[cfg(test)]
mod tests {
    #[test]
    fn kasbah_can_be_demolished() {
        let m = super::tighremt(&super::KasbahSpec::default()).unwrap();
        crate::demolish::demolishable(&m).unwrap();
    }

    use super::*;

    #[test]
    fn tighremt_has_lifts_towers_and_measured_size() {
        let s = KasbahSpec::default();
        let m = tighremt(&s).unwrap();
        let (lo, hi) = m.bounds().unwrap();
        // 14 m square at the foot (typical, see the top of the file), plus the stones of the plinth
        let w = hi.x - lo.x;
        assert!(w > s.side - 0.1 && w < s.side + 0.8, "{w}");
        // the towers rise 17 m above the plinth, with their horns
        let base = m.storeys[0].elevation;
        let top = hi.y - base;
        assert!(top > s.tower_height && top < s.tower_height + 2.0, "{top}");
        assert!(
            m.pieces.len() > 800 && m.pieces.len() < 40_000,
            "{}",
            m.pieces.len()
        );
        assert_eq!(tighremt(&s).unwrap().pieces.len(), m.pieces.len());
        let big = KasbahSpec {
            side: s.side * 1.4,
            tower: s.tower * 1.4,
            tower_height: s.tower_height * 1.4,
            wall_height: s.wall_height * 1.4,
            well: s.well * 1.4,
            ..s
        };
        assert!(tighremt(&big).unwrap().pieces.len() > m.pieces.len());
        let stuffs: std::collections::HashSet<_> = m.shapes.iter().map(|x| x.stuff).collect();
        for st in [
            Stuff::Adobe,
            Stuff::Granite,
            Stuff::Timber,
            Stuff::Bark,
            Stuff::Earth,
        ] {
            assert!(stuffs.contains(&st), "{st:?}");
        }
    }
}
