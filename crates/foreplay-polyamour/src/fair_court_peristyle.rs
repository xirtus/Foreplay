// SPDX-License-Identifier: MPL-2.0
//! The Peristyle of 1893 with the Columbian Arch, the Music Hall and the Casino
//! (`foreplay-polyamour::fair_court_peristyle`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Charles B. Atwood's screen between the Grand Basin and Lake Michigan. What is published:
//!
//! - 234 ft of walk from each corner building to the arch and 24 columns on each side of it for
//!   the states and territories (Scientific American, 11 November 1893; Bancroft, "The Book of
//!   the Fair"); 60 ft wide, 60 ft high and nearly 100 columns in all ("The Dream City", 1893).
//!   Rows of 12 with bays of 18 ft give both numbers: 13 bays make 234 ft, and four rows on both
//!   sides make 96 columns, 48 of them in the two outer rows.
//! - Music Hall and Casino 246 by 145 ft, and how they and the colonnade lie (Union News map of
//!   the grounds, 1893; the last digits of the sizes are worn, so they were checked on its scale).
//! - Everything else is an ESTIMATE scaled from W. H. Jackson's photographs of 1893: "Peristyle
//!   and the Water Gate, from Grand Basin" (heights against the 60 ft of the colonnade),
//!   "MacMonnies' Fountain, from Grand Plaza" (widths of the arch against the 234 ft), and plate
//!   27 of the "Official Views" for the Casino.
//!
//! The front (+Z) looks over the basin, the lake is behind; +X is to the right seen from the
//! basin, which is south, where the Casino stands.
//!
//! Left out because they were figures and are not faked here: the quadriga with its outriders,
//! the two groups of Navigation and Discovery, the angels over the arch and the 85 statues on the
//! balustrades. Their pedestals stand empty.

use crate::building_model::{BuildingModel, Stuff};
use crate::building_trim::{shifted, soft_box, window_sill};
use crate::classical::*;
use crate::classical_run::{BalustradeSpec, Run, balustrade};
use crate::classical_wall::{Hood, hood, surround};
use crate::fair_court_kit::*;
use crate::fair_frame::hang_staff;
use crate::fair_peristyle_frame::{Hall, arch_frame, hall_frame, hall_skin, walk_frame};
use crate::fair_pieces::seal;
use crate::roman_arch::{Coffer, vault_web};
use bevy_math::{DVec2, DVec3};
use std::f64::consts::{FRAC_PI_2, PI};

/// Measures of the Peristyle in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PeristyleSpec {
    /// Each colonnade from the arch to the corner building.
    pub walk: f64,
    /// Bays of one colonnade; one column fewer stands in a row.
    pub bays: u32,
    /// Over the outer faces of the frieze.
    pub width: f64,
    /// Floor to the top of the cornice.
    pub height: f64,
    pub diameter: f64,
    /// Column with base and capital.
    pub column: f64,
    /// Square block under the base.
    pub plinth: f64,
    /// Cornice to the top of the pedestals on the roof.
    pub parapet: f64,
    /// Front of the arch over the pedestals of its columns.
    pub arch_width: f64,
    /// Clear opening of the arch.
    pub opening: f64,
    /// Height of the pedestals and of the columns of the arch.
    pub arch_pedestal: f64,
    pub arch_column: f64,
    /// Top of the attic and of the stepped base of the quadriga.
    pub attic_top: f64,
    pub steps_top: f64,
    /// Water below the floor.
    pub water: f64,
    /// Length and width of the Music Hall and the Casino; 0 leaves them off.
    pub hall: [f64; 2],
}

impl Default for PeristyleSpec {
    fn default() -> Self {
        Self {
            walk: 234.0 * FT,
            bays: 13,
            width: 60.0 * FT,
            height: 60.0 * FT,
            diameter: 4.65 * FT,
            column: 46.0 * FT,
            plinth: 2.3 * FT,
            parapet: 7.6 * FT,
            arch_width: 101.0 * FT,
            opening: 40.0 * FT,
            arch_pedestal: 13.0 * FT,
            arch_column: 48.0 * FT,
            attic_top: 99.0 * FT,
            steps_top: 119.0 * FT,
            water: 12.0 * FT,
            hall: [246.0 * FT, 145.0 * FT],
        }
    }
}

impl PeristyleSpec {
    pub fn check(&self) -> Result<(), ClassicalError> {
        check_size("the walk", self.walk, 20.0, 200.0)?;
        check_count("bays", self.bays, 3, 40)?;
        check_size("the width", self.width, 8.0, 50.0)?;
        check_size("the height", self.height, 6.0, 60.0)?;
        check_size("the diameter", self.diameter, 0.3, 5.0)?;
        check_size(
            "the column",
            self.column,
            self.diameter * 6.0,
            self.height * 0.92,
        )?;
        check_size("the plinth", self.plinth, 0.1, self.height * 0.2)?;
        check_size(
            "the entablature",
            self.height - self.column - self.plinth,
            self.height * 0.08,
            self.height * 0.4,
        )?;
        check_size("the parapet", self.parapet, 0.6, 8.0)?;
        check_size("the arch", self.arch_width, self.opening * 1.6, 120.0)?;
        check_size("the opening", self.opening, 3.0, 40.0)?;
        check_size("the pedestal of the arch", self.arch_pedestal, 0.5, 15.0)?;
        check_size("the column of the arch", self.arch_column, 5.0, 40.0)?;
        let body = self.arch_pedestal + self.arch_column;
        check_size(
            "the springing",
            body - self.opening * 0.5 - 0.15 * self.opening,
            self.opening * 0.3,
            60.0,
        )?;
        check_size("the attic", self.attic_top, body * 1.25, body * 2.2)?;
        check_size(
            "the steps",
            self.steps_top,
            self.attic_top + 1.0,
            self.attic_top * 2.0,
        )?;
        check_size("the water", self.water, 0.5, 15.0)?;
        if self.hall[0] > 0.0 {
            check_size(
                "the length of the halls",
                self.hall[0],
                self.width + 25.0,
                200.0,
            )?;
            check_size("the width of the halls", self.hall[1], 22.0, 100.0)?;
        }
        Ok(())
    }
    /// Half the front between the corner buildings.
    pub fn half(&self) -> f64 {
        self.arch_width * 0.5 + self.walk
    }
    fn neck(&self) -> f64 {
        self.diameter * 5.0 / 12.0
    }
    /// Height of the foot of the entablature.
    fn beam(&self) -> f64 {
        self.plinth + self.column
    }
    pub(crate) fn beam_height(&self) -> f64 {
        self.beam()
    }
    fn order(&self) -> Entab {
        let h = self.height - self.beam();
        Entab {
            back: 2.0 * self.neck(),
            brackets: h * 0.22,
            ..Entab::corinthian(h, self.diameter)
        }
    }
}

/// States in the order they joined, as on the frieze towards the basin: from the arch outwards on
/// the north and on the south side. The eleven names next to the arch are read off the
/// photograph; the rest of the order and the lake side are ESTIMATES by the year of joining.
const NAMES: [[&str; 13]; 4] = [
    [
        "MARYLAND",
        "MASSACHUSETTS",
        "VIRGINIA",
        "PENNSYLVANIA",
        "NEW YORK",
        "CONNECTICUT",
        "NEW JERSEY",
        "DELAWARE",
        "NEW HAMPSHIRE",
        "RHODE ISLAND",
        "N CAROLINA",
        "S CAROLINA",
        "VERMONT",
    ],
    [
        "GEORGIA",
        "KENTUCKY",
        "TENNESSEE",
        "OHIO",
        "LOUISIANA",
        "INDIANA",
        "MISSISSIPPI",
        "ILLINOIS",
        "ALABAMA",
        "MAINE",
        "MISSOURI",
        "ARKANSAS",
        "MICHIGAN",
    ],
    [
        "FLORIDA",
        "TEXAS",
        "IOWA",
        "WISCONSIN",
        "CALIFORNIA",
        "MINNESOTA",
        "OREGON",
        "KANSAS",
        "NEVADA",
        "NEBRASKA",
        "COLORADO",
        "N DAKOTA",
        "S DAKOTA",
    ],
    [
        "MONTANA",
        "WASHINGTON",
        "IDAHO",
        "WYOMING",
        "UTAH",
        "ARIZONA",
        "NEW MEXICO",
        "OKLAHOMA",
        "ALASKA",
        "W VIRGINIA",
        "COLUMBIA",
        "INDIAN TERR",
        "UNION",
    ],
];

/// Balustrade on a solid course, with tall pedestals at `posts`, as on the roofs of the court.
/// `pts` lie on the cornice.
fn roof_rail(m: &mut BuildingModel, pts: &[DVec3], closed: bool, posts: &[f64], h: f64, wide: f64) {
    let (low, t) = (h * 0.36, h * 0.30);
    let bears = m.bears;
    m.bears = false;
    let p = [
        v2(t * 0.62, 0.0),
        v2(t * 0.62, low * 0.16),
        v2(t * 0.52, low * 0.24),
        v2(t * 0.52, low * 0.90),
        v2(t * 0.58, low * 0.94),
        v2(t * 0.58, low),
    ];
    rail(m, pts, closed, &solid(&p, t * 0.55), 2.4);
    let up: Vec<DVec3> = pts.iter().map(|p| *p + DVec3::Y * low).collect();
    let bh = h * 0.92 - low;
    let run = Run::new(up, closed);
    balustrade(
        m,
        &run,
        posts,
        &BalustradeSpec {
            height: bh,
            post: wide,
            thick: t * 1.05,
            pitch: bh * 0.27,
            stuff: STAFF,
        },
    );
    let block = m.shape(pedestal(wide * 1.02, h, t * 1.9), STAFF);
    let f = m.shape(field(wide * 0.66, h * 0.50, h * 0.045), STAFF);
    let ground = Run::new(pts.to_vec(), closed);
    for &s in posts {
        let (q, o) = ground.at(s);
        let yaw = o.x.atan2(o.z);
        m.stand(block, q, yaw);
        m.stand(f, q + o * t * 0.952 + DVec3::Y * h * 0.52, yaw);
    }
    m.bears = bears;
}

/// Colonnade from `x = 0` to `x = walk`, both faces, without lettering.
fn colonnade(s: &PeristyleSpec) -> BuildingModel {
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let bay = s.walk / f64::from(s.bays);
    let neck = s.neck();
    let half = s.width * 0.5;
    let axis = half - neck;
    let rows = [axis, axis / 3.0, -axis / 3.0, -axis];
    let col = staff_column(
        &mut m,
        &Shaft {
            order: Order::Corinthian,
            d: s.diameter,
            height: s.column,
            filled: 0.31,
            flutes: 24,
        },
    );
    let pw = 1.46 * s.diameter;
    let plinth = m.shape(
        soft_box(
            v3(-pw * 0.5, 0.0, -pw * 0.5),
            v3(pw * 0.5, s.plinth, pw * 0.5),
            0.012,
        ),
        STAFF,
    );
    for z in rows {
        for i in 1..s.bays {
            let at = v3(bay * f64::from(i), 0.0, z);
            m.stand(plinth, at, 0.0);
            set_column(&mut m, &col, at + DVec3::Y * s.plinth, 0.0);
        }
    }
    let e = s.order();
    let y0 = s.beam();
    entab(
        &mut m,
        &[v3(0.0, y0, half), v3(s.walk, y0, half)],
        false,
        &e,
    );
    entab(
        &mut m,
        &[v3(s.walk, y0, -half), v3(0.0, y0, -half)],
        false,
        &e,
    );
    // beams over the inner rows and across, sunk panels between them
    m.tint = tone::INNER;
    let bh = e.architrave;
    let w = 2.0 * neck;
    let beam = |m: &mut BuildingModel, a: DVec3, b: DVec3| {
        let p = [
            v2(neck, 0.0),
            v2(neck, bh * 0.45),
            v2(neck + 0.02, bh * 0.47),
            v2(neck + 0.02, bh * 0.80),
            v2(neck + 0.10, bh * 0.94),
            v2(neck + 0.10, bh),
        ];
        let mut q: Vec<DVec2> = p.iter().map(|p| v2(-p.x, p.y)).collect();
        q.reverse();
        let ring: Vec<DVec2> = p.into_iter().chain(q).collect();
        m.once(
            run_profile(
                &ring,
                &Run::new(vec![a, b], false).frames(0.0, a.distance(b)),
                false,
            ),
            STAFF,
        );
    };
    for z in &rows[1..3] {
        for i in 0..s.bays {
            let x = |i: u32| bay * f64::from(i);
            beam(&mut m, v3(x(i) + JOINT, y0, *z), v3(x(i + 1), y0, *z));
        }
    }
    for i in 1..s.bays {
        let x = bay * f64::from(i);
        for k in 0..3 {
            beam(
                &mut m,
                v3(x, y0 + 0.002, rows[k] - neck),
                v3(x, y0 + 0.002, rows[k + 1] + neck),
            );
        }
    }
    let (cw, cd) = (bay - w, rows[0] - rows[1] - w);
    let lid = m.shape(
        soft_box(
            v3(-bay * 0.5, 0.0, -(cd + w) * 0.5),
            v3(bay * 0.5, 0.18, (cd + w) * 0.5),
            0.004,
        ),
        STAFF,
    );
    let frame = m.shape(
        moved(
            field(cw * 0.72, cd * 0.72, 0.28),
            bevy_math::DMat3::from_rotation_x(FRAC_PI_2),
            DVec3::ZERO,
        ),
        STAFF,
    );
    let rose = rosette(&mut m, cw.min(cd) * 0.13);
    let roof = m.shape(
        soft_box(
            v3(-bay * 0.5, 0.0, (-half + w) / 3.0),
            v3(bay * 0.5, 0.12, (half - w) / 3.0),
            0.0,
        ),
        Stuff::Lead,
    );
    let top = s.height;
    m.bears = false;
    for i in 0..s.bays {
        let x = bay * (f64::from(i) + 0.5);
        for k in 0..3 {
            let z = (rows[k] + rows[k + 1]) * 0.5;
            m.stand(lid, v3(x, y0 + bh, z), 0.0);
            m.stand(frame, v3(x, y0 + bh, z), 0.0);
            m.place(
                rose,
                v3(x, y0 + bh, z),
                bevy_math::DMat3::from_rotation_x(FRAC_PI_2),
                DVec3::ONE,
            );
        }
        for k in [-1.0, 0.0, 1.0] {
            m.stand(roof, v3(x, top - 0.12, k * (half - w) * 2.0 / 3.0), 0.0);
        }
    }
    m.tint = tone::WALL;
    // the roof slab rests on the backs of the cornices; the balustrade stands over the frieze
    let posts: Vec<f64> = (0..=s.bays)
        .map(|i| (bay * f64::from(i)).clamp(0.7, s.walk - 0.7))
        .collect();
    let back: Vec<f64> = posts.iter().rev().map(|p| s.walk - p).collect();
    let zr = half - 0.42 * s.parapet * 0.30;
    roof_rail(
        &mut m,
        &[v3(0.0, top, zr), v3(s.walk, top, zr)],
        false,
        &posts,
        s.parapet,
        s.diameter * 0.86,
    );
    roof_rail(
        &mut m,
        &[v3(s.walk, top, -zr), v3(0.0, top, -zr)],
        false,
        &back,
        s.parapet,
        s.diameter * 0.86,
    );
    // wreaths over the columns
    m.tint = tone::CARVED;
    let wr = wreath(&mut m, e.frieze * 0.44);
    let yf = y0 + e.architrave + e.frieze * 0.5;
    for i in 1..s.bays {
        let x = bay * f64::from(i);
        m.stand(wr, v3(x, yf, half), 0.0);
        m.stand(wr, v3(x, yf, -half), PI);
    }
    m.tint = tone::WALL;
    // floor of the walk: slabs on a stylobate with two steps down to the terrace
    m.bears = true;
    let fl = m.shape(
        soft_box(
            v3(-bay * 0.25 + JOINT, -0.17, -(half + 0.6) / 5.0 + JOINT),
            v3(bay * 0.25 - JOINT, 0.0, (half + 0.6) / 5.0 - JOINT),
            0.01,
        ),
        STAFF,
    );
    let fl2 = m.shape(
        soft_box(
            v3(-bay * 0.25 + JOINT, -0.34, -(half + 1.0) / 5.0 + JOINT),
            v3(bay * 0.25 - JOINT, -0.17, (half + 1.0) / 5.0 - JOINT),
            0.01,
        ),
        STAFF,
    );
    for i in 0..s.bays {
        let x = bay * (f64::from(i) + 0.5);
        for q in [-0.25, 0.25] {
            for k in -2..=2 {
                m.stand(
                    fl,
                    v3(x + bay * q, 0.0, f64::from(k) * (half + 0.6) * 0.4),
                    0.0,
                );
                m.stand(
                    fl2,
                    v3(x + bay * q, 0.0, f64::from(k) * (half + 1.0) * 0.4),
                    0.0,
                );
            }
        }
    }
    m
}

/// Rose for the middle of a coffer, on Z = 0.
fn rosette(m: &mut BuildingModel, r: f64) -> u32 {
    let mk = |leaf: usize| {
        let mut g =
            crate::classical_column::ball(DVec3::ZERO, v3(r * 0.24, r * 0.24, r * 0.40), leaf + 1);
        for (n, at, size, z) in [(6, 0.36, 0.26, 0.24), (8, 0.68, 0.32, 0.10)] {
            for i in 0..n {
                let a = 2.0 * PI * (f64::from(i) + 0.5 * f64::from(n % 4)) / f64::from(n);
                let l = crate::classical_column::ball(
                    DVec3::ZERO,
                    v3(r * size, r * size * 0.72, r * 0.10),
                    leaf,
                );
                crate::building_trim::join(
                    &mut g,
                    &moved(
                        l,
                        bevy_math::DMat3::from_rotation_z(a),
                        v3(a.cos() * r * at, a.sin() * r * at, r * z),
                    ),
                );
            }
        }
        g
    };
    m.shape_lods(
        crate::classical_column::lods(mk(7), mk(4), mk(2), [50.0, 12.0]),
        STAFF,
    )
}

/// One face of the arch, looking along +Z, wall in the plane `z`.
fn arch_face(m: &mut BuildingModel, s: &PeristyleSpec, z: f64, e: &Entab) {
    let (r, hw) = (s.opening * 0.5, s.arch_width * 0.5);
    let d = s.diameter;
    let (y1, y2) = (s.arch_pedestal, s.arch_pedestal + s.arch_column);
    let spring = s.springing();
    let pw = 1.5 * d;
    // pair of columns: axes measured from the middle
    let out = hw - pw * 0.52;
    let inn = r + (out - r) * 0.315;
    let fwd = 0.88 * d;
    let ring = 0.17 * r;
    m.bears = true;
    // wall: base course, then sheets round the arch; niches between the columns stay plain fields
    for side in [-1.0, 1.0] {
        let x = [side * r, side * hw];
        let x = [x[0].min(x[1]), x[0].max(x[1])];
        sheets(m, x, [0.0, spring], z, 0.5, &[], v2(2.6, 1.55), 0.003);
        sheets(
            m,
            [
                if side > 0.0 { r + ring } else { -hw },
                if side > 0.0 { hw } else { -r - ring },
            ],
            [spring, y2],
            z,
            0.5,
            &[],
            v2(2.6, 1.55),
            0.003,
        );
    }
    arch_wall(
        m,
        [-r - ring, r + ring],
        [spring, y2],
        z,
        0.5,
        0.0,
        spring,
        r,
        ring,
        23,
    );
    // foot and cap mouldings of the pedestal zone
    let foot = [
        v2(0.16, 0.0),
        v2(0.16, 0.45),
        v2(0.10, 0.52),
        v2(0.02, 0.74),
        v2(0.0, 0.76),
    ];
    let cap = [
        v2(0.0, 0.0),
        v2(0.02, 0.02),
        v2(0.10, 0.16),
        v2(0.20, 0.20),
        v2(0.20, 0.36),
        v2(0.17, 0.42),
    ];
    let ph = fwd + pw * 0.55;
    for side in [-1.0f64, 1.0] {
        let (a, b) = (side * (inn - pw * 0.56), side * (out + pw * 0.56));
        let (a, b) = (a.min(b), a.max(b).min(hw + pw * 0.04));
        // the block under both columns
        shell_box(m, v3(a, 0.0, z), v3(b, y1, z + ph), 0.12, STAFF);
        let ring_of = |y: f64| vec![v3(a, y, z), v3(a, y, z + ph), v3(b, y, z + ph), v3(b, y, z)];
        m.bears = false;
        rail(m, &ring_of(0.0), false, &solid(&foot, 0.02), 3.0);
        rail(m, &ring_of(y1 - 0.42), false, &solid(&cap, 0.02), 3.0);
        let mid = (a + b) * 0.5;
        let q = m.shape(field((b - a) * 0.42, y1 * 0.52, 0.12), STAFF);
        m.stand(q, v3(mid, y1 * 0.52, z + ph), 0.0);
        let q = m.shape(field((b - a) * 0.17, y1 * 0.52, 0.10), STAFF);
        for e in [-1.0, 1.0] {
            m.stand(q, v3(mid + e * (b - a) * 0.365, y1 * 0.52, z + ph), 0.0);
        }
        m.tint = tone::CARVED;
        let c = cartouche(m, (b - a) * 0.20, y1 * 0.34);
        m.stand(c, v3(mid, y1 * 0.52, z + ph - 0.01), 0.0);
        // garland between the capitals, shield and tablet on the wall
        let w = out - inn;
        let g = garland(m, w * 0.52, d * 0.55);
        m.stand(g, v3(side * (inn + out) * 0.5, y2 - d * 0.35, z), 0.0);
        let c = cartouche(m, w * 0.24, w * 0.34);
        m.stand(
            c,
            v3(side * (inn + out) * 0.5, spring + (y2 - spring) * 0.62, z),
            0.0,
        );
        m.tint = tone::WALL;
        let q = m.shape(field(w * 0.52, (y2 - spring) * 0.74, 0.14), STAFF);
        m.stand(
            q,
            v3(side * (inn + out) * 0.5, spring + (y2 - spring) * 0.42, z),
            0.0,
        );
        // impost band between arch and side
        for (p, q) in [(r, inn - d * 0.6), (inn + d * 0.6, out - d * 0.6)] {
            let (p, q) = if side > 0.0 { (p, q) } else { (-q, -p) };
            rail(
                m,
                &[v3(p, spring - 0.62, z), v3(q, spring - 0.62, z)],
                false,
                &solid(&IMPOST, 0.03),
                4.0,
            );
        }
        m.bears = true;
    }
    // columns, and half shafts' shadows behind them as flat pilasters
    let col = staff_column(
        m,
        &Shaft {
            order: Order::Corinthian,
            d,
            height: s.arch_column,
            filled: 0.31,
            flutes: 24,
        },
    );
    let pil = staff_pilaster(
        m,
        Order::Corinthian,
        d * 0.86,
        0.12 * d,
        s.arch_column,
        0,
        0.0,
    );
    for x in [-out, -inn, inn, out] {
        set_column(m, &col, v3(x, y1, z + fwd), 0.0);
        crate::classical_column::stand_column(m, &pil, v3(x, y1, z), 0.0, DVec3::ONE);
    }
    // entablature, broken forward over each pair
    let nk = d * 5.0 / 12.0;
    let f0 = z + 0.12 * d;
    let f1 = z + fwd + nk;
    let (a, b) = (inn - nk, out + nk);
    let ends = e.back;
    let pts = [
        v3(-b, y2, f0 - 0.9),
        v3(-b, y2, f1),
        v3(-a, y2, f1),
        v3(-a, y2, f0),
        v3(a, y2, f0),
        v3(a, y2, f1),
        v3(b, y2, f1),
        v3(b, y2, f0 - 0.9),
    ];
    entab(
        m,
        &pts,
        false,
        &Entab {
            back: ends.min(0.9),
            ..*e
        },
    );
    // fill over the columns behind the thin castings
    for side in [-1.0f64, 1.0] {
        let (p, q) = (
            (side * a).min(side * b) + 0.5,
            (side * a).max(side * b) - 0.5,
        );
        tiles(
            m,
            v3(p, y2, z - 0.4),
            v3(q, y2 + 0.10, f1 - 0.5),
            v3(2.6, 1.0, 2.6),
            STAFF,
        );
        tiles(
            m,
            v3(p, y2 + e.height() - 0.08, z - 0.4),
            v3(q, y2 + e.height(), f1 - 0.5),
            v3(2.6, 1.0, 2.6),
            Stuff::Lead,
        );
    }
    // names of the explorers, read off the photograph
    m.bears = false;
    let lh = e.frieze * 0.62;
    let yl = y2 + e.architrave + e.frieze * 0.19;
    let put = |m: &mut BuildingModel, t: &str, x: f64, z: f64| {
        m.once(shifted(letters(t, lh, 0.045), v3(x, yl, z)), STAFF);
    };
    put(m, "CHAMPLAIN", -(a + b) * 0.5, f1);
    put(m, "DE SOTO", (a + b) * 0.5, f1);
    put(m, "LA SALLE", -a * 0.66, f0);
    put(m, "PONCE DE LEON", 0.0, f0);
    put(m, "CORTEZ", a * 0.66, f0);
    m.tint = tone::CARVED;
    let w = wreath(m, e.frieze * 0.42);
    for x in [-out, -inn, inn, out] {
        m.stand(w, v3(x, yl + lh * 0.5, f1), 0.0);
    }
    // keystone: a scrolled bracket up to the architrave
    let kh = y2 - spring - r + 0.12;
    let mut k = crate::building_trim::scroll_bracket(r * 0.13, kh, ring * 0.55);
    k = shifted(k, v3(0.0, spring + r - 0.10, z + 0.06));
    m.once(k, STAFF);
    m.tint = tone::WALL;
    attic(m, s, z, y2 + e.height(), [inn, out], fwd);
}

const IMPOST: [DVec2; 9] = [
    DVec2::new(0.0, 0.0),
    DVec2::new(0.05, 0.02),
    DVec2::new(0.05, 0.20),
    DVec2::new(0.09, 0.22),
    DVec2::new(0.10, 0.36),
    DVec2::new(0.24, 0.44),
    DVec2::new(0.25, 0.58),
    DVec2::new(0.29, 0.60),
    DVec2::new(0.29, 0.62),
];

fn attic(m: &mut BuildingModel, s: &PeristyleSpec, z: f64, y0: f64, col: [f64; 2], fwd: f64) {
    let top = s.attic_top;
    let hw = s.arch_width * 0.5 - 0.02 * s.arch_width;
    let h = top - y0;
    let zf = z + 0.10;
    m.bears = true;
    sheets(
        m,
        [-hw, hw],
        [y0, top - h * 0.10],
        zf,
        0.5,
        &[],
        v2(2.6, 1.45),
        0.003,
    );
    m.bears = false;
    let base = [
        v2(0.22, 0.0),
        v2(0.22, h * 0.09),
        v2(0.10, h * 0.13),
        v2(0.0, h * 0.15),
    ];
    rail(
        m,
        &[v3(-hw, y0, zf), v3(hw, y0, zf)],
        false,
        &solid(&base, 0.02),
        3.2,
    );
    // tablet with the lines Lowell wrote, as they stood there
    let w = col[0] * 2.0 - s.diameter * 1.6;
    let ph = h * 0.62;
    let ym = y0 + h * 0.50;
    let f = m.shape(field(w, ph, 0.22), STAFF);
    m.stand(f, v3(0.0, ym, zf), 0.0);
    for (i, l) in [
        "TO THE PIONEERS OF CIVIL AND RELIGIOUS LIBERTY",
        "BUT BOLDER THEY WHO FIRST OFF CAST",
        "THEIR MOORINGS FROM THE HABITABLE PAST",
        "AND VENTURED CHARTLESS ON THE SEA",
        "OF STORM ENGENDERING LIBERTY",
    ]
    .iter()
    .enumerate()
    {
        let lh = ph * 0.115;
        m.once(
            shifted(
                letters_in(l, lh, 0.035, w * 0.88),
                v3(0.0, ym + ph * 0.32 - ph * 0.165 * i as f64 - lh * 0.5, zf),
            ),
            STAFF,
        );
    }
    // pilaster strips with a pedestal for a figure in front of each
    let pw = 1.25 * s.diameter;
    let strip = m.shape(
        soft_box(
            v3(-pw * 0.5, 0.0, -0.05),
            v3(pw * 0.5, h * 0.90, 0.16),
            0.006,
        ),
        STAFF,
    );
    let ped = m.shape(pedestal(pw, h * 0.24, fwd + pw * 0.30), STAFF);
    let side = m.shape(field((col[1] - col[0]) - pw * 1.35, ph, 0.14), STAFF);
    for e in [-1.0, 1.0] {
        for c in col {
            m.stand(strip, v3(e * c, y0, zf), 0.0);
            m.stand(ped, v3(e * c, y0, zf + (fwd + pw * 0.30) * 0.5), 0.0);
        }
        m.stand(side, v3(e * (col[0] + col[1]) * 0.5, ym, zf), 0.0);
    }
}

impl PeristyleSpec {
    /// Height at which the arch springs: the crown stays an eighth of the opening below the
    /// entablature.
    pub fn springing(&self) -> f64 {
        self.arch_pedestal + self.arch_column - self.opening * (0.5 + 0.17)
    }
    /// Half the depth of the arch between its walls.
    pub(crate) fn arch_half(&self) -> f64 {
        self.width * 0.5 + 0.12 * self.diameter
    }
}

/// The Columbian Arch about the origin, both faces, vault and stepped base.
fn columbian_arch(s: &PeristyleSpec) -> BuildingModel {
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let eh = (s.height - s.beam()) * 1.05;
    let e = Entab {
        brackets: eh * 0.22,
        ..Entab::corinthian(eh, s.diameter)
    };
    let z = s.arch_half();
    let mut face = BuildingModel {
        bears: true,
        ..Default::default()
    };
    arch_face(&mut face, s, z, &e);
    repeat(&mut m, &face, &[(DVec3::ZERO, 0.0), (DVec3::ZERO, PI)]);
    let (r, hw) = (s.opening * 0.5, s.arch_width * 0.5);
    let (spring, y2) = (s.springing(), s.arch_pedestal + s.arch_column);
    // sides of the opening and ends towards the colonnades
    let mut jamb = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let dw = r * 0.18;
    let dh = spring * 0.62;
    let door = [-dw, dw, 0.0, dh];
    sheets(
        &mut jamb,
        [-z + 0.5, z - 0.5],
        [0.0, spring],
        0.0,
        0.5,
        &[door],
        v2(2.4, 1.55),
        0.003,
    );
    jamb.bears = false;
    rail(
        &mut jamb,
        &[v3(-z, 0.0, 0.0), v3(z, 0.0, 0.0)],
        false,
        &solid(
            &[v2(0.14, 0.0), v2(0.14, 0.5), v2(0.08, 0.58), v2(0.0, 0.72)],
            0.02,
        ),
        3.0,
    );
    rail(
        &mut jamb,
        &[v3(-z, spring - 0.62, 0.0), v3(z, spring - 0.62, 0.0)],
        false,
        &solid(&IMPOST, 0.03),
        3.0,
    );
    arch_wall(
        &mut jamb,
        [-dw - 0.02, dw + 0.02],
        [dh - dw - 0.02, dh + 0.42],
        0.10,
        0.45,
        0.0,
        dh - dw - 0.02,
        dw,
        0.0,
        9,
    );
    let sr = jamb.shape(surround(2.0 * dw, dh, 0.34), STAFF);
    jamb.stand(sr, v3(0.0, 0.0, 0.10), 0.0);
    tiles(
        &mut jamb,
        v3(-dw, 0.0, -0.38),
        v3(dw, dh, -0.30),
        v3(1.4, 2.4, 1.0),
        Stuff::PaintedWood,
    );
    let hd = jamb.shape(hood(dw + 0.5, Hood::Flat), STAFF);
    jamb.stand(hd, v3(0.0, dh + 0.30, 0.10), 0.0);
    jamb.tint = tone::CARVED;
    let c = cartouche(&mut jamb, r * 0.20, r * 0.34);
    for e in [-1.0, 1.0] {
        jamb.stand(c, v3(e * z * 0.55, spring * 0.60, 0.0), 0.0);
    }
    repeat(
        &mut m,
        &jamb,
        &[(v3(-r, 0.0, 0.0), FRAC_PI_2), (v3(r, 0.0, 0.0), -FRAC_PI_2)],
    );
    let mut end = BuildingModel {
        bears: true,
        ..Default::default()
    };
    sheets(
        &mut end,
        [-z + 0.5, z - 0.5],
        [0.0, y2],
        0.0,
        0.5,
        &[],
        v2(2.6, 1.55),
        0.003,
    );
    let p = staff_pilaster(
        &mut end,
        Order::Corinthian,
        s.diameter * 0.9,
        0.35 * s.diameter,
        s.column,
        7,
        0.31,
    );
    let axis = s.width * 0.5 - s.neck();
    for k in [axis, axis / 3.0, -axis / 3.0, -axis] {
        crate::classical_column::stand_column(&mut end, &p, v3(k, s.plinth, 0.0), 0.0, DVec3::ONE);
        end.block(
            v3(k - 0.7 * s.diameter, 0.0, -0.02),
            v3(k + 0.7 * s.diameter, s.plinth, 0.52 * s.diameter),
            0.01,
            STAFF,
        );
    }
    // attic side with a sunk field, over the roofs of the colonnades
    let y3 = y2 + e.height();
    sheets(
        &mut end,
        [-z, z],
        [y2, s.attic_top - (s.attic_top - y3) * 0.10],
        0.0,
        0.5,
        &[],
        v2(2.6, 1.45),
        0.003,
    );
    end.bears = false;
    let f = end.shape(field(z * 1.05, (s.attic_top - y3) * 0.55, 0.2), STAFF);
    end.stand(f, v3(0.0, y3 + (s.attic_top - y3) * 0.5, 0.0), 0.0);
    repeat(
        &mut m,
        &end,
        &[
            (v3(hw - 0.02 * s.arch_width, 0.0, 0.0), FRAC_PI_2),
            (v3(-hw + 0.02 * s.arch_width, 0.0, 0.0), -FRAC_PI_2),
        ],
    );
    // coffered vault
    m.tint = tone::INNER;
    let at = |u: f64, v: f64, d: f64| {
        let a = PI * (1.0 - u);
        v3(
            (r + d) * a.cos(),
            spring + (r + d) * a.sin(),
            -z + 0.3 + (2.0 * z - 0.6) * v,
        )
    };
    let panel = PI * r / 11.0;
    let n = ((2.0 * z) / (panel * 0.72)).round().max(3.0) as u32;
    vault_web(
        &mut m,
        &at,
        [11, n],
        0.35,
        Some(Coffer {
            steps: 2,
            rib: 0.13,
            deep: 0.24,
            lean: 0.0,
        }),
        3,
        false,
        STAFF,
    );
    m.tint = tone::WALL;
    // cornice of the attic all round, then the steps of the base for the quadriga
    let h = s.attic_top - y3;
    let (ch, x, zz) = (h * 0.16, hw - 0.02 * s.arch_width, z + 0.10);
    let ring = |x: f64, z: f64, y: f64| [v3(-x, y, z), v3(x, y, z), v3(x, y, -z), v3(-x, y, -z)];
    m.bears = false;
    let c = Entab {
        architrave: ch * 0.12,
        frieze: ch * 0.16,
        cornice: ch * 0.72,
        projection: ch * 0.95,
        d: 0.6,
        back: 0.5,
        dentils: true,
        brackets: 0.0,
        crown: Crown::Plain,
        cast: 2.6,
    };
    entab(
        &mut m,
        &ring(x + 0.05, zz + 0.05, s.attic_top - ch),
        true,
        &c,
    );
    m.bears = true;
    tiles(
        &mut m,
        v3(-x - 0.1, s.attic_top - 0.09, -zz - 0.1),
        v3(x + 0.1, s.attic_top + 0.004, zz + 0.1),
        v3(2.4, 1.0, 2.4),
        Stuff::Lead,
    );
    let up = s.steps_top - s.attic_top;
    let (wx, wz) = (s.arch_width * 0.30, z * 0.70);
    let mut y = s.attic_top;
    for (i, (share, grow)) in [
        (0.10, 1.22),
        (0.08, 1.14),
        (0.10, 1.07),
        (0.34, 1.0),
        (0.06, 1.03),
        (0.08, 0.95),
        (0.08, 0.88),
        (0.08, 0.81),
        (0.08, 0.74),
    ]
    .into_iter()
    .enumerate()
    {
        let (h, a, b) = (up * share, wx * grow, wz * grow);
        shell_box(&mut m, v3(-a, y, -b), v3(a, y + h, b), 0.12, STAFF);
        if i == 3 {
            for (yaw, zf) in [(0.0, b), (PI, b)] {
                let t = letters_in(
                    "YE SHALL KNOW THE TRUTH AND THE TRUTH SHALL MAKE YOU FREE",
                    h * 0.42,
                    0.05,
                    a * 1.86,
                );
                let g = m.shape(t, STAFF);
                let o = v3(f64::sin(yaw), 0.0, f64::cos(yaw));
                m.stand(g, o * zf + DVec3::Y * (y + h * 0.38), yaw);
            }
        }
        y += h;
    }
    // foundations down to the bed of the channel
    for e in [-1.0, 1.0] {
        let (a, b) = ((e * r).min(e * (hw + 0.4)), (e * r).max(e * (hw + 0.4)));
        m.tint = tone::QUAY;
        tiles(
            &mut m,
            v3(a, -s.water - 1.5, -z - 4.2),
            v3(b, 0.0, z + 4.2),
            v3(3.3, 1.8, 3.4),
            STAFF,
        );
        m.tint = tone::WALL;
    }
    hang_staff(&mut m);
    let fwd = 0.88 * s.diameter;
    let out = hw - 1.5 * s.diameter * 0.52;
    arch_frame(&mut m, s, fwd, [r + (out - r) * 0.315, out], y3);
    m
}

/// A window of the corner buildings: frame, glass, moulded surround, sill and head on the plane
/// Z = `z`, standing on `y` with the middle at `x`.
fn window(m: &mut BuildingModel, x: f64, y: f64, z: f64, w: f64, h: f64, arched: bool, top: Hood) {
    let bears = m.bears;
    m.bears = false;
    sash(
        m,
        v3(x, y, z - 0.28),
        w,
        h,
        [2, if h > 3.0 { 4 } else { 2 }],
        0.07,
        arched,
    );
    if arched {
        arch_wall(
            m,
            [x - w * 0.5 - 0.001, x + w * 0.5 + 0.001],
            [y + h - w * 0.5, y + h + 0.001],
            z - 0.002,
            0.28,
            x,
            y + h - w * 0.5,
            w * 0.5,
            0.0,
            9,
        );
    }
    let t = (w * 0.16).clamp(0.16, 0.34);
    m.once(shifted(surround(w, h, t), v3(x, y, z)), STAFF);
    m.once(
        shifted(
            window_sill(w + 2.0 * t + 0.2, 0.2, 0.18, 0.25),
            v3(x, y - 0.2, z),
        ),
        STAFF,
    );
    if top != Hood::None {
        m.once(
            shifted(hood(w * 0.5 + t + 0.15, top), v3(x, y + h + t - 0.02, z)),
            STAFF,
        );
    }
    m.bears = bears;
}

/// Music Hall or Casino: a block `hall[0]` long (X) and `hall[1]` deep (Z) about the origin. The
/// end at -X fronts the court with a loggia of four columns; the side at +Z has giant pilasters.
/// `joined` leaves the wall bare where the colonnade meets it, given as a stretch of X.
fn corner_hall(s: &PeristyleSpec) -> BuildingModel {
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let (hx, hz) = (s.hall[0] * 0.5, s.hall[1] * 0.5);
    let e = Entab {
        back: 0.6,
        ..s.order()
    };
    let (y0, top) = (s.beam(), s.height);
    let k = s.height / (60.0 * FT);
    let d = s.diameter;
    // heights of the two storeys of windows, ESTIMATED from the photograph of the Casino
    let (w1, w2) = (
        [6.0 * FT * k, 13.0 * FT * k],
        [27.0 * FT * k, 13.5 * FT * k],
    );
    let w3 = [44.8 * FT * k, 2.6 * FT * k];
    let belt = 21.5 * FT * k;

    // ---- the front, local +Z ----
    let front = |m: &mut BuildingModel| {
        let z = hx;
        let free = 22.0 * FT * (s.hall[1] / (145.0 * FT));
        let lo = free * 1.5 + d * 0.72;
        for e in [-1.0f64, 1.0] {
            let (a, b) = ((e * lo).min(e * hz), (e * lo).max(e * hz));
            let c = (a + b) * 0.5;
            let w = 5.0 * FT * k;
            let holes = [
                [c - w * 0.5, c + w * 0.5, w1[0], w1[0] + w1[1]],
                [c - w * 0.5, c + w * 0.5, w2[0], w2[0] + w2[1]],
                [c - w * 0.6, c + w * 0.6, w3[0], w3[0] + w3[1]],
            ];
            sheets(m, [a, b], [0.0, y0], z, 0.5, &holes, v2(1.9, 0.78), 0.012);
            window(m, c, w1[0], z, w, w1[1], true, Hood::None);
            window(m, c, w2[0], z, w, w2[1], true, Hood::Triangular);
            window(m, c, w3[0], z, w * 1.2, w3[1], false, Hood::None);
            belt_course(m, [a, b], belt, z);
            foot_course(m, [a, b], z);
        }
        // loggia: four columns, wall set back with three bays of doors and windows
        let deep = 4.2 * k;
        let col = staff_column(
            m,
            &Shaft {
                order: Order::Corinthian,
                d,
                height: s.column,
                filled: 0.31,
                flutes: 24,
            },
        );
        for i in 0..4 {
            let x = free * (f64::from(i) - 1.5);
            let at = v3(x, 0.0, z - s.neck());
            m.block(
                at + v3(-0.73 * d, 0.0, -0.73 * d),
                at + v3(0.73 * d, s.plinth, 0.73 * d),
                0.012,
                STAFF,
            );
            set_column(m, &col, at + DVec3::Y * s.plinth, 0.0);
        }
        let zb = z - deep;
        let w = 9.0 * FT * k;
        let mut holes = Vec::new();
        for i in 0..3 {
            let x = free * (f64::from(i) - 1.0);
            holes.extend([
                [x - w * 0.5, x + w * 0.5, 0.0, 17.0 * FT * k],
                [x - w * 0.42, x + w * 0.42, w2[0], w2[0] + w2[1]],
                [x - w * 0.42, x + w * 0.42, w3[0] - 0.6, w3[0] + w3[1]],
            ]);
        }
        sheets(
            m,
            [-lo, lo],
            [0.0, y0],
            zb,
            0.4,
            &holes,
            v2(2.2, 1.1),
            0.004,
        );
        for i in 0..3 {
            let x = free * (f64::from(i) - 1.0);
            window(m, x, w2[0], zb, w * 0.84, w2[1], false, Hood::Flat);
            window(
                m,
                x,
                w3[0] - 0.6,
                zb,
                w * 0.84,
                w3[1] + 0.6,
                false,
                Hood::None,
            );
            m.once(
                shifted(surround(w, 17.0 * FT * k, 0.3), v3(x, 0.0, zb)),
                STAFF,
            );
            sash(
                m,
                v3(x, 0.0, zb - 0.25),
                w,
                17.0 * FT * k,
                [4, 6],
                0.08,
                false,
            );
            // gallery rail between the columns
            let run = Run::new(
                vec![
                    v3(x - free * 0.5 + d * 0.6, belt + 0.45, z - s.neck()),
                    v3(x + free * 0.5 - d * 0.6, belt + 0.45, z - s.neck()),
                ],
                false,
            );
            balustrade(
                m,
                &run,
                &[0.25, run.length() - 0.25],
                &BalustradeSpec {
                    post: 0.5,
                    ..BalustradeSpec::new(1.15 * k, STAFF)
                },
            );
        }
        shell_box(
            m,
            v3(-lo, belt, zb),
            v3(lo, belt + 0.45, z - s.neck() + 0.35),
            0.12,
            STAFF,
        );
        tiles(
            m,
            v3(-lo, belt, zb + 0.12),
            v3(lo, belt + 0.06, z - s.neck() + 0.23),
            v3(2.6, 1.0, 2.6),
            STAFF,
        );
        for e in [-1.0, 1.0] {
            // cheeks of the loggia
            tiles(
                m,
                v3((e * lo).min(e * (lo + 0.3)), 0.0, zb - 0.4),
                v3((e * lo).max(e * (lo + 0.3)), y0, z - 0.5),
                v3(1.0, 1.6, 2.4),
                STAFF,
            );
        }
        m.tint = tone::INNER;
        tiles(
            m,
            v3(-lo, y0 + e.architrave * 0.6, zb - 0.4),
            v3(lo, y0 + e.architrave * 0.6 + 0.10, z - 0.3),
            v3(2.6, 1.0, 2.6),
            STAFF,
        );
        m.tint = tone::WALL;
    };
    // ---- a long side, local +Z, X from the court end to the lake end ----
    let side = |m: &mut BuildingModel| {
        let q = s.hall[0] / (246.0 * FT);
        let (c0, c1) = (50.0 * FT * q, 82.0 * FT * q);
        let (x0, z) = (-hx, hz);
        let bay = 12.0 * FT * q;
        let w = 5.0 * FT * k;
        let mut holes = Vec::new();
        let xc = x0 + c0 * 0.5;
        let xe = hx - c0 * 0.5;
        let xs: Vec<f64> = (0..3)
            .map(|i| x0 + c0 + (c1 - c0) * (f64::from(i) + 0.5) / 3.0)
            .collect();
        for x in [xc, xe] {
            holes.extend([
                [x - w * 0.5, x + w * 0.5, w1[0], w1[0] + w1[1]],
                [x - w * 0.5, x + w * 0.5, w2[0], w2[0] + w2[1]],
                [x - w * 0.6, x + w * 0.6, w3[0], w3[0] + w3[1]],
            ]);
        }
        for (i, x) in xs.iter().enumerate() {
            let w = if i == 1 { w * 1.35 } else { w * 0.62 };
            holes.extend([
                [x - w * 0.5, x + w * 0.5, 0.3, 15.5 * FT * k],
                [x - w * 0.5, x + w * 0.5, w2[0], w2[0] + w2[1]],
                [x - w * 0.5, x + w * 0.5, w3[0], w3[0] + w3[1]],
            ]);
        }
        let n = ((hx - c0 - x0 - c1) / bay).round().max(1.0);
        let step = (hx - c0 - x0 - c1) / n;
        for i in 0..n as usize {
            let x = x0 + c1 + step * (i as f64 + 0.5);
            let w = step * 0.44;
            holes.extend([
                [x - w * 0.5, x + w * 0.5, 0.3, 17.0 * FT * k],
                [x - w * 0.5, x + w * 0.5, w2[0], w2[0] + w2[1] * 0.8],
                [x - w * 0.5, x + w * 0.5, w3[0] - 0.9, w3[0] + w3[1] * 0.6],
            ]);
        }
        sheets(
            m,
            [x0, x0 + c0],
            [0.0, y0],
            z,
            0.5,
            &holes[..3],
            v2(1.9, 0.78),
            0.012,
        );
        sheets(
            m,
            [hx - c0, hx],
            [0.0, y0],
            z,
            0.5,
            &holes[3..6],
            v2(1.9, 0.78),
            0.012,
        );
        sheets(
            m,
            [x0 + c0, hx - c0],
            [0.0, y0],
            z,
            0.5,
            &holes[6..],
            v2(2.2, 1.1),
            0.004,
        );
        for x in [xc, xe] {
            window(m, x, w1[0], z, w, w1[1], true, Hood::None);
            window(m, x, w2[0], z, w, w2[1], true, Hood::Triangular);
            window(m, x, w3[0], z, w * 1.2, w3[1], false, Hood::None);
        }
        for (i, h) in holes[6..].iter().enumerate() {
            let hood = if i < 9 && i % 3 == 1 {
                if i == 4 {
                    Hood::Segmental
                } else {
                    Hood::Triangular
                }
            } else {
                Hood::None
            };
            window(
                m,
                (h[0] + h[1]) * 0.5,
                h[2],
                z,
                h[1] - h[0],
                h[3] - h[2],
                false,
                hood,
            );
        }
        let pil = staff_pilaster(m, Order::Corinthian, d * 0.86, 0.30 * d, s.column, 7, 0.31);
        for i in 0..=n as usize {
            let x = x0 + c1 + step * i as f64;
            crate::classical_column::stand_column(m, &pil, v3(x, s.plinth, z), 0.0, DVec3::ONE);
            m.block(
                v3(x - 0.66 * d, 0.0, z - 0.02),
                v3(x + 0.66 * d, s.plinth, z + 0.45 * d),
                0.012,
                STAFF,
            );
        }
        for r in [[x0, x0 + c0], [hx - c0, hx]] {
            belt_course(m, r, belt, z);
            foot_course(m, r, z);
        }
    };
    let mut f = BuildingModel {
        bears: true,
        ..Default::default()
    };
    front(&mut f);
    repeat(
        &mut m,
        &f,
        &[(DVec3::ZERO, -FRAC_PI_2), (DVec3::ZERO, FRAC_PI_2)],
    );
    let mut f = BuildingModel {
        bears: true,
        ..Default::default()
    };
    side(&mut f);
    repeat(&mut m, &f, &[(DVec3::ZERO, 0.0), (DVec3::ZERO, PI)]);
    // entablature and balustrade round the whole block
    let ring = |g: f64, y: f64| {
        [
            v3(-hx - g, y, hz + g),
            v3(hx + g, y, hz + g),
            v3(hx + g, y, -hz - g),
            v3(-hx - g, y, -hz - g),
        ]
    };
    entab(&mut m, &ring(0.03, y0), true, &e);
    m.bears = true;
    let r = Run::new(ring(-0.15, top).to_vec(), true);
    let mut posts = Vec::new();
    for st in r.stretches() {
        let l = st.to - st.from;
        let n = (l / (16.0 * FT * k)).round().max(2.0);
        posts.extend((0..n as usize).map(|i| st.from + 0.62 + (l - 1.24) * i as f64 / (n - 0.0)));
        posts.push(st.to - 0.62);
    }
    roof_rail(&mut m, &ring(-0.15, top), true, &posts, s.parapet, d * 0.80);
    // pairs of tall finials at the corners of the pavilions
    let fh = 14.0 * FT * k;
    let p: Vec<DVec2> = [
        (0.62, 0.0),
        (0.62, 0.05),
        (0.46, 0.08),
        (0.46, 0.12),
        (0.40, 0.14),
        (0.30, 0.84),
        (0.40, 0.86),
        (0.40, 0.88),
        (0.16, 0.90),
        (0.16, 0.92),
        (0.26, 0.955),
        (0.0, 1.0),
    ]
    .iter()
    .map(|&(x, y)| v2(x * 0.95 * k, y * fh))
    .collect();
    let fin = m.shape(turned(&p, 4), STAFF);
    m.bears = false;
    for sx in [-1.0, 1.0] {
        for sz in [-1.0, 1.0] {
            for (dx, dz) in [
                (0.62, 0.0),
                (50.0 * FT * s.hall[0] / (246.0 * FT), 0.0),
                (0.0, 38.0 * FT * s.hall[1] / (145.0 * FT)),
            ] {
                m.stand(
                    fin,
                    v3(
                        sx * (hx - 0.15 - dx.max(0.12)),
                        top + s.parapet - 0.02,
                        sz * (hz - 0.15 - dz.max(0.10)),
                    ),
                    PI * 0.25,
                );
            }
        }
    }
    m.bears = true;
    // hipped roof of the hall behind the balustrade
    let (rx, rz) = (hx * 0.66, hz * 0.58);
    let (ra, rb) = (top - 0.03, top + 11.0 * FT * k);
    let lead = |m: &mut BuildingModel, x: [f64; 2], z: [f64; 2]| {
        tiles(
            m,
            v3(x[0], ra - 0.08, z[0]),
            v3(x[1], ra, z[1]),
            v3(2.6, 1.0, 2.6),
            Stuff::Lead,
        )
    };
    for e in [-1.0f64, 1.0] {
        let z = [e * (rz - 0.1), e * (hz - 0.4)];
        lead(
            &mut m,
            [-hx + 0.4, hx - 0.4],
            [z[0].min(z[1]), z[0].max(z[1])],
        );
        let x = [e * (rx - 0.1), e * (hx - 0.4)];
        lead(
            &mut m,
            [x[0].min(x[1]), x[0].max(x[1])],
            [-rz + 0.1, rz - 0.1],
        );
    }
    // upper walls of the high room with a row of windows
    for (turn, len, out) in [(0.0, rx, rz), (FRAC_PI_2, rz, rx)] {
        let mut w = BuildingModel {
            bears: false,
            ..Default::default()
        };
        let n = (2.0 * len / 3.0).floor().max(1.0);
        let holes: Vec<[f64; 4]> = (0..n as usize)
            .map(|i| {
                let x = -len + 2.0 * len * (i as f64 + 0.5) / n;
                [x - 1.0, x + 1.0, rb - 2.0 * k, rb - 0.7 * k]
            })
            .collect();
        sheets(
            &mut w,
            [-len, len],
            [ra, rb],
            out + 0.2,
            0.3,
            &holes,
            v2(2.4, 1.2),
            0.004,
        );
        for h in &holes {
            sash(
                &mut w,
                v3((h[0] + h[1]) * 0.5, h[2], out + 0.05),
                h[1] - h[0],
                h[3] - h[2],
                [3, 2],
                0.06,
                false,
            );
        }
        repeat(&mut m, &w, &[(DVec3::ZERO, turn), (DVec3::ZERO, turn + PI)]);
    }
    let free = 22.0 * FT * (s.hall[1] / (145.0 * FT));
    let h = Hall {
        half: v2(hx, hz),
        room: v2(rx, rz),
        head: rb,
        roof: ra - 0.08,
        floor: belt + 0.45,
        loggia: v2(free * 1.5 + d * 0.72, 4.2 * k),
        columns: (0..4).map(|i| free * (f64::from(i) - 1.5)).collect(),
        neck: s.neck(),
    };
    hall_skin(&mut m, &h);
    // floor of planed boards
    m.tint = crate::fair_frame::BOARDS;
    tiles(
        &mut m,
        v3(-hx - 0.5, -0.14, -hz - 0.5),
        v3(hx + 0.5, 0.0, hz + 0.5),
        v3(2.6, 1.0, 2.6),
        Stuff::Timber,
    );
    m.tint = tone::WALL;
    hang_staff(&mut m);
    hall_frame(&mut m, &h);
    m
}

fn belt_course(m: &mut BuildingModel, x: [f64; 2], y: f64, z: f64) {
    let bears = m.bears;
    m.bears = false;
    let p = [
        v2(0.0, 0.0),
        v2(0.05, 0.02),
        v2(0.05, 0.22),
        v2(0.10, 0.27),
        v2(0.19, 0.34),
        v2(0.19, 0.42),
        v2(0.15, 0.45),
    ];
    rail(
        m,
        &[v3(x[0], y, z), v3(x[1], y, z)],
        false,
        &solid(&p, 0.02),
        3.0,
    );
    m.bears = bears;
}
fn foot_course(m: &mut BuildingModel, x: [f64; 2], z: f64) {
    let bears = m.bears;
    m.bears = false;
    let p = [
        v2(0.20, 0.0),
        v2(0.20, 0.62),
        v2(0.13, 0.70),
        v2(0.03, 0.92),
        v2(0.0, 0.94),
    ];
    rail(
        m,
        &[v3(x[0], 0.0, z), v3(x[1], 0.0, z)],
        false,
        &solid(&p, 0.02),
        3.0,
    );
    m.bears = bears;
}

/// Builds the Peristyle: the arch about the origin, a colonnade on each side, the two halls.
pub fn peristyle(s: &PeristyleSpec) -> Result<BuildingModel, ClassicalError> {
    s.check()?;
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let hw = s.arch_width * 0.5;
    repeat(&mut m, &columbian_arch(s), &[(DVec3::ZERO, 0.0)]);
    let mut c = colonnade(s);
    hang_staff(&mut c);
    let both = [(v3(hw, 0.0, 0.0), 0.0), (v3(-hw, 0.0, 0.0), PI)];
    repeat(&mut m, &c, &both);
    repeat(&mut m, &walk_frame(s), &both);
    // the names on the friezes
    let e = s.order();
    let bay = s.walk / f64::from(s.bays);
    let y = s.beam() + e.architrave + e.frieze * 0.17;
    m.bears = false;
    for (k, names) in NAMES.iter().enumerate() {
        let (side, back) = (if k % 2 == 0 { -1.0 } else { 1.0 }, k >= 2);
        for (i, n) in names.iter().enumerate().take(s.bays as usize) {
            let t = letters_in(n, e.frieze * 0.66, 0.045, bay - 1.15 * e.frieze);
            let x = side * (hw + bay * (i as f64 + 0.5));
            let g = m.shape(t, STAFF);
            m.stand(
                g,
                v3(x, y, if back { -s.width * 0.5 } else { s.width * 0.5 }),
                if back { PI } else { 0.0 },
            );
        }
    }
    m.bears = true;
    if s.hall[0] > 0.0 {
        let h = corner_hall(s);
        // the map puts 178 of the 246 ft in front of the colonnade
        let z = s.width * 0.5 + (178.0 / 246.0 - 0.5) * s.hall[0];
        let x = s.half() + s.hall[1] * 0.5;
        // the court end of the hall looks along +Z here
        repeat(
            &mut m,
            &h,
            &[(v3(x, 0.0, z), -PI * 1.5), (v3(-x, 0.0, z), -PI * 1.5)],
        );
    }
    let (lo, hi) = m.bounds().unwrap_or_default();
    let belt = 21.5 / 60.0 * s.height;
    let marks = [0.0, belt, s.beam(), s.height, s.attic_top, s.steps_top];
    m.storeys = marks
        .windows(2)
        .map(|y| crate::building_model::Storey {
            outline: vec![
                v2(lo.x, lo.z),
                v2(hi.x, lo.z),
                v2(hi.x, hi.z),
                v2(lo.x, hi.z),
            ],
            holes: vec![],
            elevation: y[0],
            height: y[1] - y[0],
        })
        .collect();
    let at: Vec<usize> = m
        .boxes()
        .iter()
        .map(|b| {
            marks[..5]
                .iter()
                .rposition(|y| b.center.y >= *y)
                .unwrap_or(0)
        })
        .collect();
    for (p, k) in m.pieces.iter_mut().zip(at) {
        p.storey = k as u16;
    }
    seal(&mut m);
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn court_peristyle_has_its_published_measures() {
        let s = PeristyleSpec::default();
        let m = peristyle(&s).unwrap();
        println!(
            "{} pieces, {} shapes, {} triangles",
            m.pieces.len(),
            m.shapes.len(),
            m.triangles(0)
        );
        crate::demolish::demolishable(&m).unwrap();
        let near = |a: f64, b: f64| (a / b - 1.0).abs() < 0.02;
        // the frieze stands 60 ft apart, the cornice top at 60 ft, the walk is 234 ft long
        assert!(near((s.half() - s.arch_width * 0.5) / FT, 234.0));
        let caps = colonnade(&s);
        let (lo, hi) = caps.bounds().unwrap();
        assert!(near((hi.x - lo.x) / FT, 234.0), "{}", (hi.x - lo.x) / FT);
        assert!(
            near((hi.y - s.parapet) / FT, 60.0) || near(hi.y / FT, 60.0 + s.parapet / FT),
            "{}",
            hi.y / FT
        );
        // four rows of twelve on each side of the arch
        let col = caps
            .pieces
            .iter()
            .filter(|p| p.m[1][3] < 0.001 && caps.shapes[p.shape as usize].hi.y > 0.5)
            .count();
        assert_eq!(col, 48);
        let (lo, hi) = m.bounds().unwrap();
        assert!(near(hi.y / FT, 119.0), "{}", hi.y / FT);
        assert!(
            near((hi.x - lo.x) / FT, 571.0 - 2.0 + 290.0 + 8.0),
            "{}",
            (hi.x - lo.x) / FT
        );
        assert_no_loose_pieces("peristyle", &m, -0.35);
        assert_eq!(m, peristyle(&s).unwrap());
    }

    #[test]
    fn court_peristyle_changes_size() {
        let s = PeristyleSpec::default();
        for k in [0.6, 1.4] {
            let t = PeristyleSpec {
                walk: s.walk * k,
                width: s.width * k,
                height: s.height * k,
                diameter: s.diameter * k,
                column: s.column * k,
                plinth: s.plinth * k,
                parapet: s.parapet * k,
                arch_width: s.arch_width * k,
                opening: s.opening * k,
                arch_pedestal: s.arch_pedestal * k,
                arch_column: s.arch_column * k,
                attic_top: s.attic_top * k,
                steps_top: s.steps_top * k,
                water: s.water * k,
                hall: s.hall.map(|v| v * k),
                bays: s.bays,
            };
            let m = peristyle(&t).unwrap();
            let h = m.bounds().unwrap().1.y;
            assert!((h / t.steps_top - 1.0).abs() < 0.02);
        }
        assert!(
            peristyle(&PeristyleSpec {
                width: f64::NAN,
                ..s
            })
            .is_err()
        );
        assert!(peristyle(&PeristyleSpec { column: 1.0, ..s }).is_err());
    }
}
