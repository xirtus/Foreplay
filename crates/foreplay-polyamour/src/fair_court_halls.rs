// SPDX-License-Identifier: MPL-2.0
//! The two great halls that close the Court of Honor of 1893: Manufactures and Liberal Arts, and
//! Machinery Hall (`foreplay-polyamour::fair_court_halls`).
//!
//! Licensed under `MPL-2.0`.
//!
//! These are simpler than the other buildings of the court: true bays, heights and orders, with
//! less ornament.
//!
//! Manufactures (George B. Post). Published: 1,687 by 787 ft; a central hall of 1,280 by 380 ft
//! with a nave of 107 ft round it; great entrances 40 ft wide. ESTIMATES from W. H. Jackson's
//! "West View of Manufactures Building", scaled by the 40 ft arch (2.6 pixels to a foot), and
//! "Manufactures Building, from Casino", where the bays were counted: 11 on each side of the
//! middle; cornice of the arcade 52 ft; columns 65 ft on pedestals of 15 ft; attic at 115 ft; crown
//! of the great arches 77 ft, a little under the 80 ft that was printed; roof 212 ft.
//!
//! Machinery Hall (Peabody & Stearns). Published: 846 by 492 ft, corner pavilions 50 ft square with
//! domes, three arched roofs, towers of about 200 ft. ESTIMATES from Jackson's "East Facade of
//! Machinery Hall", scaled by the towers (4.4 pixels to a foot): six columns 16.5 ft apart, wall
//! 142 ft wide and 100 ft high, stages of the towers, arcade and loggia with bays of 13.7 ft. The
//! middle of the north front had a curved porch; no photograph of it was at hand, so it repeats
//! the east front here, as do the south and west. The domes of the corners are ESTIMATES as a
//! whole.
//!
//! Left out, as they were figures: Kemeys' and Potter's animals, the eagles on the attics of
//! Manufactures, the gable relief, the five statues and the Victories of Machinery Hall.
//!
//! Both stand about the origin, ground Y = 0. Manufactures turns its short south front to +Z,
//! Machinery Hall its long north front.

use crate::building_model::{BuildingModel, Stuff};
use crate::building_pieces::PieceMesh;
use crate::building_trim::{join, shifted, soft_box};
use crate::classical::*;
use crate::classical_column::stand_column;
use crate::classical_run::{BalustradeSpec, PedimentSpec, Run, balustrade, pediment};
use crate::fair_court_agriculture::drum;
use crate::fair_court_kit::*;
use crate::fair_frame::{Works, hang_staff};
use crate::fair_machinery_frame::machines;
use crate::fair_manufactures_frame::inside;
use crate::fair_pieces::seal;
use crate::roman_arch::{Coffer, outward, vault_web};
use bevy_math::{DVec2, DVec3};
use std::f64::consts::{FRAC_PI_2, PI};

/// Measures of Manufactures and Liberal Arts in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ManufacturesSpec {
    pub width: f64,
    pub depth: f64,
    /// Bays beside the middle of the short and of the long fronts.
    pub bays: [u32; 2],
    pub centre: f64,
    pub corner: f64,
    /// Cornice of the arcades.
    pub cornice: f64,
    /// Great arch: width and crown.
    pub arch: [f64; 2],
    pub attic: f64,
    pub roof: f64,
}

impl Default for ManufacturesSpec {
    fn default() -> Self {
        Self {
            width: 787.0 * FT,
            depth: 1687.0 * FT,
            bays: [11, 29],
            centre: 122.0 * FT,
            corner: 60.0 * FT,
            cornice: 52.0 * FT,
            arch: [40.0 * FT, 77.0 * FT],
            attic: 115.0 * FT,
            roof: 212.0 * FT,
        }
    }
}

impl ManufacturesSpec {
    pub fn check(&self) -> Result<(), ClassicalError> {
        check_size("the width", self.width, 80.0, 500.0)?;
        check_size("the depth", self.depth, self.width, 1000.0)?;
        check_count("bays", self.bays[0], 1, 30)?;
        check_count("bays", self.bays[1], 1, 80)?;
        check_size("the cornice", self.cornice, 6.0, 40.0)?;
        check_size("the arch", self.arch[0], 4.0, self.centre * 0.4)?;
        check_size(
            "the crown of the arch",
            self.arch[1],
            self.arch[0],
            self.attic * 0.75,
        )?;
        check_size(
            "the attic",
            self.attic,
            self.cornice * 1.8,
            self.cornice * 3.0,
        )?;
        check_size(
            "the corners",
            self.corner,
            self.cornice * 0.9,
            self.cornice * 2.0,
        )?;
        check_size("the roof", self.roof, self.attic * 1.2, self.attic * 4.0)?;
        for (l, n) in [(self.width, self.bays[0]), (self.depth, self.bays[1])] {
            check_size(
                "the bays",
                (l - self.centre - 2.0 * self.corner) * 0.5 / f64::from(n),
                self.cornice * 0.38,
                self.cornice * 0.7,
            )?;
        }
        Ok(())
    }
}

/// `n` bays of the arcade from X = 0 on the plane Z = 0: a tall arched window over a flat arch.
fn arcade(s: &ManufacturesSpec, bay: f64, n: u32) -> BuildingModel {
    let f = s.cornice / 52.0;
    let mut one = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let m = &mut one;
    let r = bay * 0.315;
    let (low, spring, beam) = (14.6 * f, 33.0 * f, 44.5 * f);
    let mid = bay * 0.5;
    let pier = bay * 0.5 - r;
    // piers with a base and a cap
    for x in [0.0, bay - pier] {
        m.once(
            soft_box(v3(x, 0.0, -0.9), v3(x + pier, low, 0.0), 0.012),
            STAFF,
        );
        m.once(
            soft_box(v3(x, low, -0.6), v3(x + pier, spring, 0.0), 0.012),
            STAFF,
        );
        m.block(v3(x, 0.0, -0.1), v3(x + pier, 1.8 * f, 0.14), 0.03, STAFF);
        m.block(
            v3(x, low - 1.0 * f, -0.1),
            v3(x + pier, low, 0.12),
            0.03,
            STAFF,
        );
        m.block(
            v3(x, spring - 1.7 * f, -0.1),
            v3(x + pier, spring, 0.20),
            0.04,
            STAFF,
        );
        let q = m.shape(field(pier - 1.6 * f, 13.0 * f, 0.10), STAFF);
        m.stand(q, v3(x + pier * 0.5, 24.0 * f, 0.0), 0.0);
    }
    // flat arch over the opening below, band and window sill
    let k = 12;
    let (rise, yb) = (2.9 * f, low - 3.6 * f);
    let rr = (r * r + rise * rise) / (2.0 * rise);
    let low_arch = |x: f64| yb + rise - rr + (rr * rr - x * x).max(0.0).sqrt();
    let mut p: Vec<DVec2> = (0..=k)
        .map(|i| {
            let x = r - 2.0 * r * f64::from(i) / f64::from(k);
            v2(mid + x, low_arch(x))
        })
        .collect();
    p.reverse();
    p.extend([v2(mid + r, low + 2.3 * f), v2(mid - r, low + 2.3 * f)]);
    m.once(
        shifted(
            crate::building_trim::plate(&p, -0.7, -0.12, 0.003),
            DVec3::ZERO,
        ),
        STAFF,
    );
    let sill = [
        v2(0.0, 0.0),
        v2(0.06, 0.05),
        v2(0.06, 0.22),
        v2(0.18, 0.32),
        v2(0.18, 0.42),
    ];
    m.bears = false;
    rail(
        m,
        &[
            v3(mid - r, low + 1.0 * f, -0.12),
            v3(mid + r, low + 1.0 * f, -0.12),
        ],
        false,
        &solid(&sill, 0.05),
        6.0,
    );
    m.bears = true;
    let y0 = low + 2.3 * f;
    sash(
        m,
        v3(mid, y0, -0.45),
        2.0 * r,
        spring + r - y0,
        [6, 7],
        0.08,
        true,
    );
    m.tint = tone::DEEP;
    m.block(
        v3(0.0, low - 0.35, -5.2),
        v3(bay, low + 0.05, -0.65),
        0.0,
        STAFF,
    );
    m.tint = tone::WALL;
    arch_wall(
        m,
        [0.0, bay],
        [spring, beam],
        0.0,
        0.5,
        mid,
        spring,
        r,
        1.5 * f,
        17,
    );
    m.tint = tone::CARVED;
    let c = cartouche(m, 1.9 * f, 2.6 * f);
    m.stand(c, v3(mid, spring + r + 1.2 * f, 0.10), 0.0);
    let w = wreath(m, 1.5 * f);
    m.stand(w, v3(0.0, spring + 0.74 * r, 0.0), 0.0);
    m.tint = tone::WALL;
    // clerestory window over the gallery roof
    let mut all = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let at: Vec<(DVec3, f64)> = (0..n)
        .map(|i| (v3(bay * f64::from(i), 0.0, 0.0), 0.0))
        .collect();
    repeat(&mut all, &one, &at);
    let len = bay * f64::from(n);
    let h = s.cornice - beam;
    entab(
        &mut all,
        &[v3(0.0, beam, 0.0), v3(len, beam, 0.0)],
        false,
        &Entab {
            cast: bay * 0.5,
            brackets: 0.0,
            back: 0.6,
            ..Entab::corinthian(h, 3.6 * f)
        },
    );
    // pierced parapet with urns over the piers
    let run = Run::new(
        vec![v3(0.0, s.cornice, -0.1), v3(len, s.cornice, -0.1)],
        false,
    );
    let posts: Vec<f64> = (0..=n)
        .map(|i| (bay * f64::from(i)).clamp(0.6, len - 0.6))
        .collect();
    balustrade(
        &mut all,
        &run,
        &posts,
        &BalustradeSpec {
            height: 6.0 * f,
            post: 3.4 * f,
            thick: 1.5 * f,
            pitch: 1.9 * f,
            stuff: STAFF,
        },
    );
    let urn: Vec<DVec2> = [
        (0.0, 0.0),
        (0.5, 0.0),
        (0.5, 0.2),
        (0.2, 0.4),
        (0.28, 0.6),
        (0.85, 1.2),
        (0.95, 1.7),
        (0.6, 2.1),
        (0.7, 2.25),
        (0.3, 2.6),
        (0.12, 3.0),
        (0.0, 3.1),
    ]
    .iter()
    .map(|&(x, y)| v2(x * f * 1.2, y * f * 1.2))
    .collect();
    let urn = all.shape(turned(&urn, 16), STAFF);
    all.bears = false;
    for p in posts {
        all.stand(urn, v3(p, s.cornice + 6.0 * f, -0.1), 0.0);
    }
    all
}

/// Middle of a front of Manufactures: great arch between two small ones, four columns.
fn great_gate(s: &ManufacturesSpec) -> BuildingModel {
    let f = s.attic / 115.0;
    let mut one = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let m = &mut one;
    let hw = s.centre * 0.5;
    let (z, zc) = (7.0 * f, 12.0 * f);
    let (ped, d) = (15.0 * f, 7.0 * f);
    let (beam, top) = (80.0 * f, 94.0 * f);
    let r = s.arch[0] * 0.5;
    let spring = s.arch[1] - r;
    let (r2, s2) = (9.0 * f, 34.0 * f);
    let axes = [-53.0 * f, -25.4 * f, 25.4 * f, 53.0 * f];
    // wall: great arch in the middle, a small one between each pair of columns
    let q = 25.4 * f;
    arch_wall(m, [-q, q], [0.0, beam], z, 0.8, 0.0, spring, r, 3.6 * f, 27);
    for e in [-1.0f64, 1.0] {
        let x = e * 39.2 * f;
        arch_wall(
            m,
            [(e * q).min(e * hw), (e * q).max(e * hw)],
            [0.0, beam],
            z,
            0.8,
            x,
            s2,
            r2,
            1.6 * f,
            17,
        );
        // panel over a band above the small arch
        let band = [
            v2(0.0, 0.0),
            v2(0.08, 0.05),
            v2(0.08, 0.3),
            v2(0.25, 0.45),
            v2(0.25, 0.6),
        ];
        m.bears = false;
        let (a, b) = (
            (e * (q + 3.0 * f)).min(e * 49.6 * f),
            (e * (q + 3.0 * f)).max(e * 49.6 * f),
        );
        rail(
            m,
            &[v3(a, 48.5 * f, z), v3(b, 48.5 * f, z)],
            false,
            &solid(&band, 0.02),
            4.0,
        );
        let p = m.shape(field(17.0 * f, 24.0 * f, 0.22), STAFF);
        m.stand(p, v3(x, 64.5 * f, z), 0.0);
        m.tint = tone::CARVED;
        let g = garland(m, 12.0 * f, 2.6 * f);
        m.stand(g, v3(x, 73.0 * f, z), 0.0);
        let c = cartouche(m, 4.0 * f, 5.0 * f);
        m.stand(c, v3(x, s2 + r2 + 1.6 * f, z + 0.1), 0.0);
        m.tint = tone::WALL;
        m.bears = true;
        m.tint = tone::DEEP;
        for t in [-1.0f64, 1.0] {
            let a = x + t * r2;
            m.once(
                soft_box(
                    v3(a.min(a + t * 0.4), 0.0, z - 3.3),
                    v3(a.max(a + t * 0.4), s2 + r2 + 0.4, z - 0.78),
                    0.0,
                ),
                STAFF,
            );
        }
        m.once(
            soft_box(
                v3(x - r2 - 0.4, s2 + r2, z - 3.3),
                v3(x + r2 + 0.4, s2 + r2 + 0.4, z - 0.78),
                0.0,
            ),
            STAFF,
        );
        m.tint = tone::WALL;
        m.once(
            soft_box(
                v3((e * hw).min(e * (hw - 0.6)), 0.0, -12.0),
                v3((e * hw).max(e * (hw - 0.6)), beam, z - 0.8),
                0.0,
            ),
            STAFF,
        );
    }
    m.tint = tone::CARVED;
    let c = cartouche(m, 6.0 * f, 7.0 * f);
    m.stand(c, v3(0.0, s.arch[1] + 0.8 * f, z + 0.15), 0.0);
    // coffered porch, screen with a round window at its back
    m.tint = tone::INNER;
    let deep = 24.0 * f;
    let at = |u: f64, v: f64, o: f64| {
        let a = PI * (1.0 - u);
        v3(
            (r + o) * a.cos(),
            spring + (r + o) * a.sin(),
            z - 0.8 - deep * (1.0 - v),
        )
    };
    vault_web(
        m,
        &at,
        [11, 5],
        0.35,
        Some(Coffer {
            steps: 2,
            rib: 0.14,
            deep: 0.25,
            lean: 0.0,
        }),
        3,
        false,
        STAFF,
    );
    for e in [-1.0f64, 1.0] {
        m.once(
            soft_box(
                v3((e * r).min(e * (r + 0.4)), 0.0, z - 0.8 - deep),
                v3((e * r).max(e * (r + 0.4)), spring, z - 0.8),
                0.0,
            ),
            STAFF,
        );
    }
    let zb = z - 0.8 - deep;
    m.tint = tone::DEEP;
    arch_wall(
        m,
        [-r, r],
        [0.0, s.arch[1] + 0.3],
        zb,
        0.4,
        0.0,
        34.0 * f,
        11.0 * f,
        1.4 * f,
        15,
    );
    sash(
        m,
        v3(0.0, 0.0, zb - 0.2),
        22.0 * f,
        45.0 * f,
        [6, 11],
        0.10,
        true,
    );
    m.tint = tone::WALL;
    // columns on pedestals, entablature breaking out over each
    let col = staff_column(
        m,
        &Shaft {
            order: Order::Corinthian,
            d,
            height: beam - ped,
            filled: 0.0,
            flutes: 24,
        },
    );
    let nk = d * 5.0 / 12.0;
    let e = Entab {
        brackets: 0.0,
        back: 0.9,
        cast: 3.4,
        ..Entab::corinthian(top - beam, d)
    };
    let mut line = vec![(-hw, z - 1.0), (-hw, z + 0.05)];
    for x in axes {
        m.once(
            shifted(pedestal(10.0 * f, ped, 11.0 * f), v3(x, 0.0, zc)),
            STAFF,
        );
        set_column(m, &col, v3(x, ped, zc), 0.0);
        line.extend([
            (x - nk, z + 0.05),
            (x - nk, zc + nk),
            (x + nk, zc + nk),
            (x + nk, z + 0.05),
        ]);
    }
    line.extend([(hw, z + 0.05), (hw, z - 1.0)]);
    entab(
        m,
        &line
            .iter()
            .map(|&(x, z)| v3(x, beam, z))
            .collect::<Vec<_>>(),
        false,
        &e,
    );
    for x in axes {
        m.once(
            soft_box(
                v3(x - nk + 0.3, beam, z - 0.5),
                v3(x + nk - 0.3, top, zc + nk - 0.4),
                0.0,
            ),
            STAFF,
        );
        // pedestals that carried the eagles
        m.once(
            shifted(
                pedestal(8.6 * f, 21.0 * f, 8.6 * f),
                v3(x, top, zc - 1.0 * f),
            ),
            STAFF,
        );
        m.once(
            shifted(
                pedestal(5.0 * f, 4.0 * f, 5.0 * f),
                v3(x, s.attic - 0.05, zc - 1.0 * f),
            ),
            STAFF,
        );
        flag(
            m,
            v3(x, s.attic + 4.0 * f - 0.05, zc - 1.0 * f),
            34.0 * f,
            15.0 * f,
            1.0,
            -0.5,
        );
    }
    let za = z + 0.6 * f;
    sheets(
        m,
        [-hw + 0.6, hw - 0.6],
        [top, s.attic - 1.6 * f],
        za,
        0.6,
        &[],
        v2(3.0, 1.6),
        0.004,
    );
    m.bears = false;
    let q = m.shape(field(17.0 * f, 11.0 * f, 0.2), STAFF);
    let q2 = m.shape(field(40.0 * f, 11.0 * f, 0.2), STAFF);
    for (x, q) in [(-39.2 * f, q), (0.0, q2), (39.2 * f, q)] {
        m.stand(q, v3(x, top + 10.0 * f, za), 0.0);
    }
    let ch = 1.7 * f;
    entab(
        m,
        &[
            v3(-hw + 0.6, s.attic - ch, -11.0),
            v3(-hw + 0.6, s.attic - ch, za),
            v3(hw - 0.6, s.attic - ch, za),
            v3(hw - 0.6, s.attic - ch, -11.0),
        ],
        false,
        &Entab {
            architrave: ch * 0.14,
            frieze: ch * 0.12,
            cornice: ch * 0.74,
            projection: ch * 0.8,
            d: 1.0,
            back: 0.5,
            dentils: false,
            brackets: 0.0,
            crown: Crown::Plain,
            cast: 3.4,
        },
    );
    m.bears = true;
    for e in [-1.0f64, 1.0] {
        m.once(
            soft_box(
                v3((e * (hw - 0.6)).min(e * (hw - 1.1)), beam, -11.2),
                v3(
                    (e * (hw - 0.6)).max(e * (hw - 1.1)),
                    s.attic - 0.2,
                    za - 0.55,
                ),
                0.0,
            ),
            STAFF,
        );
    }
    m.once(
        soft_box(
            v3(-hw + 0.7, beam, -11.6),
            v3(hw - 0.7, s.attic - 0.2, -11.1),
            0.0,
        ),
        STAFF,
    );
    m.once(
        soft_box(
            v3(-hw + 0.8, s.attic - 0.5, -11.2),
            v3(hw - 0.8, s.attic - 0.05, za - 0.4),
            0.0,
        ),
        Stuff::Lead,
    );
    one
}

/// Corner pavilion of Manufactures about its middle; the same on all four sides.
fn gate_corner(s: &ManufacturesSpec) -> BuildingModel {
    let f = s.corner / 60.0;
    let h = s.corner * 0.5;
    let mut side = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let m = &mut side;
    let z = h - 4.0 * f;
    let (ped, beam, top, att) = (13.0 * f, 57.0 * f, 67.5 * f, 83.0 * f);
    let (r, spring) = (13.5 * f, 39.0 * f);
    let d = 4.8 * f;
    arch_wall(m, [-z, z], [0.0, beam], z, 0.7, 0.0, spring, r, 2.4 * f, 23);
    let col = staff_column(
        m,
        &Shaft {
            order: Order::Corinthian,
            d,
            height: beam - ped,
            filled: 0.0,
            flutes: 24,
        },
    );
    let nk = d * 5.0 / 12.0;
    let zc = z + 2.2 * f;
    for e in [-1.0, 1.0] {
        m.once(
            shifted(pedestal(13.0 * f, ped, 6.6 * f), v3(e * 22.6 * f, 0.0, zc)),
            STAFF,
        );
        for x in [19.6 * f, 25.8 * f] {
            set_column(m, &col, v3(e * x, ped, zc), 0.0);
        }
        m.once(
            soft_box(
                v3((e * 22.7 * f) - 5.0 * f, beam, z - 0.5),
                v3((e * 22.7 * f) + 5.0 * f, top, zc + nk - 0.4),
                0.0,
            ),
            STAFF,
        );
    }
    m.tint = tone::CARVED;
    let c = cartouche(m, 4.6 * f, 5.6 * f);
    m.stand(c, v3(0.0, spring + r + 1.3 * f, z + 0.1), 0.0);
    m.tint = tone::WALL;
    let e = Entab {
        brackets: 0.0,
        back: 0.8,
        cast: 3.4,
        ..Entab::corinthian(top - beam, d)
    };
    let (a, b) = (19.6 * f - nk, 25.8 * f + nk);
    let zz = z + 0.05;
    entab(
        m,
        &[
            v3(-b, beam, zz - 0.7),
            v3(-b, beam, zc + nk),
            v3(-a, beam, zc + nk),
            v3(-a, beam, zz),
            v3(a, beam, zz),
            v3(a, beam, zc + nk),
            v3(b, beam, zc + nk),
            v3(b, beam, zz - 0.7),
        ],
        false,
        &e,
    );
    let za = z - 0.6 * f;
    sheets(
        m,
        [-za, za],
        [top - 0.6, att - 1.4 * f],
        za,
        0.5,
        &[],
        v2(3.0, 1.6),
        0.004,
    );
    m.bears = false;
    let q = m.shape(field(26.0 * f, 8.0 * f, 0.2), STAFF);
    m.stand(q, v3(0.0, top + 7.6 * f, za), 0.0);
    m.bears = true;
    for e in [-1.0, 1.0] {
        m.once(
            shifted(
                pedestal(8.4 * f, att - top, 6.6 * f),
                v3(e * 22.7 * f, top, z),
            ),
            STAFF,
        );
        m.tint = tone::CARVED;
        let w = wreath(m, 2.2 * f);
        m.stand(w, v3(e * 22.7 * f, top + 8.0 * f, z + 3.28 * f), 0.0);
        m.tint = tone::WALL;
    }
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    repeat(
        &mut m,
        &side,
        &[
            (DVec3::ZERO, 0.0),
            (DVec3::ZERO, FRAC_PI_2),
            (DVec3::ZERO, PI),
            (DVec3::ZERO, -FRAC_PI_2),
        ],
    );
    let ch = 1.5 * f;
    entab(
        &mut m,
        &[
            v3(-za, att - ch, za),
            v3(za, att - ch, za),
            v3(za, att - ch, -za),
            v3(-za, att - ch, -za),
        ],
        true,
        &Entab {
            architrave: ch * 0.14,
            frieze: ch * 0.12,
            cornice: ch * 0.74,
            projection: ch * 0.8,
            d: 1.0,
            back: 0.5,
            dentils: false,
            brackets: 0.0,
            crown: Crown::Plain,
            cast: 3.4,
        },
    );
    m.once(
        soft_box(
            v3(-za + 0.2, att - 0.5, -za + 0.2),
            v3(za - 0.2, att - 0.05, za - 0.2),
            0.0,
        ),
        Stuff::Lead,
    );
    // inner ceiling and dark core seen through the arches
    m.tint = tone::DEEP;
    m.once(
        soft_box(
            v3(-z + 0.6, spring + r, -z + 0.6),
            v3(z - 0.6, spring + r + 0.4, z - 0.6),
            0.0,
        ),
        STAFF,
    );
    m.tint = tone::WALL;
    for (x, zz) in [(-1.0, 1.0), (1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)] {
        let q = v3(x * (za - 3.4 * f), att - 0.06, zz * (za - 3.4 * f));
        m.once(shifted(pedestal(4.6 * f, 3.4 * f, 4.6 * f), q), STAFF);
        flag(
            &mut m,
            q + DVec3::Y * 3.35 * f,
            28.0 * f,
            13.0 * f,
            if x * zz > 0.0 { 2.0 } else { 1.0 },
            -0.5,
        );
    }
    m
}

/// Closed sheet between two rows of points with the same count, `t` thick downwards.
pub(crate) fn sheet(a: &[DVec3], b: &[DVec3], t: f64) -> PieceMesh {
    let ring = |p: &DVec3, q: &DVec3| vec![*p, *q, *q - DVec3::Y * t, *p - DVec3::Y * t];
    let rows: Vec<Vec<DVec3>> = a.iter().zip(b).map(|(p, q)| ring(p, q)).collect();
    let mut m = skin(&rows, true);
    let n = rows.len() - 1;
    let d = (a[n] - a[0]).normalize_or(DVec3::X);
    join(&mut m, &lid(&rows[0], -d));
    join(&mut m, &lid(&rows[n], d));
    outward(m)
}

/// Builds Manufactures and Liberal Arts.
pub fn manufactures_building(s: &ManufacturesSpec) -> Result<BuildingModel, ClassicalError> {
    s.check()?;
    let f = s.cornice / 52.0;
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let (hx, hz) = (s.width * 0.5, s.depth * 0.5);
    let out = 2.5 * f;
    let gate = great_gate(s);
    let mut gates = Vec::new();
    let mut runs = Vec::new();
    for (k, (l, n)) in [(s.width, s.bays[0]), (s.depth, s.bays[1])]
        .into_iter()
        .enumerate()
    {
        let len = (l - s.centre) * 0.5 - s.corner;
        let part = arcade(s, len / f64::from(n), n);
        let h = if k == 0 { hz } else { hx } - out;
        let mut at = Vec::new();
        for i in 0..2 {
            let yaw = FRAC_PI_2 * k as f64 + PI * f64::from(i);
            let t = bevy_math::DMat3::from_rotation_y(yaw);
            at.push((t * v3(s.centre * 0.5, 0.0, h), yaw));
            at.push((t * v3(-s.centre * 0.5 - len, 0.0, h), yaw));
            gates.push((t * v3(0.0, 0.0, h), yaw));
        }
        runs.push((part, at));
    }
    for (p, at) in &runs {
        repeat(&mut m, p, at);
    }
    repeat(&mut m, &gate, &gates);
    let c = gate_corner(s);
    let (cx, cz) = (hx - s.corner * 0.5, hz - s.corner * 0.5);
    repeat(
        &mut m,
        &c,
        &[
            (v3(cx, 0.0, cz), 0.0),
            (v3(-cx, 0.0, cz), 0.0),
            (v3(cx, 0.0, -cz), 0.0),
            (v3(-cx, 0.0, -cz), 0.0),
        ],
    );
    // ---- roofs, from the outside in: gallery, nave, inner gallery, hall ----
    // half widths of the rings, measured from the front
    let g = s.width / 787.0;
    let ring = |d: f64, y: f64| {
        [
            v3(-hx + d, y, hz - d),
            v3(hx - d, y, hz - d),
            v3(hx - d, y, -hz + d),
            v3(-hx + d, y, -hz + d),
        ]
    };
    let wall = |m: &mut BuildingModel, d: f64, y0: f64, y1: f64, band: [f64; 2]| {
        // upright wall with a band of windows
        let p = ring(d, y0);
        for i in 0..4 {
            let j = (i + 1) % 4;
            let l = p[i].distance(p[j]);
            let u = (p[j] - p[i]) / l;
            let o = v3(-u.z, 0.0, u.x);
            let yaw = o.x.atan2(o.z);
            let n = (l / (12.4 * f)).round().max(1.0);
            let w = l / n;
            let a = m.shape(
                soft_box(
                    v3(-w * 0.5, 0.0, -0.3),
                    v3(w * 0.5, band[0] - y0, 0.0),
                    0.01,
                ),
                STAFF,
            );
            let b = m.shape(
                soft_box(
                    v3(-w * 0.5, band[1] - y0, -0.3),
                    v3(w * 0.5, y1 - y0, 0.06),
                    0.01,
                ),
                STAFF,
            );
            let c = m.shape(
                soft_box(
                    v3(-0.9 * f, band[0] - y0, -0.3),
                    v3(0.9 * f, band[1] - y0, 0.05),
                    0.01,
                ),
                STAFF,
            );
            let v = m.shape(
                soft_box(
                    v3(-w * 0.5, band[0] - y0, -0.16),
                    v3(w * 0.5, band[1] - y0, -0.13),
                    0.0,
                ),
                Stuff::Glass,
            );
            for e in 0..n as usize {
                let q = p[i] + u * w * (e as f64 + 0.5);
                for s in [a, b, v] {
                    m.stand(s, q, yaw);
                }
                m.stand(c, q + u * w * 0.5, yaw);
            }
        }
    };
    m.bears = true;
    let ft = |v: f64| v * g;
    let yy = |v: f64| v * f;
    wall(&mut m, ft(46.0), yy(54.0), yy(76.0), [yy(64.0), yy(72.0)]);
    wall(
        &mut m,
        ft(203.0),
        yy(80.0),
        yy(108.0),
        [yy(84.5), yy(104.0)],
    );
    // ---- all that was plaster on a frame: here are the frame and the hall ----
    hang_staff(&mut m);
    inside(&mut m, s);
    let mut w = Works::new(&mut m);
    let hw = s.centre * 0.5;
    let (z, g) = (7.0 * s.attic / 115.0, s.attic / 115.0);
    for &(at, yaw) in &gates {
        let (x, q) = (hw - 1.0, 25.4 * g);
        w.cage(
            at,
            yaw,
            &[-x, -q, q, x],
            &[-10.7, z - 1.15],
            &[0.0, 44.0 * g, 80.0 * g, 98.0 * g, s.attic - 0.55],
            0.36,
        );
    }
    let q = 26.0 * s.corner / 60.0 - 0.95;
    for (x, zz) in [(cx, cz), (-cx, cz), (cx, -cz), (-cx, -cz)] {
        let e = s.corner / 60.0;
        w.cage(
            v3(x, 0.0, zz),
            0.0,
            &[-q, -14.4 * e, 14.4 * e, q],
            &[-q, -14.4 * e, 14.4 * e, q],
            &[0.0, 26.0 * e, 53.4 * e, 67.0 * e, 81.2 * e],
            0.30,
        );
    }
    m.bears = false;
    let gallery = m.storeys.get(1).map_or(0.0, |s| s.elevation);
    let high: Vec<bool> = m.boxes().iter().map(|b| b.center.y > gallery).collect();
    for (p, h) in m.pieces.iter_mut().zip(high) {
        p.storey = u16::from(h);
    }
    m.tint = tone::WALL;
    seal(&mut m);
    Ok(m)
}

// ---------------------------------------------------------------------------------------------
// Machinery Hall

/// Measures of Machinery Hall in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MachinerySpec {
    pub length: f64,
    pub width: f64,
    pub corner: f64,
    /// Wall with the portico between the towers.
    pub centre: f64,
    /// Bays of a wing on the long and on the short fronts.
    pub bays: [u32; 2],
    pub cornice: f64,
    /// Top of the wall behind the gable and of the towers.
    pub wall: f64,
    pub towers: f64,
    pub roof: f64,
}

impl Default for MachinerySpec {
    fn default() -> Self {
        Self {
            length: 846.0 * FT,
            width: 492.0 * FT,
            corner: 50.0 * FT,
            centre: 142.0 * FT,
            bays: [22, 9],
            cornice: 62.5 * FT,
            wall: 100.0 * FT,
            towers: 203.0 * FT,
            roof: 97.0 * FT,
        }
    }
}

impl MachinerySpec {
    pub fn check(&self) -> Result<(), ClassicalError> {
        check_size("the length", self.length, 80.0, 600.0)?;
        check_size("the width", self.width, 50.0, self.length)?;
        check_count("bays", self.bays[0], 1, 60)?;
        check_count("bays", self.bays[1], 1, 60)?;
        check_size("the cornice", self.cornice, 7.0, 40.0)?;
        check_size(
            "the wall",
            self.wall,
            self.cornice * 1.3,
            self.cornice * 2.2,
        )?;
        check_size("the towers", self.towers, self.wall * 1.5, self.wall * 3.0)?;
        check_size("the roof", self.roof, self.cornice * 1.2, self.towers)?;
        check_size("the centre", self.centre, self.wall * 1.1, self.wall * 2.0)?;
        check_size(
            "the corners",
            self.corner,
            self.cornice * 0.6,
            self.cornice * 1.2,
        )?;
        for (l, n) in [(self.length, self.bays[0]), (self.width, self.bays[1])] {
            check_size(
                "the bays",
                (l - self.centre - 2.0 * self.corner) * 0.5 / f64::from(n),
                self.cornice * 0.14,
                self.cornice * 0.35,
            )?;
        }
        Ok(())
    }
}

/// `n` bays from X = 0: round arches below, a loggia of Corinthian columns above.
fn loggia(s: &MachinerySpec, bay: f64, n: u32) -> BuildingModel {
    let f = s.cornice / 62.5;
    let mut one = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let m = &mut one;
    let mid = bay * 0.5;
    let (r, spring) = (bay * 0.335, 13.0 * f);
    let (sill, beam) = (22.5 * f, 54.0 * f);
    arch_wall(
        m,
        [0.0, bay],
        [0.0, sill],
        0.0,
        0.6,
        mid,
        spring,
        r,
        0.9 * f,
        11,
    );
    m.block(
        v3(0.0, spring - 0.75, -0.1),
        v3(mid - r, spring - 0.35, 0.12),
        0.03,
        STAFF,
    );
    m.block(
        v3(mid + r, spring - 0.75, -0.1),
        v3(bay, spring - 0.35, 0.12),
        0.03,
        STAFF,
    );
    let belt = [
        v2(0.0, 0.0),
        v2(0.06, 0.04),
        v2(0.06, 0.3),
        v2(0.22, 0.42),
        v2(0.22, 0.56),
        v2(0.15, 0.6),
    ];
    m.bears = false;
    rail(
        m,
        &[v3(0.0, sill - 0.6, 0.0), v3(bay, sill - 0.6, 0.0)],
        false,
        &solid(&belt, 0.4),
        6.0,
    );
    m.bears = true;
    // column on a pedestal in the balustrade, wall with doors behind
    let d = 2.75 * f;
    let ph = 4.2 * f;
    let col = staff_column(
        m,
        &Shaft {
            order: Order::Corinthian,
            d,
            height: beam - sill - ph,
            filled: 0.0,
            flutes: 0,
        },
    );
    m.once(
        shifted(pedestal(1.35 * d, ph, 1.35 * d), v3(0.0, sill, -0.7 * d)),
        STAFF,
    );
    set_column(m, &col, v3(0.0, sill + ph, -0.7 * d), 0.0);
    let run = Run::new(
        vec![
            v3(0.7 * d, sill, -0.7 * d),
            v3(bay - 0.7 * d, sill, -0.7 * d),
        ],
        false,
    );
    balustrade(
        m,
        &run,
        &[],
        &BalustradeSpec {
            height: ph * 0.94,
            post: 0.4,
            thick: 0.9 * f,
            pitch: 1.0 * f,
            stuff: STAFF,
        },
    );
    m.tint = tone::DEEP;
    m.once(
        soft_box(v3(0.0, sill - 0.35, -3.6), v3(bay, sill - 0.01, -0.55), 0.0),
        STAFF,
    );
    let zb = -3.2;
    let low = [mid - 2.6 * f, mid + 2.6 * f, 3.0 * f, 17.0 * f];
    sheets(
        m,
        [0.0, bay],
        [0.0, sill - 0.35],
        zb,
        0.3,
        &[low],
        v2(3.0, 2.0),
        0.003,
    );
    sash(
        m,
        v3(mid, low[2], zb - 0.15),
        low[1] - low[0],
        low[3] - low[2],
        [3, 6],
        0.07,
        false,
    );
    sheets(
        m,
        [0.0, bay],
        [sill, beam + 0.4],
        zb,
        0.3,
        &[[mid - 2.6 * f, mid + 2.6 * f, sill, sill + 20.0 * f]],
        v2(3.0, 2.0),
        0.003,
    );
    sash(
        m,
        v3(mid, sill, zb - 0.15),
        5.2 * f,
        20.0 * f,
        [4, 8],
        0.07,
        false,
    );
    m.once(
        soft_box(
            v3(0.0, beam + 0.3, zb - 0.3),
            v3(bay, beam + 0.6, -0.3),
            0.0,
        ),
        STAFF,
    );
    m.tint = tone::WALL;
    let mut all = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let at: Vec<(DVec3, f64)> = (0..n)
        .map(|i| (v3(bay * f64::from(i), 0.0, 0.0), 0.0))
        .collect();
    repeat(&mut all, &one, &at);
    let len = bay * f64::from(n);
    let h = s.cornice - beam;
    entab(
        &mut all,
        &[v3(0.0, beam, -0.28 * d), v3(len, beam, -0.28 * d)],
        false,
        &Entab {
            cast: bay,
            brackets: 0.0,
            back: 0.95 * d,
            ..Entab::corinthian(h, d)
        },
    );
    let run = Run::new(
        vec![v3(0.0, s.cornice, -0.3), v3(len, s.cornice, -0.3)],
        false,
    );
    let posts: Vec<f64> = (0..=n)
        .map(|i| (bay * f64::from(i)).clamp(0.5, len - 0.5))
        .collect();
    balustrade(
        &mut all,
        &run,
        &posts,
        &BalustradeSpec {
            height: 5.4 * f,
            post: 2.6 * f,
            thick: 1.4 * f,
            pitch: 1.3 * f,
            stuff: STAFF,
        },
    );
    all
}

/// One of the towers, standing on Y = 0, `h` high (92 of 200 ft of the whole front).
fn tower(h: f64) -> BuildingModel {
    let f = h / 96.0;
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    // open stage with rusticated corners; its arches hold small columns
    let w = 15.0 * f;
    let mut side = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let p = &mut side;
    let (y0, y1) = (0.0, 27.0 * f);
    p.once(
        soft_box(v3(-w, y0, w - 0.8), v3(w, 6.0 * f, w), 0.02),
        STAFF,
    );
    p.bears = false;
    let run = Run::new(
        vec![
            v3(-w + 7.4 * f, 1.2 * f, w + 0.02),
            v3(w - 7.4 * f, 1.2 * f, w + 0.02),
        ],
        false,
    );
    balustrade(
        p,
        &run,
        &[],
        &BalustradeSpec {
            height: 4.6 * f,
            post: 0.4,
            thick: 0.9 * f,
            pitch: 1.05 * f,
            stuff: STAFF,
        },
    );
    p.bears = true;
    arch_wall(
        p,
        [-w + 7.0 * f, w - 7.0 * f],
        [6.0 * f, y1],
        w - 0.5 * f,
        0.6,
        0.0,
        17.5 * f,
        6.0 * f,
        1.4 * f,
        13,
    );
    let c = staff_column(
        p,
        &Shaft {
            order: Order::Tuscan,
            d: 1.5 * f,
            height: 11.5 * f,
            filled: 0.0,
            flutes: 0,
        },
    );
    for e in [-1.0, 1.0] {
        set_column(p, &c, v3(e * 5.0 * f, 6.0 * f, w - 1.6 * f), 0.0);
    }
    p.once(
        soft_box(
            v3(-6.4 * f, 17.4 * f, w - 2.4 * f),
            v3(6.4 * f, 18.6 * f, w - 0.9 * f),
            0.02,
        ),
        STAFF,
    );
    // blocks of the corner, every second one standing out
    for k in 0..9 {
        let (a, b) = (
            6.0 * f + 21.0 * f * f64::from(k) / 9.0,
            6.0 * f + 21.0 * f * f64::from(k + 1) / 9.0,
        );
        let o = if k % 2 == 0 { 0.5 * f } else { 0.0 };
        p.once(
            soft_box(
                v3(-w - o, a + 0.004, w - 7.0 * f),
                v3(-w + 7.0 * f + o * 0.6, b - 0.004, w + o),
                0.05,
            ),
            STAFF,
        );
    }
    let turns: Vec<(DVec3, f64)> = (0..4)
        .map(|i| (DVec3::ZERO, FRAC_PI_2 * f64::from(i)))
        .collect();
    repeat(&mut m, &side, &turns);
    let sq = |r: f64, y: f64| [v3(-r, y, r), v3(r, y, r), v3(r, y, -r), v3(-r, y, -r)];
    let corn = |h: f64, p: f64| Entab {
        architrave: h * 0.22,
        frieze: h * 0.20,
        cornice: h * 0.58,
        projection: p,
        d: 2.0 * f,
        back: 0.9,
        dentils: true,
        brackets: 0.0,
        crown: Crown::Plain,
        cast: 9.0,
    };
    entab(&mut m, &sq(w + 0.1, y1), true, &corn(3.6 * f, 2.2 * f));
    m.once(soft_box(v3(-w, y1, -w), v3(w, y1 + 3.5 * f, w), 0.0), STAFF);
    // second stage: closed, with a small framed window and corner strips
    let y = y1 + 3.6 * f;
    let w2 = 11.6 * f;
    let r = Run::new(sq(w2 + 1.2 * f, y - 0.02).to_vec(), true);
    let l = r.length() / 4.0;
    m.bears = false;
    balustrade(
        &mut m,
        &r,
        &[0.01, l, 2.0 * l, 3.0 * l].map(|v| v + 0.4),
        &BalustradeSpec {
            height: 4.0 * f,
            post: 1.6 * f,
            thick: 0.9 * f,
            pitch: 1.0 * f,
            stuff: STAFF,
        },
    );
    m.bears = true;
    let mut side = BuildingModel {
        bears: true,
        ..Default::default()
    };
    for e in [-1.0f64, 1.0] {
        for k in 0..6 {
            let (a, b) = (
                y + 16.0 * f * f64::from(k) / 6.0,
                y + 16.0 * f * f64::from(k + 1) / 6.0,
            );
            let x = [
                (e * w2).min(e * (w2 - 4.0 * f)),
                (e * w2).max(e * (w2 - 4.0 * f)),
            ];
            side.once(
                soft_box(
                    v3(x[0], a + 0.004, w2 - 0.05),
                    v3(
                        x[1],
                        b - 0.004,
                        w2 + if k % 2 == 0 { 0.7 } else { 0.35 } * f,
                    ),
                    0.04,
                ),
                STAFF,
            );
        }
    }
    let t = 0.3 * f;
    let hole = [-1.9 * f, 1.9 * f, y + 4.6 * f, y + 11.0 * f];
    sheets(
        &mut side,
        [-w2, w2 - t],
        [y - 0.05, y + 16.0 * f],
        w2,
        t,
        &[hole],
        v2(3.0, 1.8),
        0.003,
    );
    sash(
        &mut side,
        v3(0.0, hole[2], w2 - t * 0.5),
        hole[1] - hole[0],
        hole[3] - hole[2],
        [2, 4],
        0.08,
        false,
    );
    side.once(
        shifted(
            crate::classical_wall::surround(3.8 * f, 6.4 * f, 0.8 * f),
            v3(0.0, y + 4.6 * f, w2),
        ),
        STAFF,
    );
    side.once(
        shifted(
            crate::classical_wall::hood(3.2 * f, crate::classical_wall::Hood::Triangular),
            v3(0.0, y + 11.9 * f, w2),
        ),
        STAFF,
    );
    repeat(&mut m, &side, &turns);
    entab(
        &mut m,
        &sq(w2 + 0.4 * f, y + 15.2 * f),
        true,
        &corn(2.8 * f, 1.8 * f),
    );
    m.once(
        soft_box(
            v3(-w2 - 0.2, y + 15.6 * f, -w2 - 0.2),
            v3(w2 + 0.2, y + 17.98 * f, w2 + 0.2),
            0.0,
        ),
        STAFF,
    );
    // urns on the corners, round lantern with openings, its balcony, cone and finial
    let y = y + 18.0 * f;
    let urn: Vec<DVec2> = [
        (0.0, 0.0),
        (1.4, 0.0),
        (1.4, 0.7),
        (0.6, 1.2),
        (0.8, 1.7),
        (2.3, 3.2),
        (2.5, 4.6),
        (1.5, 5.6),
        (1.7, 6.0),
        (0.7, 7.0),
        (0.0, 8.6),
    ]
    .iter()
    .map(|&(x, y)| v2(x * f, y * f))
    .collect();
    let urn = m.shape(turned(&urn, 18), STAFF);
    for (x, z) in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
        m.stand(urn, v3(x * 9.6 * f, y - 0.01, z * 9.6 * f), 0.0);
    }
    let ro = 7.0 * f;
    m.once(
        shifted(
            turned(
                &[
                    v2(0.0, 0.0),
                    v2(ro + 0.9 * f, 0.0),
                    v2(ro + 0.9 * f, 1.4 * f),
                    v2(ro * 0.5, 1.5 * f),
                    v2(ro * 0.5, 14.0 * f),
                    v2(0.0, 14.0 * f),
                ],
                24,
            ),
            DVec3::Y * (y - 0.03),
        ),
        STAFF,
    );
    for i in 0..8 {
        let a = PI / 4.0 * f64::from(i);
        let c = v3(a.sin(), 0.0, a.cos());
        m.once(
            moved(
                soft_box(
                    v3(-1.7 * f, y + 1.4 * f, ro - 1.6 * f),
                    v3(1.7 * f, y + 13.0 * f, ro),
                    0.03,
                ),
                bevy_math::DMat3::from_rotation_y(a),
                DVec3::ZERO,
            ),
            STAFF,
        );
        let _ = c;
    }
    let turn = |m: &mut BuildingModel, p: &[(f64, f64)], at: f64| {
        let p: Vec<DVec2> = p.iter().map(|&(x, y)| v2(x * f, y * f)).collect();
        m.once(shifted(turned(&p, 32), DVec3::Y * at), STAFF);
    };
    turn(
        &mut m,
        &[
            (0.0, 0.0),
            (7.2, 0.0),
            (7.3, 0.9),
            (8.6, 1.7),
            (8.7, 2.3),
            (0.0, 2.4),
        ],
        y + 12.9 * f,
    );
    let yb = y + 15.2 * f;
    let ring: Vec<DVec3> = (0..24)
        .map(|i| {
            let a = -PI * 2.0 * f64::from(i) / 24.0;
            v3(a.cos() * 7.6 * f, yb, a.sin() * 7.6 * f)
        })
        .map(|p| v3(p.x, p.y, p.z))
        .collect();
    let r = Run::new(ring, true);
    m.bears = false;
    let n = 8;
    let posts: Vec<f64> = (0..n)
        .map(|i| r.length() * (f64::from(i) + 0.5) / f64::from(n))
        .collect();
    balustrade(
        &mut m,
        &r,
        &posts,
        &BalustradeSpec {
            height: 4.0 * f,
            post: 1.2 * f,
            thick: 0.8 * f,
            pitch: 1.0 * f,
            stuff: STAFF,
        },
    );
    m.bears = true;
    turn(
        &mut m,
        &[
            (0.0, 0.0),
            (6.0, 0.0),
            (6.0, 1.0),
            (5.2, 1.4),
            (4.6, 6.0),
            (3.9, 12.0),
            (3.4, 14.6),
            (4.7, 15.4),
            (4.8, 16.2),
            (0.0, 16.4),
        ],
        yb,
    );
    turn(
        &mut m,
        &[
            (0.0, 0.0),
            (3.6, 0.0),
            (3.7, 1.4),
            (2.9, 1.8),
            (2.6, 4.4),
            (1.9, 8.4),
            (1.7, 9.4),
            (2.7, 10.0),
            (2.7, 10.8),
            (1.3, 11.2),
            (1.5, 13.0),
            (0.9, 14.4),
            (0.0, 14.8),
        ],
        yb + 16.3 * f,
    );
    m
}

/// Middle of a front of Machinery Hall: portico, wall, two towers.
fn mechanic_arts(s: &MachinerySpec, towers: bool) -> BuildingModel {
    let f = s.wall / 100.0;
    let mut one = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let m = &mut one;
    let hw = s.centre * 0.5;
    let z = 8.0 * f;
    let floor = 5.0 * f;
    let (beam, top) = (60.5 * f, 71.5 * f);
    let half = 41.2 * f;
    let d = 5.6 * f;
    let ped = 7.0 * f;
    let deep = 13.0 * f;
    // wall of long courses with the porch cut out
    let hole = [-half + 1.5 * f, half - 1.5 * f, 0.0, beam + 3.0 * f];
    sheets(
        m,
        [-hw, hw],
        [0.0, 92.0 * f],
        z,
        0.6,
        &[hole],
        v2(4.4, 0.95),
        0.006,
    );
    for e in [-1.0f64, 1.0] {
        tiles(
            m,
            v3((e * hw).min(e * (hw - 0.3)), 0.0, -20.0 * f),
            v3((e * hw).max(e * (hw - 0.3)), s.wall, z - 0.6),
            v3(1.0, 1.5, 4.0),
            STAFF,
        );
        let x = e * (half - 1.5 * f);
        m.tint = tone::DEEP;
        m.once(
            soft_box(
                v3(x.min(x + e * 0.4), 0.0, z - deep),
                v3(x.max(x + e * 0.4), beam + 3.0 * f, z - 0.58),
                0.0,
            ),
            STAFF,
        );
        m.tint = tone::CARVED;
        let c = cartouche(m, 7.6 * f, 13.0 * f);
        m.stand(c, v3(e * (hw - 6.0 * f), 81.0 * f, z), 0.0);
        let w = wreath(m, 2.8 * f);
        m.stand(w, v3(e * 34.0 * f, 84.0 * f, z), 0.0);
        m.tint = tone::WALL;
    }
    m.tint = tone::DEEP;
    let mut holes = Vec::new();
    for i in 0..5 {
        let x = 16.5 * f * (f64::from(i) - 2.0);
        holes.push([x - 5.0 * f, x + 5.0 * f, floor, floor + 34.0 * f]);
    }
    let zb = z - deep;
    sheets(
        m,
        [-half, half],
        [0.0, beam + 3.0 * f],
        zb,
        0.4,
        &holes,
        v2(3.0, 1.8),
        0.004,
    );
    for h in &holes {
        sash(
            m,
            v3((h[0] + h[1]) * 0.5, h[2], zb - 0.2),
            h[1] - h[0],
            h[3] - h[2],
            [4, 8],
            0.09,
            false,
        );
    }
    m.once(
        soft_box(
            v3(-half + 0.4, beam + 2.6 * f, zb - 0.3),
            v3(half - 0.4, beam + 3.4 * f, z + 12.0 * f),
            0.0,
        ),
        STAFF,
    );
    m.tint = tone::WALL;
    // six columns, a second one behind each outer one
    let zp = z + 15.0 * f;
    let col = staff_column(
        m,
        &Shaft {
            order: Order::Corinthian,
            d,
            height: beam - floor - ped,
            filled: 0.0,
            flutes: 24,
        },
    );
    let pd = m.shape(pedestal(7.6 * f, ped, 7.6 * f), STAFF);
    let mut at: Vec<(f64, f64)> = (0..6)
        .map(|i| (16.48 * f * (f64::from(i) - 2.5), zp))
        .collect();
    at.extend([(-half, z + 3.4 * f), (half, z + 3.4 * f)]);
    for (x, zz) in at {
        m.stand(pd, v3(x, floor, zz), 0.0);
        set_column(m, &col, v3(x, floor + ped, zz), 0.0);
    }
    let nk = d * 5.0 / 12.0;
    let (hx, zf) = (half + nk, zp + nk);
    let e = Entab {
        brackets: 0.0,
        back: 1.4,
        cast: 3.4,
        architrave: 2.6 * f,
        frieze: 4.2 * f,
        cornice: 4.2 * f,
        projection: 3.4 * f,
        ..Entab::corinthian(top - beam, d)
    };
    entab(
        m,
        &[
            v3(-hx, beam, z),
            v3(-hx, beam, zf),
            v3(hx, beam, zf),
            v3(hx, beam, z),
        ],
        false,
        &e,
    );
    m.bears = false;
    let t = letters_in("PALACE OF MECHANIC ARTS", 3.0 * f, 0.06, 74.0 * f);
    m.once(shifted(t, v3(0.0, beam + 3.2 * f, zf)), STAFF);
    m.bears = true;
    let ridge = pediment(
        m,
        &PedimentSpec {
            order: Order::Corinthian,
            diameter: d * 0.52,
            half: hx,
            pitch: 0.40,
            front: zf,
            foot: top,
            back: 0.5,
            stone: 3.0,
            stuff: STAFF,
        },
    );
    let k = ridge - top - 0.5 * f;
    for e in [-1.0f64, 1.0] {
        let (a, b) = (v3(e * hx, top, z - 0.3), v3(0.0, top + k, z - 0.3));
        let q = DVec3::Z * (zf - z - 0.4);
        for i in 0..5 {
            let p = |i: i32| a.lerp(b, f64::from(i) / 5.0);
            m.once(
                sheet(&[p(i), p(i) + q], &[p(i + 1), p(i + 1) + q], 0.05),
                Stuff::Lead,
            );
        }
        m.once(
            shifted(
                pedestal(4.0 * f, 3.0 * f, 4.0 * f),
                v3(e * (hx - 1.4 * f), top + 1.6 * f, zf - 1.0 * f),
            ),
            STAFF,
        );
    }
    // cornice of the wall, balustrade, towers
    let ring = [
        v3(-hw, 92.0 * f, -20.0 * f),
        v3(-hw, 92.0 * f, z),
        v3(hw, 92.0 * f, z),
        v3(hw, 92.0 * f, -20.0 * f),
    ];
    entab(
        m,
        &ring,
        false,
        &Entab {
            brackets: 0.0,
            back: 0.8,
            cast: 3.4,
            projection: 3.6 * f,
            ..Entab::corinthian(8.0 * f, 5.0 * f)
        },
    );
    m.tint = tone::CARVED;
    let g = garland(m, 4.4 * f, 1.3 * f);
    for i in 0..26 {
        m.stand(
            g,
            v3(5.3 * f * (f64::from(i) - 12.5), 92.0 * f + 4.2 * f, z),
            0.0,
        );
    }
    m.tint = tone::WALL;
    tiles(
        m,
        v3(-hw + 0.5, s.wall - 0.10, -20.0 * f),
        v3(hw - 0.5, s.wall - 0.03, z - 0.5),
        v3(2.4, 1.0, 2.4),
        Stuff::Lead,
    );
    tiles(
        m,
        v3(-hw + 0.3, s.cornice - 0.8, -20.0 * f),
        v3(hw - 0.3, s.wall - 0.1, -20.0 * f + 0.3),
        v3(4.0, 1.5, 1.0),
        STAFF,
    );
    let run = Run::new(
        vec![
            v3(-38.0 * f, s.wall, z - 0.3),
            v3(38.0 * f, s.wall, z - 0.3),
        ],
        false,
    );
    let l = run.length();
    let posts: Vec<f64> = (0..=6)
        .map(|i| 0.7 + (l - 1.4) * f64::from(i) / 6.0)
        .collect();
    m.bears = false;
    balustrade(
        m,
        &run,
        &posts,
        &BalustradeSpec {
            height: 6.4 * f,
            post: 3.0 * f,
            thick: 1.6 * f,
            pitch: 1.6 * f,
            stuff: STAFF,
        },
    );
    m.bears = true;
    if towers {
        let t = tower(s.towers - s.wall);
        let zt = z - 15.6 * f;
        repeat(
            m,
            &t,
            &[
                (v3(-54.0 * f, s.wall - 0.04, zt), 0.0),
                (v3(54.0 * f, s.wall - 0.04, zt), 0.0),
            ],
        );
    }
    // steps
    let (w, zq) = (half + 5.0 * f, zp + 4.6 * f);
    tiles(
        m,
        v3(-w, floor - 0.12, zb),
        v3(w, floor, zq),
        v3(3.0, 1.0, 2.0),
        STAFF,
    );
    tiles(
        m,
        v3(-w, 0.0, zq - 0.2),
        v3(w, floor - 0.12, zq),
        v3(3.0, 2.0, 1.0),
        STAFF,
    );
    for e in [-1.0f64, 1.0] {
        tiles(
            m,
            v3((e * w).min(e * (w - 0.2)), 0.0, zb),
            v3((e * w).max(e * (w - 0.2)), floor - 0.12, zq - 0.2),
            v3(1.0, 2.0, 3.0),
            STAFF,
        );
    }
    // sleepers and short posts under the floor
    m.once(
        soft_box(
            v3(-half, floor - 0.42, zp - 0.2),
            v3(half, floor - 0.12, zp + 0.2),
            0.01,
        ),
        Stuff::Timber,
    );
    let mut st = BuildingModel {
        bears: true,
        ..Default::default()
    };
    crate::classical_wall::flight(
        &mut st,
        DVec3::ZERO,
        2.0 * half + 9.0 * f,
        floor,
        ((floor / 0.155).round() as u32).max(2),
        0.36,
        STAFF,
    );
    repeat(m, &st, &[(v3(0.0, floor, zp + 4.6 * f), 0.0)]);
    one
}

/// Corner pavilion with its dome and lantern about the middle.
fn domed_corner(s: &MachinerySpec) -> BuildingModel {
    let f = s.corner / 50.0;
    let g = s.cornice / 62.5;
    let h = s.corner * 0.5;
    let mut side = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let m = &mut side;
    let (sill, beam) = (22.5 * g, 54.0 * g);
    let r = 6.0 * f;
    arch_wall(
        m,
        [-h, h],
        [0.0, sill],
        h,
        0.6,
        0.0,
        12.0 * g,
        r,
        1.2 * f,
        13,
    );
    arch_wall(
        m,
        [-h, h],
        [sill, beam],
        h,
        0.6,
        0.0,
        41.0 * g,
        r,
        1.4 * f,
        13,
    );
    sash(
        m,
        v3(0.0, 0.0, h - 0.35),
        2.0 * r,
        12.0 * g + r,
        [4, 5],
        0.09,
        true,
    );
    sash(
        m,
        v3(0.0, sill + 2.4 * g, h - 0.35),
        2.0 * r,
        38.6 * g - sill + r,
        [4, 6],
        0.09,
        true,
    );
    m.block(
        v3(-r, sill, h - 0.6),
        v3(r, sill + 2.4 * g, h - 0.1),
        0.01,
        STAFF,
    );
    let p = staff_pilaster(
        m,
        Order::Corinthian,
        3.4 * f,
        0.5 * f,
        beam - sill - 4.2 * g,
        0,
        0.0,
    );
    for e in [-1.0, 1.0] {
        for x in [11.0 * f, 21.0 * f] {
            stand_column(m, &p, v3(e * x, sill + 4.2 * g, h), 0.0, DVec3::ONE);
            m.once(
                shifted(
                    pedestal(4.6 * f, 4.2 * g, 1.2 * f),
                    v3(e * x, sill, h + 0.1 * f),
                ),
                STAFF,
            );
        }
    }
    let belt = [
        v2(0.0, 0.0),
        v2(0.06, 0.04),
        v2(0.06, 0.3),
        v2(0.22, 0.42),
        v2(0.30, 0.56),
        v2(0.15, 0.6),
    ];
    m.bears = false;
    rail(
        m,
        &[v3(-h, sill - 0.6, h), v3(h, sill - 0.6, h)],
        false,
        &solid(&belt, 0.2),
        4.0,
    );
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    repeat(
        &mut m,
        &side,
        &[
            (DVec3::ZERO, 0.0),
            (DVec3::ZERO, FRAC_PI_2),
            (DVec3::ZERO, PI),
            (DVec3::ZERO, -FRAC_PI_2),
        ],
    );
    let sq = |r: f64, y: f64| [v3(-r, y, r), v3(r, y, r), v3(r, y, -r), v3(-r, y, -r)];
    entab(
        &mut m,
        &sq(h + 0.15 * f, beam),
        true,
        &Entab {
            brackets: 0.0,
            back: 0.7,
            cast: 3.4,
            ..Entab::corinthian(s.cornice - beam, 2.75 * f)
        },
    );
    let run = Run::new(sq(h - 0.2, s.cornice).to_vec(), true);
    let l = run.length() / 4.0;
    let posts: Vec<f64> = (0..4)
        .flat_map(|k| [0.6, l * 0.33, l * 0.67, l - 0.6].map(|v| v + l * f64::from(k)))
        .collect();
    m.bears = false;
    balustrade(
        &mut m,
        &run,
        &posts,
        &BalustradeSpec {
            height: 5.4 * g,
            post: 2.6 * f,
            thick: 1.4 * f,
            pitch: 1.3 * f,
            stuff: STAFF,
        },
    );
    m.bears = true;
    let y = s.cornice;
    tiles(
        &mut m,
        v3(-h + 0.3, y - 0.09, -h + 0.3),
        v3(h - 0.3, y - 0.02, h - 0.3),
        v3(2.4, 1.0, 2.4),
        Stuff::Lead,
    );
    // drum with openings, dome, lantern
    let c = DVec3::Y * y;
    let rd = 17.0 * f;
    drum(
        &mut m,
        c,
        &[
            v2(rd - 1.6 * f, -0.05),
            v2(rd + 0.8 * f, -0.05),
            v2(rd + 0.8 * f, 2.0 * f),
            v2(rd, 2.6 * f),
            v2(rd, 9.0 * f),
            v2(rd - 1.6 * f, 9.0 * f),
        ],
        3.0,
        STAFF,
    );
    let ring: Vec<DVec3> = (0..96)
        .map(|i| {
            let a = 2.0 * PI * f64::from(i) / 96.0;
            c + v3(a.cos() * rd, 9.0 * f, -a.sin() * rd)
        })
        .collect();
    entab(
        &mut m,
        &ring,
        true,
        &Entab {
            architrave: 0.6 * f,
            frieze: 0.8 * f,
            cornice: 1.6 * f,
            projection: 1.5 * f,
            d: 2.0 * f,
            back: 0.9,
            dentils: true,
            brackets: 0.0,
            crown: Crown::Plain,
            cast: 3.4,
        },
    );
    let pan = m.shape(field(3.0 * f, 4.6 * f, 0.10), STAFF);
    for i in 0..16 {
        let a = PI / 8.0 * f64::from(i);
        m.stand(
            pan,
            c + v3(a.sin() * rd * 0.999, 5.8 * f, a.cos() * rd * 0.999),
            a,
        );
    }
    for i in 0..5 {
        let q = |i: i32| FRAC_PI_2 * 0.90 * f64::from(i) / 5.0;
        let mut p: Vec<DVec2> = (0..=4)
            .map(|k| {
                let a = q(i) + (q(i + 1) - q(i)) * f64::from(k) / 4.0;
                v2((rd - 0.3 * f) * a.cos(), 12.0 * f + 16.5 * f * a.sin())
            })
            .collect();
        let mut o: Vec<DVec2> = p
            .iter()
            .map(|p| v2((p.x - 0.12).max(0.02), p.y - 0.15))
            .collect();
        o.reverse();
        p.extend(o);
        m.tint = 1.0;
        drum(&mut m, c, &p, 3.0, STAFF);
        m.tint = tone::WALL;
    }
    let lan: Vec<DVec2> = [
        (0.0, 28.0),
        (4.0, 28.0),
        (4.0, 29.6),
        (3.0, 30.0),
        (2.4, 30.2),
        (2.4, 36.0),
        (3.3, 36.6),
        (3.3, 37.4),
        (2.7, 37.6),
        (2.2, 39.4),
        (1.0, 41.0),
        (0.5, 41.6),
        (0.7, 42.6),
        (0.0, 44.4),
    ]
    .iter()
    .map(|&(x, y)| v2(x * f, y * f))
    .collect();
    m.once(shifted(turned(&lan, 24), c), STAFF);
    for i in 0..8 {
        let a = PI / 4.0 * f64::from(i);
        m.once(
            moved(
                soft_box(
                    v3(-0.45 * f, 30.0 * f, 2.2 * f),
                    v3(0.45 * f, 36.4 * f, 3.0 * f),
                    0.01,
                ),
                bevy_math::DMat3::from_rotation_y(a),
                c,
            ),
            STAFF,
        );
    }
    m
}

/// Builds Machinery Hall.
pub fn machinery_hall(s: &MachinerySpec) -> Result<BuildingModel, ClassicalError> {
    s.check()?;
    let f = s.cornice / 62.5;
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let (hx, hz) = (s.length * 0.5, s.width * 0.5);
    let back = 3.0 * f;
    let gate = mechanic_arts(s, true);
    let mut gates = Vec::new();
    for (k, (l, n)) in [(s.length, s.bays[0]), (s.width, s.bays[1])]
        .into_iter()
        .enumerate()
    {
        let len = (l - s.centre) * 0.5 - s.corner;
        let part = loggia(s, len / f64::from(n), n);
        let h = if k == 0 { hz } else { hx } - back;
        let mut at = Vec::new();
        for i in 0..2 {
            let yaw = FRAC_PI_2 * k as f64 + PI * f64::from(i);
            let t = bevy_math::DMat3::from_rotation_y(yaw);
            at.push((t * v3(s.centre * 0.5, 0.0, h), yaw));
            at.push((t * v3(-s.centre * 0.5 - len, 0.0, h), yaw));
            gates.push((t * v3(0.0, 0.0, h), yaw));
        }
        repeat(&mut m, &part, &at);
    }
    // towers stood on the north and on the east front only (local +Z and -X)
    let plain = mechanic_arts(s, false);
    repeat(&mut m, &gate, &[gates[0], gates[3]]);
    repeat(&mut m, &plain, &[gates[1], gates[2]]);
    let c = domed_corner(s);
    let (cx, cz) = (hx - s.corner * 0.5, hz - s.corner * 0.5);
    repeat(
        &mut m,
        &c,
        &[
            (v3(cx, 0.0, cz), 0.0),
            (v3(-cx, 0.0, cz), 0.0),
            (v3(cx, 0.0, -cz), 0.0),
            (v3(-cx, 0.0, -cz), 0.0),
        ],
    );
    // ---- all that was plaster on a frame: here are the frame and the hall ----
    hang_staff(&mut m);
    machines(&mut m, s);
    let mut w = Works::new(&mut m);
    let (k, hw) = (s.wall / 100.0, s.centre * 0.5);
    for (i, &(at, yaw)) in gates.iter().enumerate() {
        let x = [
            -hw + 0.9,
            -41.0 * k,
            -14.0 * k,
            14.0 * k,
            41.0 * k,
            hw - 0.9,
        ];
        let z = [-19.4 * k + 0.6, -5.0 * k - 0.75];
        let y = [0.0, 22.0 * k, 44.0 * k, 72.0 * k, s.wall - 0.45];
        w.cage(at, yaw, &x, &z, &y, 0.34);
        if i == 0 || i == 3 {
            // the posts of a tower go down through the wall to the ground
            let h = (s.towers - s.wall) / 96.0;
            let q = 10.4 * h;
            for e in [-1.0, 1.0] {
                let mid = at
                    + bevy_math::DMat3::from_rotation_y(yaw)
                        * v3(e * 54.0 * k, 0.0, 8.0 * k - 15.6 * k);
                w.cage(
                    mid,
                    yaw,
                    &[-q, q],
                    &[-q, q],
                    &[
                        y[0],
                        y[1],
                        y[2],
                        y[3],
                        y[4],
                        s.wall + 30.0 * h,
                        s.wall + 47.0 * h,
                    ],
                    0.34,
                );
            }
        }
    }
    let (q, g) = (s.corner * 0.5 - 1.2, s.cornice / 62.5);
    let a = 10.5 * s.corner / 50.0;
    for (x, z) in [(cx, cz), (-cx, cz), (cx, -cz), (-cx, -cz)] {
        w.cage(
            v3(x, 0.0, z),
            0.0,
            &[-q, -a, a, q],
            &[-q, -a, a, q],
            &[0.0, 22.5 * g, 40.0 * g, s.cornice - 0.12],
            0.30,
        );
        w.cage(
            v3(x, 0.0, z),
            0.0,
            &[-a, a],
            &[-a, a],
            &[
                0.0,
                22.5 * g,
                40.0 * g,
                s.cornice - 0.12,
                s.cornice + 9.0 * g,
            ],
            0.24,
        );
    }
    m.bears = false;
    let gallery = m.storeys.get(1).map_or(0.0, |s| s.elevation);
    let high: Vec<bool> = m.boxes().iter().map(|b| b.center.y > gallery).collect();
    for (p, h) in m.pieces.iter_mut().zip(high) {
        p.storey = u16::from(h);
    }
    seal(&mut m);
    m.tint = tone::WALL;
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn court_halls_have_their_published_measures() {
        let s = ManufacturesSpec::default();
        let m = manufactures_building(&s).unwrap();
        println!(
            "{} pieces, {} shapes, {} triangles",
            m.pieces.len(),
            m.shapes.len(),
            m.triangles(0)
        );
        assert!(m.pieces.len() <= crate::demolish::MOST);
        crate::demolish::demolishable(&m).unwrap();
        let near = |a: f64, b: f64| (a / b - 1.0).abs() < 0.03;
        let (lo, hi) = m.bounds().unwrap();
        assert!(
            near((hi.x - lo.x) / FT, 787.0 + 30.0),
            "{}",
            (hi.x - lo.x) / FT
        );
        assert!(
            near((hi.z - lo.z) / FT, 1687.0 + 30.0),
            "{}",
            (hi.z - lo.z) / FT
        );
        assert_no_loose_pieces("manufactures", &m, 0.0);
        assert_eq!(m, manufactures_building(&s).unwrap());
        let s = MachinerySpec::default();
        let m = machinery_hall(&s).unwrap();
        println!(
            "{} pieces, {} shapes, {} triangles",
            m.pieces.len(),
            m.shapes.len(),
            m.triangles(0)
        );
        assert!(m.pieces.len() <= crate::demolish::MOST);
        crate::demolish::demolishable(&m).unwrap();
        let (_, hi) = m.bounds().unwrap();
        assert!(near(hi.y / FT, 203.0), "{}", hi.y / FT);
        assert_no_loose_pieces("machinery", &m, 0.0);
        assert_eq!(m, machinery_hall(&s).unwrap());
    }

    #[test]
    fn court_halls_change_size() {
        let s = ManufacturesSpec::default();
        let t = MachinerySpec::default();
        for k in [0.6, 1.4] {
            let a = ManufacturesSpec {
                width: s.width * k,
                depth: s.depth * k,
                centre: s.centre * k,
                corner: s.corner * k,
                cornice: s.cornice * k,
                arch: s.arch.map(|v| v * k),
                attic: s.attic * k,
                roof: s.roof * k,
                ..s
            };
            manufactures_building(&a).unwrap();
            let b = MachinerySpec {
                length: t.length * k,
                width: t.width * k,
                corner: t.corner * k,
                centre: t.centre * k,
                cornice: t.cornice * k,
                wall: t.wall * k,
                towers: t.towers * k,
                roof: t.roof * k,
                ..t
            };
            machinery_hall(&b).unwrap();
        }
        assert!(manufactures_building(&ManufacturesSpec { width: 3.0, ..s }).is_err());
        assert!(machinery_hall(&MachinerySpec { bays: [0, 9], ..t }).is_err());
    }
}
