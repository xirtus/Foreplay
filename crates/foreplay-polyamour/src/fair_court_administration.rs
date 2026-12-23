// SPDX-License-Identifier: MPL-2.0
//! The Administration Building of 1893 with its gilded dome
//! (`foreplay-polyamour::fair_court_administration`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Richard Morris Hunt. What was published ("Picturesque Chicago and Guide to the World's Fair",
//! 1893, as given by chicagology.com; H. H. Bancroft, "The Book of the Fair"): 260 ft square, four
//! pavilions 84 ft square at the corners; first storey in the Doric order about 65 ft high; second
//! storey 175 ft square with an open Ionic colonnade 20 ft wide and 40 ft high, columns 4 ft
//! thick; octagonal base of the dome 30 ft high; the dome 275 ft to its top, 120 ft inside.
//!
//! ESTIMATES, scaled by the 260 ft from "Looking West from Peristyle, Court of Honor" with the
//! distance of each storey behind the front taken into account: windows and piers of the
//! pavilions, depth of the recesses, the great doors, the cross-shaped plan of the second storey,
//! the eight columns 11 ft apart, small domes, round windows, and the outline of the great dome,
//! which follows an ellipse through four measured widths (134 ft across at its foot).
//!
//! Left out, as they were figures: Bitter's groups of the elements at the doors and on the roofs,
//! and the winged groups at the foot of the dome. All four sides are alike; the front is +Z, the
//! ground Y = 0, the middle at the origin.

use crate::building_model::{BuildingModel, Stuff};
use crate::building_pieces::PieceMesh;
use crate::building_trim::{join, shifted, soft_box};
use crate::classical::*;
use crate::classical_column::{ball, stand_column};
use crate::classical_run::Run;
use crate::classical_wall::flight;
use crate::fair_administration_frame::{frame, rotunda};
use crate::fair_court_agriculture::drum;
use crate::fair_court_kit::*;
use crate::fair_frame::hang_staff;
use crate::fair_pieces::seal;
use crate::roman_arch::outward;
use bevy_math::{DMat3, DVec2, DVec3};
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};

/// Measures of the Administration Building in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdministrationSpec {
    pub side: f64,
    pub pavilion: f64,
    /// Top of the first cornice and of the wall on it.
    pub first: f64,
    pub parapet: f64,
    /// Second storey: side, foot and height of the columns, top of the cornice.
    pub second: f64,
    pub column_foot: f64,
    pub column: f64,
    pub diameter: f64,
    pub second_top: f64,
    /// Top of the octagonal base.
    pub drum_top: f64,
    /// The dome across its flat sides at the foot.
    pub dome_width: f64,
    pub top: f64,
}

impl Default for AdministrationSpec {
    fn default() -> Self {
        Self {
            side: 260.0 * FT,
            pavilion: 84.0 * FT,
            first: 63.0 * FT,
            parapet: 74.0 * FT,
            second: 175.0 * FT,
            column_foot: 81.0 * FT,
            column: 40.0 * FT,
            diameter: 4.0 * FT,
            second_top: 131.0 * FT,
            drum_top: 176.0 * FT,
            dome_width: 134.0 * FT,
            top: 275.0 * FT,
        }
    }
}

impl AdministrationSpec {
    pub fn check(&self) -> Result<(), ClassicalError> {
        check_size("the side", self.side, 25.0, 250.0)?;
        check_size(
            "the pavilions",
            self.pavilion,
            self.side * 0.2,
            self.side * 0.4,
        )?;
        check_size(
            "the first storey",
            self.first,
            self.side * 0.12,
            self.side * 0.5,
        )?;
        check_size(
            "its wall",
            self.parapet - self.first,
            self.first * 0.05,
            self.first * 0.5,
        )?;
        check_size(
            "the second storey",
            self.second,
            self.side * 0.5,
            self.side * 0.8,
        )?;
        check_size(
            "the foot of the columns",
            self.column_foot - self.parapet,
            0.2,
            10.0,
        )?;
        check_size("the diameter", self.diameter, 0.3, 4.0)?;
        check_size(
            "the column",
            self.column,
            self.diameter * 7.0,
            self.diameter * 12.0,
        )?;
        check_size(
            "the entablature",
            self.second_top - self.column_foot - self.column,
            self.column * 0.1,
            self.column * 0.5,
        )?;
        check_size(
            "the drum",
            self.drum_top - self.second_top,
            self.column * 0.4,
            self.column * 3.0,
        )?;
        check_size(
            "the dome",
            self.dome_width,
            self.second * 0.4,
            self.second * 0.9,
        )?;
        check_size(
            "the top",
            self.top - self.drum_top,
            self.dome_width * 0.4,
            self.dome_width * 1.5,
        )
    }
    fn f(&self) -> f64 {
        self.side / 260.0
    }
}

/// Wall of long courses with open joints.
fn rusticated(m: &mut BuildingModel, x: [f64; 2], y: [f64; 2], z: f64, f: f64) {
    sheets(m, x, y, z, 0.55, &[], v2(5.2 * f, 2.35 * f), 0.045);
}

/// One pavilion front, middle at X = 0.
fn pavilion(m: &mut BuildingModel, s: &AdministrationSpec, z: f64) {
    let f = s.f();
    let h = s.pavilion * 0.5;
    let beam = s.first - 9.0 * f;
    let base = 15.0 * f;
    let pier = 11.5 * f;
    m.bears = true;
    for e in [-1.0f64, 1.0] {
        rusticated(
            m,
            [(e * h).min(e * (h - pier)), (e * h).max(e * (h - pier))],
            [base, beam],
            z,
            f,
        );
    }
    // basement: a door between two small windows under each great window
    let (inn, zi) = (h - pier, z - 0.28);
    let axes = [-14.5 * f, 14.5 * f];
    let mut holes = Vec::new();
    for x in axes {
        for (dx, w, y0, y1) in [
            (-7.2 * f, 3.4 * f, 6.2 * f, 11.4 * f),
            (0.0, 5.4 * f, 0.3, 11.4 * f),
            (7.2 * f, 3.4 * f, 6.2 * f, 11.4 * f),
        ] {
            holes.push([x + dx - w * 0.5, x + dx + w * 0.5, y0, y1]);
        }
    }
    sheets(
        m,
        [-h, h],
        [0.0, base - 1.4 * f],
        z + 0.22,
        0.75,
        &holes,
        v2(5.2 * f, 2.7 * f),
        0.035,
    );
    for o in &holes {
        let (w, hh) = (o[1] - o[0], o[3] - o[2]);
        sash(
            m,
            v3((o[0] + o[1]) * 0.5, o[2], z - 0.25),
            w,
            hh,
            [2, 3],
            0.06,
            false,
        );
    }
    m.bears = false;
    let k = 1.4 * f;
    let belt = [
        v2(0.22, 0.0),
        v2(0.27, k * 0.08),
        v2(0.27, k * 0.42),
        v2(0.36, k * 0.55),
        v2(0.40, k * 0.62),
        v2(0.40, k * 0.86),
        v2(0.30, k),
        v2(0.0, k),
    ];
    rail(
        m,
        &[v3(-h, base - k, z), v3(h, base - k, z)],
        false,
        &solid(&belt, 0.5),
        3.6,
    );
    let foot = [
        v2(0.36, 0.0),
        v2(0.36, 0.55),
        v2(0.30, 0.66),
        v2(0.22, 0.75),
    ];
    for e in [-1.0f64, 1.0] {
        let (a, b) = ((e * h).min(e * (inn + 0.5)), (e * h).max(e * (inn + 0.5)));
        rail(
            m,
            &[v3(a, 0.0, z), v3(b, 0.0, z)],
            false,
            &solid(&foot, 0.0),
            3.0,
        );
    }
    // two tall arched windows between Doric pilasters
    m.bears = true;
    let (r, spring) = (9.0 * f, 43.0 * f);
    let split = [-inn, 0.0, inn];
    for (i, x) in axes.into_iter().enumerate() {
        arch_wall(
            m,
            [split[i], split[i + 1]],
            [base, beam],
            zi,
            0.5,
            x,
            spring,
            r,
            1.9 * f,
            19,
        );
        let hh = spring + r - base - 0.5;
        sash(
            m,
            v3(x, base + 0.5, zi - 0.34),
            2.0 * r,
            hh,
            [6, 9],
            0.085,
            true,
        );
        // transoms that part the window in three
        for y in [base + 11.0 * f, spring - 3.0 * f] {
            m.once(
                soft_box(
                    v3(x - r, y, zi - 0.45),
                    v3(x + r, y + 1.9 * f, zi - 0.12),
                    0.02,
                ),
                STAFF,
            );
        }
        m.block(
            v3(x - r - 0.05, base, zi - 0.75),
            v3(x + r + 0.05, base + 0.4, zi - 0.40),
            0.0,
            STAFF,
        );
        let imp = [
            v2(0.0, 0.0),
            v2(0.08, 0.05),
            v2(0.08, 0.32),
            v2(0.17, 0.42),
            v2(0.17, 0.52),
        ];
        m.bears = false;
        for (a, b) in [(split[i], x - r), (x + r, split[i + 1])] {
            rail(
                m,
                &[v3(a, spring - 0.52, zi), v3(b, spring - 0.52, zi)],
                false,
                &solid(&imp, 0.02),
                3.0,
            );
        }
        m.tint = tone::CARVED;
        let c = cartouche(m, 2.6 * f, 3.6 * f);
        m.stand(c, v3(x, spring + r + 1.3 * f, zi + 0.1), 0.0);
        m.tint = tone::WALL;
        m.bears = true;
    }
    let p = staff_pilaster(m, Order::Doric, 4.6 * f, 1.6 * f, beam - base, 0, 0.0);
    for x in [-inn + 2.6 * f, 0.0, inn - 2.6 * f] {
        stand_column(m, &p, v3(x, base, zi), 0.0, DVec3::ONE);
    }
}

/// Recessed middle of a side with the great door, wall plane `z`, the bay with the columns on
/// `zc`.
fn portal(m: &mut BuildingModel, s: &AdministrationSpec, z: f64, zc: f64) {
    let f = s.f();
    let half = s.side * 0.5 - s.pavilion;
    let beam = s.first - 9.0 * f;
    let base = 15.0 * f;
    let (r, spring) = (18.4 * f, 31.5 * f);
    let hb = 31.0 * f;
    m.bears = true;
    for e in [-1.0f64, 1.0] {
        rusticated(
            m,
            [(e * hb).min(e * half), (e * hb).max(e * half)],
            [0.0, beam],
            z,
            f,
        );
        // pedestal of the group, empty
        m.once(
            shifted(
                pedestal(8.6 * f, 15.0 * f, 8.0 * f),
                v3(e * 38.6 * f, 0.0, z + 4.2 * f),
            ),
            STAFF,
        );
        // column before a pilaster on a high pedestal
        let x = e * 27.0 * f;
        let d = 5.2 * f;
        m.once(
            shifted(pedestal(8.0 * f, base, 8.0 * f), v3(x, 0.0, zc + 2.6 * f)),
            STAFF,
        );
        let c = staff_column(
            m,
            &Shaft {
                order: Order::Doric,
                d,
                height: beam - base,
                filled: 0.0,
                flutes: 0,
            },
        );
        set_column(m, &c, v3(x, base, zc + 2.6 * f), 0.0);
        // side of the bay
        m.once(
            soft_box(
                v3((e * hb).min(e * (hb - 0.6)), 0.0, z - 0.3),
                v3((e * hb).max(e * (hb - 0.6)), beam, zc - 0.5),
                0.0,
            ),
            STAFF,
        );
    }
    let zf = zc;
    arch_wall(
        m,
        [-hb, hb],
        [0.0, beam],
        zf,
        0.5,
        0.0,
        spring,
        r,
        3.4 * f,
        25,
    );
    m.bears = false;
    let imp = [
        v2(0.0, 0.0),
        v2(0.08, 0.05),
        v2(0.08, 0.45),
        v2(0.22, 0.60),
        v2(0.24, 0.78),
        v2(0.30, 0.80),
        v2(0.30, 0.90),
    ];
    for (a, b) in [(-hb, -r), (r, hb)] {
        rail(
            m,
            &[v3(a, spring - 0.9, zf), v3(b, spring - 0.9, zf)],
            false,
            &solid(&imp, 0.02),
            3.0,
        );
    }
    m.tint = tone::CARVED;
    let c = cartouche(m, 5.0 * f, 6.4 * f);
    m.stand(c, v3(0.0, spring + r + 1.5 * f, zf + 0.12), 0.0);
    let g = garland(m, 8.0 * f, 2.0 * f);
    for e in [-1.0, 1.0] {
        m.stand(g, v3(e * 20.0 * f, spring + r - 2.0 * f, zf), 0.0);
    }
    m.tint = tone::INNER;
    // deep reveal, then the glazed screen with its doors
    let deep = 3.2;
    let at = |u: f64, v: f64, d: f64| {
        let a = PI * (1.0 - u);
        v3(
            (r + d) * a.cos(),
            spring + (r + d) * a.sin(),
            zf - 0.5 - deep * (1.0 - v),
        )
    };
    m.bears = true;
    crate::roman_arch::vault_web(
        m,
        &at,
        [13, 2],
        0.3,
        Some(crate::roman_arch::Coffer {
            steps: 2,
            rib: 0.16,
            deep: 0.2,
            lean: 0.0,
        }),
        3,
        false,
        STAFF,
    );
    for e in [-1.0f64, 1.0] {
        m.once(
            soft_box(
                v3((e * r).min(e * (r + 0.4)), 0.0, zf - 0.5 - deep),
                v3((e * r).max(e * (r + 0.4)), spring, zf - 0.5),
                0.0,
            ),
            STAFF,
        );
    }
    let zg = zf - 0.6 - deep;
    sash(
        m,
        v3(0.0, spring + 0.9, zg),
        2.0 * r,
        r - 0.9 + 0.001,
        [9, 4],
        0.11,
        false,
    );
    m.pieces.truncate(m.pieces.len() - 2);
    sash(
        m,
        v3(0.0, 0.0, zg),
        2.0 * r,
        spring + r,
        [9, 12],
        0.11,
        true,
    );
    m.once(
        soft_box(
            v3(-r, spring - 1.6 * f, zg - 0.1),
            v3(r, spring + 1.0 * f, zg + 0.45),
            0.03,
        ),
        STAFF,
    );
    for x in [-r * 0.36, r * 0.36] {
        m.once(
            soft_box(
                v3(x - 0.9 * f, 0.0, zg - 0.05),
                v3(x + 0.9 * f, spring - 1.5 * f, zg + 0.40),
                0.03,
            ),
            STAFF,
        );
    }
    m.tint = tone::WALL;
}

/// Wall on the first cornice from `x` on the plane `z`.
fn parapet(m: &mut BuildingModel, x: [f64; 2], y: [f64; 2], z: f64, fields: u32, f: f64) {
    let h = y[1] - y[0];
    m.bears = true;
    sheets(
        m,
        x,
        [y[0], y[1] - 0.12 * h],
        z,
        0.4,
        &[],
        v2(2.8, 1.5),
        0.004,
    );
    m.bears = false;
    let base = [
        v2(0.18, 0.0),
        v2(0.18, h * 0.14),
        v2(0.08, h * 0.20),
        v2(0.0, h * 0.22),
    ];
    rail(
        m,
        &[v3(x[0], y[0], z), v3(x[1], y[0], z)],
        false,
        &solid(&base, 0.02),
        3.2,
    );
    let w = (x[1] - x[0]) / f64::from(fields.max(1));
    let q = m.shape(field(w - 3.0 * f, h * 0.46, 0.14), STAFF);
    m.tint = tone::CARVED;
    let n = (w / (7.5 * f)).floor().max(1.0);
    let g = garland(m, (w - 4.4 * f) / n * 0.86, h * 0.20);
    m.tint = tone::WALL;
    for i in 0..fields {
        let c = x[0] + w * (f64::from(i) + 0.5);
        m.stand(q, v3(c, y[0] + h * 0.54, z), 0.0);
        m.tint = tone::CARVED;
        for k in 0..n as usize {
            m.stand(
                g,
                v3(
                    c + (w - 4.4 * f) * ((k as f64 + 0.5) / n - 0.5),
                    y[0] + h * 0.63,
                    z,
                ),
                0.0,
            );
        }
        m.tint = tone::WALL;
    }
}

/// Side of the second storey: a projecting colonnade and the set-back corner beside it.
fn colonnade(m: &mut BuildingModel, s: &AdministrationSpec) {
    let f = s.f();
    let z = s.second * 0.5;
    let hb = 53.5 * f;
    let zc = z - 13.5 * f;
    let (foot, head) = (s.column_foot, s.column_foot + s.column);
    m.bears = true;
    // plinth
    let y0 = s.parapet - 3.0 * f;
    for (a, b, zz) in [(-hb - 1.0 * f, hb + 1.0 * f, z + 1.0 * f)] {
        sheets(m, [a, b], [y0, foot], zz, 0.6, &[], v2(3.0, 1.2), 0.012);
    }
    let col = staff_column(
        m,
        &Shaft {
            order: Order::Ionic,
            d: s.diameter,
            height: s.column,
            filled: 0.0,
            flutes: 24,
        },
    );
    let n = 8;
    let step = 11.0 * f;
    for i in 0..n {
        set_column(
            m,
            &col,
            v3((f64::from(i) - 3.5) * step, foot, z - s.diameter * 0.5),
            0.0,
        );
    }
    // end piers of the colonnade with corner pilasters
    let p = staff_pilaster(
        m,
        Order::Ionic,
        s.diameter,
        0.10 * s.diameter,
        s.column,
        0,
        0.0,
    );
    for e in [-1.0f64, 1.0] {
        let (a, b) = (
            (e * hb).min(e * (hb - 8.6 * f)),
            (e * hb).max(e * (hb - 8.6 * f)),
        );
        let n = 5;
        for k in 0..n {
            let y = |k: i32| foot + s.column * f64::from(k) / f64::from(n);
            let (za, zz, t) = (z - 10.5 * f, z - 0.12, 0.12);
            for (p, q) in [
                (v3(a, 0.0, zz - t), v3(b, 0.0, zz)),
                (v3(a, 0.0, za), v3(b, 0.0, za + t)),
                (v3(a, 0.0, za + t), v3(a + t, 0.0, zz - t)),
                (v3(b - t, 0.0, za + t), v3(b, 0.0, zz - t)),
            ] {
                tiles(
                    m,
                    p + DVec3::Y * y(k),
                    q + DVec3::Y * y(k + 1),
                    v3(3.0, 3.0, 3.4),
                    STAFF,
                );
            }
        }
        for x in [hb - 6.4 * f, hb - 2.2 * f] {
            stand_column(m, &p, v3(e * x, foot, z - 0.12), 0.0, DVec3::ONE);
        }
        // corner: one free column and a pier, dark between
        let xe = zc;
        if e > 0.0 {
            shell_box(
                m,
                v3(xe - 6.0 * f, foot, zc - 6.0 * f),
                v3(xe, head, zc - 0.05),
                0.12,
                STAFF,
            );
        }
        set_column(
            m,
            &col,
            v3(e * (hb + 5.2 * f), foot, zc - s.diameter * 0.5),
            0.0,
        );
        let (a, b) = ((e * hb).min(e * xe), (e * hb).max(e * xe));
        tiles(
            m,
            v3(a, foot - 0.15, zc - 6.0 * f),
            v3(b, foot, zc + 1.0 * f),
            v3(2.6, 1.0, 2.6),
            STAFF,
        );
        tiles(
            m,
            v3(a, y0, zc + 1.0 * f - 0.15),
            v3(b, foot - 0.15, zc + 1.0 * f),
            v3(2.6, 1.6, 1.0),
            STAFF,
        );
        // floor, ceiling and back walls of the open corner
        if e > 0.0 {
            let (p, q) = (hb - 0.3, zc - 6.0 * f);
            tiles(
                m,
                v3(p, foot - 0.10, p),
                v3(q, foot, q),
                v3(2.4, 1.0, 2.4),
                STAFF,
            );
            tiles(
                m,
                v3(p, head + 0.9 * f, p),
                v3(xe - 0.4, head + 0.9 * f + 0.08, xe - 0.4),
                v3(2.4, 1.0, 2.4),
                STAFF,
            );
            let zb = z - 20.0 * f;
            tiles(
                m,
                v3(p, foot, p),
                v3(p + 0.12, head + 0.9 * f, zb),
                v3(1.0, 1.6, 2.6),
                STAFF,
            );
            tiles(
                m,
                v3(p + 0.12, foot, p),
                v3(zb, head + 0.9 * f, p + 0.12),
                v3(2.6, 1.6, 1.0),
                STAFF,
            );
        }
    }
    // wall of the rotunda behind with doors onto the walk
    let zb = z - 20.0 * f;
    let mut holes = Vec::new();
    for i in 0..n - 1 {
        let x = (f64::from(i) - 3.0) * step;
        holes.push([x - 3.4 * f, x + 3.4 * f, foot, foot + 25.0 * f]);
    }
    m.tint = tone::DEEP;
    sheets(
        m,
        [-hb, hb],
        [foot, head],
        zb,
        0.4,
        &holes,
        v2(3.0, 1.6),
        0.004,
    );
    for h in &holes {
        sash(
            m,
            v3((h[0] + h[1]) * 0.5, h[2], zb - 0.25),
            h[1] - h[0],
            h[3] - h[2],
            [4, 8],
            0.06,
            false,
        );
        m.once(
            shifted(
                crate::classical_wall::surround(h[1] - h[0], h[3] - h[2], 0.3),
                v3((h[0] + h[1]) * 0.5, foot, zb),
            ),
            STAFF,
        );
    }
    // floor and ceiling of the walk
    tiles(
        m,
        v3(-hb, foot - 0.10, zb - 0.4),
        v3(hb, foot - 0.002, z - 0.2),
        v3(2.7, 1.0, 2.5),
        STAFF,
    );
    tiles(
        m,
        v3(-hb + 0.4, head + 0.9 * f, zb - 0.4),
        v3(hb - 0.4, head + 0.9 * f + 0.08, z - 1.2),
        v3(2.7, 1.0, 2.5),
        STAFF,
    );
    m.bears = false;
    for i in 0..n - 1 {
        let q = moved(
            field(step - 2.2 * f, 12.0 * f, 0.3),
            DMat3::from_rotation_x(FRAC_PI_2),
            DVec3::ZERO,
        );
        m.once(
            shifted(
                q,
                v3((f64::from(i) - 3.0) * step, head + 0.9 * f, z - 11.0 * f),
            ),
            STAFF,
        );
    }
    m.tint = tone::WALL;
}

pub(crate) fn octagon(r: f64, y: f64) -> Vec<DVec3> {
    // r is measured to the flat sides, one of which looks along +Z; the way runs so that +Z is out
    let c = r / FRAC_PI_4.mul_add(0.5, 0.0).cos();
    (0..8)
        .map(|i| {
            let a = -FRAC_PI_4 * 0.5 + FRAC_PI_4 * f64::from(i);
            v3(c * a.sin(), y, c * a.cos())
        })
        .collect()
}

/// Places for the ribs of the great dome, as (distance of the flat side, height): under the skin
/// and on the inner edge of the rib, from the foot to the crown.
pub(crate) fn swell_line(s: &AdministrationSpec) -> Vec<[DVec2; 2]> {
    let (rd, foot) = (s.dome_width * 0.5, s.drum_top + 7.0 * s.f());
    let b = (s.top - s.drum_top) * 0.815;
    let last = ((s.drum_top + (s.top - s.drum_top) * 0.855 - foot) / b).asin();
    let n = 8;
    (0..=n)
        .map(|i| {
            let a = last * f64::from(i) / f64::from(n);
            let (p, d) = (
                v2(rd * a.cos(), foot + b * a.sin()),
                v2(a.cos() / rd, a.sin() / b).normalize(),
            );
            [p - d * 0.55, p - d * 1.5]
        })
        .collect()
}

fn great_dome(m: &mut BuildingModel, s: &AdministrationSpec) {
    let f = s.f();
    let (y0, y1) = (s.second_top, s.drum_top);
    let r = s.dome_width * 0.5 - 1.0 * f;
    let t = (FRAC_PI_4 * 0.5).tan();
    // octagonal base with three round windows on each side
    let mut side = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let w = r * t;
    let yw = y1 - 13.5 * f;
    let ro = 2.5 * f;
    let holes: Vec<[f64; 4]> = [-1.0, 0.0, 1.0]
        .iter()
        .map(|k| {
            let x = k * w * 0.62;
            [x - ro * 1.5, x + ro * 1.5, yw - ro * 1.5, yw + ro * 1.5]
        })
        .collect();
    sheets(
        &mut side,
        [-w, w],
        [y0 - 0.5, y1 - 6.0 * f],
        r,
        0.5,
        &holes,
        v2(3.2, 1.7),
        0.004,
    );
    let n = 28;
    let round = |r: f64, z: f64| -> Vec<DVec3> {
        (0..n)
            .map(|i| {
                let a = TAU * f64::from(i) / f64::from(n);
                v3(a.cos() * r, a.sin() * r, z)
            })
            .collect()
    };
    let square = |h: f64, z: f64| -> Vec<DVec3> {
        (0..n)
            .map(|i| {
                let a = TAU * f64::from(i) / f64::from(n);
                let k = h / a.cos().abs().max(a.sin().abs());
                v3(a.cos() * k, a.sin() * k, z)
            })
            .collect()
    };
    let plate = outward(skin(
        &[
            square(ro * 1.5, -0.4),
            square(ro * 1.5, 0.0),
            round(ro * 1.22, 0.0),
            round(ro * 1.22, 0.14),
            round(ro * 1.10, 0.16),
            round(ro * 1.04, 0.05),
            round(ro, 0.0),
            round(ro, -0.4),
        ],
        true,
    ));
    let plate = side.shape(plate, STAFF);
    let pane = side.shape(
        moved(
            turned(
                &[
                    v2(0.0, -0.01),
                    v2(ro * 1.02, -0.01),
                    v2(ro * 1.02, 0.01),
                    v2(0.0, 0.01),
                ],
                24,
            ),
            DMat3::from_rotation_x(FRAC_PI_2),
            DVec3::ZERO,
        ),
        Stuff::Glass,
    );
    for h in &holes {
        let c = v3((h[0] + h[1]) * 0.5, yw, r);
        side.stand(plate, c, 0.0);
        side.stand(pane, c - DVec3::Z * 0.3, 0.0);
    }
    side.bears = false;
    for (yy, hh) in [(y0 + 9.0 * f, 0.5), (yw - 6.6 * f, 0.4)] {
        let p = [
            v2(0.0, 0.0),
            v2(0.10, 0.04),
            v2(0.12, hh * 0.6),
            v2(0.04, hh),
        ];
        rail(
            &mut side,
            &[v3(-w - 0.02, yy, r), v3(w + 0.02, yy, r)],
            false,
            &solid(&p, 0.02),
            3.4,
        );
    }
    let strip = side.shape(
        soft_box(
            v3(-1.1 * f, 0.0, -0.02),
            v3(1.1 * f, y1 - 6.0 * f - yw + 6.0 * f, 0.16),
            0.006,
        ),
        STAFF,
    );
    for x in [-w * 0.93, -w * 0.31, w * 0.31, w * 0.93] {
        side.stand(strip, v3(x, yw - 6.2 * f, r), 0.0);
    }
    let turns: Vec<(DVec3, f64)> = (0..8)
        .map(|i| (DVec3::ZERO, FRAC_PI_4 * f64::from(i)))
        .collect();
    repeat(m, &side, &turns);
    let eh = 6.0 * f;
    let e = Entab {
        architrave: eh * 0.18,
        frieze: eh * 0.30,
        cornice: eh * 0.52,
        projection: eh * 0.55,
        d: 1.0,
        back: 0.6,
        dentils: true,
        brackets: 0.0,
        crown: Crown::Plain,
        cast: 3.4,
    };
    entab(m, &octagon(r, y1 - eh), true, &e);
    // ---- the gilded shell ----
    let foot = y1 + 7.0 * f;
    let g = Stuff::Gilt;
    let gilt = |m: &mut BuildingModel, pts: &[DVec3], p: &[DVec2], size: f64| {
        let run = Run::new(pts.to_vec(), true);
        for (a, b) in run.stones(size, &[]) {
            m.once(
                run_profile(p, &run.frames(a + JOINT * 0.5, b - JOINT * 0.5), false),
                g,
            );
        }
    };
    let rd = s.dome_width * 0.5;
    m.bears = true;
    m.tint = 1.0;
    // foot moulding, dark band with festoons, beaded cap
    gilt(
        m,
        &octagon(rd, y1),
        &[
            v2(-0.9, 0.0),
            v2(0.30, 0.0),
            v2(0.34, 0.12),
            v2(0.34, 0.40),
            v2(0.22, 0.52),
            v2(0.10, 0.62),
            v2(-0.9, 0.62),
        ],
        3.4,
    );
    m.tint = 0.0;
    gilt(
        m,
        &octagon(rd, y1),
        &[
            v2(-0.9, 0.62),
            v2(0.0, 0.62),
            v2(0.0, 5.6 * f),
            v2(-0.9, 5.6 * f),
        ],
        3.4,
    );
    m.tint = 1.0;
    gilt(
        m,
        &octagon(rd, y1),
        &[
            v2(-0.9, 5.6 * f),
            v2(0.06, 5.6 * f),
            v2(0.22, 5.9 * f),
            v2(0.26, 6.5 * f),
            v2(0.12, 7.0 * f),
            v2(-0.9, 7.0 * f),
        ],
        3.4,
    );
    m.bears = false;
    let half = rd * t;
    let fest = garland(m, half * 0.25, 2.3 * f);
    m.shapes[fest as usize].stuff = g;
    let knob = m.shape_lods(
        crate::classical_column::lods(
            ball(DVec3::ZERO, DVec3::splat(0.85 * f), 14),
            ball(DVec3::ZERO, DVec3::splat(0.85 * f), 7),
            ball(DVec3::ZERO, DVec3::splat(0.85 * f), 4),
            [40.0, 10.0],
        ),
        g,
    );
    for i in 0..8 {
        let a = FRAC_PI_4 * f64::from(i);
        let q = DMat3::from_rotation_y(a);
        for k in 0..7 {
            let x = half * (f64::from(k) - 3.0) / 3.5;
            m.stand(fest, q * v3(x, y1 + 4.6 * f, rd), a);
        }
        for k in 0..4 {
            let x = half * (f64::from(k) / 1.5 - 1.0) * 0.985;
            m.stand(knob, q * v3(x, y1 + 0.4 * f, rd + 0.5 * f), a);
        }
    }
    // ribs and panels: heights along the curve from the foot to the ring under the crown
    let ring = s.drum_top + (s.top - s.drum_top) * 0.758;
    let last = s.drum_top + (s.top - s.drum_top) * 0.855;
    let b = (s.top - s.drum_top) * 0.815;
    let ang = |y: f64| ((y - foot) / b).clamp(0.0, 1.0).asin();
    let at = |u: f64, a: f64, d: f64| {
        // u across the face from -1 to 1, a along the ellipse, d outwards
        let (c, k) = (rd * a.cos(), foot + b * a.sin());
        let n = v2(a.cos() / rd, a.sin() / b).normalize();
        v3((c + d * n.x) * t * u, k + d * n.y, c + d * n.x)
    };
    let patch = |u: [f64; 2], a: [f64; 2], d: [f64; 2], nu: usize, na: usize| -> PieceMesh {
        let rows: Vec<Vec<DVec3>> = (0..=na)
            .map(|j| {
                let v = a[0] + (a[1] - a[0]) * j as f64 / na as f64;
                let mut r: Vec<DVec3> = (0..=nu)
                    .map(|i| at(u[0] + (u[1] - u[0]) * i as f64 / nu as f64, v, d[1]))
                    .collect();
                r.extend(
                    (0..=nu)
                        .rev()
                        .map(|i| at(u[0] + (u[1] - u[0]) * i as f64 / nu as f64, v, d[0])),
                );
                r
            })
            .collect();
        let mut p = skin(&rows, true);
        join(&mut p, &lid(&rows[0], -DVec3::Y));
        join(&mut p, &lid(&rows[na], DVec3::Y));
        outward(p)
    };
    let mut face = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let (a0, a1, a2) = (0.0, ang(ring), ang(last));
    let us = [-1.0, -0.36, 0.36, 1.0];
    let rib = 0.062;
    let course = 7;
    // sheets of bronze on the iron ribs
    face.tint = 0.0;
    for k in 0..3 {
        for j in 0..course {
            let v = |j: i32| a0 + (a1 - a0) * f64::from(j) / f64::from(course);
            face.once(
                patch(
                    [us[k], us[k + 1]],
                    [v(j) + 0.0004, v(j + 1) - 0.0004],
                    [-0.35, 0.0],
                    1,
                    3,
                ),
                g,
            );
        }
    }
    face.tint = 1.0;
    for (i, u) in us.into_iter().enumerate() {
        let edge = i == 0 || i == 3;
        let (u0, u1) = if i == 0 {
            (-1.0, -1.0 + rib * 1.25)
        } else if edge {
            (1.0 - rib * 1.25, 1.0)
        } else {
            (u - rib, u + rib)
        };
        for j in 0..5 {
            let v = |j: i32| a0 + (a1 - a0) * f64::from(j) / 5.0;
            let (p, q) = (v(j) + 0.0004, v(j + 1) - 0.0004);
            face.once(patch([u0, u1], [p, q], [-0.05, 0.30], 1, 4), g);
            if !edge {
                // a second fillet makes the rib step
                face.once(
                    patch([u - rib * 0.55, u + rib * 0.55], [p, q], [0.25, 0.44], 1, 4),
                    g,
                );
            }
        }
        // beads along the ribs
        face.bears = false;
        let bead = face.shape_lods(
            crate::classical_column::lods(
                ball(DVec3::ZERO, DVec3::splat(0.23 * f / FT * 0.9), 10),
                ball(DVec3::ZERO, DVec3::splat(0.23 * f / FT * 0.9), 5),
                ball(DVec3::ZERO, DVec3::splat(0.23 * f / FT * 0.9), 3),
                [24.0, 7.0],
            ),
            g,
        );
        let nb = 46;
        for j in 0..nb {
            let v = a0 + (a1 - a0) * (f64::from(j) + 0.5) / f64::from(nb);
            if edge {
                if i == 0 {
                    face.stand(bead, at(-1.0, v, 0.42), 0.0);
                }
            } else {
                face.stand(bead, at(u, v, 0.50), 0.0);
            }
        }
        face.bears = true;
    }
    // panels: sunk frames and the ornament that hangs in their upper half
    face.bears = false;
    for k in 0..3 {
        let (l, r) = (
            us[k] + rib * if k == 0 { 1.25 } else { 1.0 },
            us[k + 1] - rib * if k == 2 { 1.25 } else { 1.0 },
        );
        let m0 = 0.045;
        for (u, v) in [
            ([l + m0, l + m0 + 0.03], [a0 + 0.05, a1 - 0.05]),
            ([r - m0 - 0.03, r - m0], [a0 + 0.05, a1 - 0.05]),
        ] {
            face.once(patch(u, v, [-0.03, 0.13], 1, 14), g);
        }
        for v in [[a0 + 0.05, a0 + 0.066], [a1 - 0.066, a1 - 0.05]] {
            face.once(patch([l + m0, r - m0], v, [-0.03, 0.13], 2, 1), g);
        }
        let c = (l + r) * 0.5;
        let w = (r - l) * rd * t * 0.5;
        let or = cartouche(&mut face, w * 0.55, 6.0 * f);
        face.shapes[or as usize].stuff = g;
        let gl = garland(&mut face, w * 0.70, 2.4 * f);
        face.shapes[gl as usize].stuff = g;
        for (q, id, scale) in [
            (0.42, gl, 0.9),
            (0.52, or, 1.0),
            (0.64, gl, 0.9),
            (0.74, or, 0.75),
            (0.84, gl, 0.6),
        ] {
            let a = a0 + (a1 - a0) * q;
            let p = at(c, a, 0.02);
            let n = v3(0.0, a.sin() / b, a.cos() / rd).normalize();
            face.place(
                id,
                p,
                DMat3::from_rotation_x(-n.y.atan2(n.z)),
                DVec3::splat(scale),
            );
        }
    }
    face.bears = true;
    // smooth slope over the ring up to the crown, glazed there
    for k in 0..3 {
        face.tint = 1.0;
        face.once(
            patch([us[k], us[k + 1]], [a1 + 0.012, a2], [-0.35, -0.22], 1, 3),
            Stuff::Glass,
        );
    }
    for u in [[-1.0, -0.90], [0.90, 1.0], [-0.39, -0.33], [0.33, 0.39]] {
        face.once(patch(u, [a1, a2], [-0.4, 0.12], 1, 3), g);
    }
    repeat(m, &face, &turns);
    m.bears = true;
    let rr = rd * a1.cos();
    gilt(
        m,
        &octagon(rr, foot + b * a1.sin()),
        &[
            v2(-0.9, -0.5),
            v2(0.15, -0.6),
            v2(0.42, -0.35),
            v2(0.42, 0.10),
            v2(0.20, 0.32),
            v2(-0.9, 0.55),
        ],
        2.8,
    );
    // the crown: a rim of shells round the skylight
    let rc = rd * a2.cos();
    let yc = foot + b * a2.sin();
    let hh = s.top - yc;
    gilt(
        m,
        &octagon(rc, yc),
        &[
            v2(-0.8, -0.4),
            v2(0.2, -0.4),
            v2(0.5, 0.0),
            v2(0.35, hh * 0.18),
            v2(0.1, hh * 0.24),
            v2(0.05, hh * 0.50),
            v2(0.35, hh * 0.58),
            v2(0.45, hh * 0.70),
            v2(-0.8, hh * 0.70),
        ],
        2.4,
    );
    m.bears = false;
    let sh = shell(m, hh * 0.36);
    m.shapes[sh as usize].stuff = g;
    let run = Run::new(octagon(rc, yc + hh * 0.70), true);
    for (p, o, _) in teeth(&run, hh * 0.42, 0.1) {
        m.stand(sh, p - DVec3::Y * hh * 0.01, o.x.atan2(o.z));
    }
    let lens: Vec<DVec2> = (0..=6)
        .map(|i| {
            let a = FRAC_PI_2 * f64::from(i) / 6.0;
            v2((rc - 0.5) * a.cos(), yc + hh * (0.55 + 0.30 * a.sin()))
        })
        .collect();
    let mut l = vec![v2(0.0, yc + hh * 0.5)];
    l.extend(lens);
    m.once(turned(&l, 24), Stuff::Glass);
    m.tint = tone::WALL;
}

/// Tin roof `half` wide on every side of the middle, its top at `y`, open over the eight-sided
/// well whose flat sides lie at `well`.
fn deck(m: &mut BuildingModel, half: f64, y: f64, well: f64) {
    let n = (2.0 * half / 2.4).round();
    let d = 2.0 * half / n;
    let plate = m.shape(
        soft_box(
            v3(-d * 0.5, -0.08, -d * 0.5),
            v3(d * 0.5, 0.0, d * 0.5),
            0.0,
        ),
        Stuff::Lead,
    );
    let at = |i: i32| -half + d * (f64::from(i) + 0.5);
    for i in 0..n as i32 {
        for k in 0..n as i32 {
            let (x, z) = (at(i), at(k));
            if x.abs()
                .max(z.abs())
                .max((x.abs() + z.abs()) * std::f64::consts::FRAC_1_SQRT_2)
                > well
            {
                m.stand(plate, v3(x, y, z), 0.0);
            }
        }
    }
}

/// Builds the Administration Building.
pub fn administration_building(s: &AdministrationSpec) -> Result<BuildingModel, ClassicalError> {
    s.check()?;
    let f = s.f();
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let h = s.side * 0.5;
    let half = h - s.pavilion;
    let (zr, zc) = (h - 14.0 * f, h - 8.0 * f);
    let beam = s.first - 9.0 * f;
    let turns: Vec<(DVec3, f64)> = (0..4)
        .map(|i| (DVec3::ZERO, FRAC_PI_2 * f64::from(i)))
        .collect();

    // ---- first storey ----
    let mut side = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let mut p = BuildingModel {
        bears: true,
        ..Default::default()
    };
    pavilion(&mut p, s, h);
    let cx = half + s.pavilion * 0.5;
    repeat(
        &mut side,
        &p,
        &[(v3(cx, 0.0, 0.0), 0.0), (v3(-cx, 0.0, 0.0), 0.0)],
    );
    let mut q = BuildingModel {
        bears: true,
        ..Default::default()
    };
    portal(&mut q, s, zr, zc);
    // returns of the pavilions into the recess
    for e in [-1.0f64, 1.0] {
        let mut r = BuildingModel {
            bears: true,
            ..Default::default()
        };
        rusticated(&mut r, [0.0, h - zr], [0.0, beam], 0.0, f);
        let (at, yaw) = if e > 0.0 {
            (v3(half, 0.0, zr), -FRAC_PI_2)
        } else {
            (v3(-half, 0.0, h), FRAC_PI_2)
        };
        repeat(&mut q, &r, &[(at, yaw)]);
    }
    repeat(&mut side, &q, &[(DVec3::ZERO, 0.0)]);
    let hb = 31.0 * f;
    let y = [s.first, s.parapet];
    parapet(&mut side, [-h + 0.25, -half - 0.25], y, h - 0.35, 2, f);
    parapet(&mut side, [half + 0.25, h - 0.25], y, h - 0.35, 2, f);
    let zp = zc + 5.0 * f;
    parapet(&mut side, [-hb, hb], y, zp - 0.5, 1, f);
    for e in [-1.0f64, 1.0] {
        let (a, b) = (
            (e * hb).min(e * (half + 0.25)),
            (e * hb).max(e * (half + 0.25)),
        );
        parapet(&mut side, [a, b], y, zr - 0.35, 1, f);
        side.bears = true;
        let (a, b) = (
            (e * (half + 0.25)).min(e * (half + 0.65)),
            (e * (half + 0.25)).max(e * (half + 0.65)),
        );
        side.once(
            soft_box(v3(a, y[0], zr - 0.4), v3(b, y[1], h - 0.76), 0.0),
            STAFF,
        );
        let (a, b) = ((e * hb).min(e * (hb - 0.4)), (e * hb).max(e * (hb - 0.4)));
        side.once(
            soft_box(v3(a, y[0], zr - 0.4), v3(b, y[1], zp - 0.9), 0.0),
            STAFF,
        );
        // empty pedestals of the groups on the corners
        side.once(
            shifted(
                pedestal(9.0 * f, 3.0 * f, 9.0 * f),
                v3(e * (h - 6.0 * f), s.parapet - 0.03, h - 6.0 * f),
            ),
            STAFF,
        );
        side.once(
            shifted(
                pedestal(8.0 * f, 3.0 * f, 8.0 * f),
                v3(e * (half + 5.0 * f), s.parapet - 0.03, h - 5.0 * f),
            ),
            STAFF,
        );
        flag(
            &mut side,
            v3(e * (half + 42.0 * f), s.parapet - 0.03, h - 8.0 * f),
            24.0 * f,
            11.0 * f,
            1.0,
            -0.5,
        );
        flag(
            &mut side,
            v3(e * (half + 27.0 * f), s.parapet - 0.03, h - 8.0 * f),
            20.0 * f,
            9.0 * f,
            3.0,
            -0.5,
        );
        flag(
            &mut side,
            v3(e * (half + 57.0 * f), s.parapet - 0.03, h - 8.0 * f),
            20.0 * f,
            9.0 * f,
            2.0,
            -0.5,
        );
    }
    // broad steps before the great door
    let mut st = BuildingModel {
        bears: true,
        ..Default::default()
    };
    flight(&mut st, DVec3::ZERO, hb * 1.96, 0.5, 4, 0.40, STAFF);
    repeat(&mut m, &side, &turns);
    let _ = st;

    let ring4 = |line: &[(f64, f64)], y: f64| -> Vec<DVec3> {
        let mut v = Vec::new();
        for i in 0..4 {
            let q = DMat3::from_rotation_y(FRAC_PI_2 * f64::from(i));
            v.extend(line.iter().map(|&(x, z)| q * v3(x, y, z)));
        }
        v
    };
    let e1 = Entab {
        brackets: 0.0,
        back: 0.55,
        frieze: 3.0 * f,
        architrave: 2.2 * f,
        cornice: 3.8 * f,
        projection: 3.0 * f,
        d: 5.0 * f,
        cast: 3.4,
        ..Entab::corinthian(9.0 * f, 5.0 * f)
    };
    entab(
        &mut m,
        &ring4(
            &[
                (-h, h),
                (-half, h),
                (-half, zr),
                (-hb, zr),
                (-hb, zp),
                (hb, zp),
                (hb, zr),
                (half, zr),
                (half, h),
            ],
            beam,
        ),
        true,
        &e1,
    );
    // fill between the bay's wall and its entablature
    m.tint = tone::INNER;
    for &(_, a) in &turns {
        let q = DMat3::from_rotation_y(a);
        let b = m.shape(
            soft_box(
                v3(-hb + 0.1, beam, zc - 0.5),
                v3(hb - 0.1, beam + 0.5 * f, zp - 0.3),
                0.0,
            ),
            STAFF,
        );
        m.place(b, DVec3::ZERO, q, DVec3::ONE);
    }
    m.tint = tone::WALL;
    let cap = 1.35 * f;
    let line = [
        (-h + 0.25, h - 0.35),
        (-half - 0.25, h - 0.35),
        (-half - 0.25, zr - 0.35),
        (-hb, zr - 0.35),
        (-hb, zp - 0.5),
        (hb, zp - 0.5),
        (hb, zr - 0.35),
        (half + 0.25, zr - 0.35),
        (half + 0.25, h - 0.35),
    ];
    let mut line = line.to_vec();
    line[0] = (-h + 0.35, h - 0.35);
    entab(
        &mut m,
        &ring4(&line, s.parapet - cap),
        true,
        &Entab {
            architrave: cap * 0.12,
            frieze: cap * 0.14,
            cornice: cap * 0.74,
            projection: cap * 0.8,
            d: 0.6,
            back: 0.45,
            dentils: false,
            brackets: 0.0,
            crown: Crown::Plain,
            cast: 3.4,
        },
    );
    m.bears = true;
    let y = s.parapet - 0.02;
    let most = v3(2.4, 1.0, 2.4);
    deck(&mut m, zr - 0.7, y, (s.second * 0.5 - 21.0 * f) + 0.2);
    for e in [-1.0f64, 1.0] {
        let z = [e * (zr - 0.7), e * (h - 0.7)];
        for (a, b) in [(-h + 0.6, -half - 0.6), (half + 0.6, h - 0.6)] {
            tiles(
                &mut m,
                v3(a, y - 0.08, z[0].min(z[1])),
                v3(b, y, z[0].max(z[1])),
                most,
                Stuff::Lead,
            );
        }
        let z = [e * (zr - 0.7), e * (zp - 0.8)];
        tiles(
            &mut m,
            v3(-hb + 0.3, y - 0.08, z[0].min(z[1])),
            v3(hb - 0.3, y, z[0].max(z[1])),
            most,
            Stuff::Lead,
        );
        // the pavilions reach out at the two other sides as well
        for (a, b) in [(-half - 0.6, -zr + 0.7), (half + 0.6, zr - 0.7)] {
            let x = [zr - 0.7, h - 0.6].map(|x| x * e);
            tiles(
                &mut m,
                v3(x[0].min(x[1]), y - 0.08, a.min(b)),
                v3(x[0].max(x[1]), y, a.max(b)),
                most,
                Stuff::Lead,
            );
        }
        let x = [zr - 0.7, zp - 0.8].map(|x| x * e);
        tiles(
            &mut m,
            v3(x[0].min(x[1]), y - 0.08, -hb + 0.3),
            v3(x[0].max(x[1]), y, hb - 0.3),
            most,
            Stuff::Lead,
        );
    }

    // ---- second storey ----
    let mut c = BuildingModel {
        bears: true,
        ..Default::default()
    };
    colonnade(&mut c, s);
    let (z2, hc) = (s.second * 0.5, 53.5 * f);
    let z3 = z2 - 13.5 * f;
    // solid wall on its cornice, scrolls and shells over it, block and small dome on the corner
    let y2 = s.second_top;
    let up = 9.0 * f;
    parapet(&mut c, [-hc + 0.2, hc - 0.2], [y2, y2 + up], z2 - 0.5, 3, f);
    let k = up * 0.12;
    entab(
        &mut c,
        &[
            v3(-hc + 0.2, y2 + up - k, z2 - 0.5),
            v3(hc - 0.2, y2 + up - k, z2 - 0.5),
        ],
        false,
        &Entab {
            architrave: k * 0.12,
            frieze: k * 0.14,
            cornice: k * 0.74,
            projection: k * 0.8,
            d: 0.6,
            back: 0.45,
            dentils: false,
            brackets: 0.0,
            crown: Crown::Plain,
            cast: 3.4,
        },
    );
    c.tint = tone::CARVED;
    let sh = shell(&mut c, 2.7 * f);
    for i in 0..14 {
        c.stand(
            sh,
            v3(
                (hc - 3.0 * f) * (f64::from(i) - 6.5) / 6.5,
                y2 + up - 0.01,
                z2 - 0.62,
            ),
            0.0,
        );
    }
    c.tint = tone::WALL;
    c.bears = true;
    let cb = z3 - 13.0 * f;
    shell_box(
        &mut c,
        v3(cb - 13.5 * f, y2 - 0.02, cb - 13.5 * f),
        v3(cb + 12.6 * f, y2 + 12.5 * f, cb + 12.6 * f),
        0.15,
        STAFF,
    );
    let bl = v3(cb - 0.45 * f, y2 + 12.5 * f, cb - 0.45 * f);
    drum(
        &mut c,
        bl,
        &[
            v2(11.4 * f, 0.0),
            v2(13.4 * f, 0.0),
            v2(13.4 * f, 0.5 * f),
            v2(12.7 * f, 0.8 * f),
            v2(12.7 * f, 1.8 * f),
            v2(11.4 * f, 1.8 * f),
        ],
        3.0,
        STAFF,
    );
    let n = 5;
    for i in 0..n {
        let q = |i: i32| FRAC_PI_2 * 0.94 * f64::from(i) / f64::from(n);
        let mut p: Vec<DVec2> = (0..=3)
            .map(|k| {
                let a = q(i) + (q(i + 1) - q(i)) * f64::from(k) / 3.0;
                v2(12.5 * f * a.cos(), 1.8 * f + 13.0 * f * a.sin())
            })
            .collect();
        let mut o: Vec<DVec2> = p
            .iter()
            .map(|p| v2((p.x - 0.1).max(0.02), p.y - 0.12))
            .collect();
        o.reverse();
        p.extend(o);
        c.tint = 0.0;
        drum(&mut c, bl, &p, 2.6, Stuff::Gilt);
    }
    c.tint = tone::WALL;
    c.once(
        shifted(
            turned(
                &[
                    v2(0.0, 0.0),
                    v2(1.7 * f, 0.0),
                    v2(1.7 * f, 0.6 * f),
                    v2(1.0 * f, 0.9 * f),
                    v2(1.2 * f, 1.8 * f),
                    v2(0.5 * f, 2.6 * f),
                    v2(0.0, 2.8 * f),
                ],
                16,
            ),
            bl + DVec3::Y * 14.4 * f,
        ),
        STAFF,
    );
    // tall lamps like tripods on the ends of the colonnade
    for e in [-1.0, 1.0] {
        c.once(
            shifted(
                pedestal(5.6 * f, 3.4 * f, 5.6 * f),
                v3(e * (hc - 4.3 * f), y2 + up - 0.02, z2 - 4.4 * f),
            ),
            STAFF,
        );
    }
    repeat(&mut m, &c, &turns);
    let e2 = Entab {
        back: 0.7,
        brackets: 0.0,
        cast: 3.4,
        projection: (y2 - s.column_foot - s.column) * 0.36,
        ..Entab::corinthian(y2 - s.column_foot - s.column, s.diameter)
    };
    entab(
        &mut m,
        &ring4(
            &[(-z3, z3), (-hc, z3), (-hc, z2), (hc, z2), (hc, z3)],
            s.column_foot + s.column,
        ),
        true,
        &e2,
    );
    m.bears = true;
    deck(&mut m, z3 - 0.3, y2 - 0.01, s.dome_width * 0.5 - 0.6);
    let mut part = BuildingModel {
        bears: true,
        ..Default::default()
    };
    tiles(
        &mut part,
        v3(-hc + 0.3, y2 - 0.09, z3 - 0.3),
        v3(hc - 0.3, y2 - 0.01, z2 - 0.4),
        most,
        Stuff::Lead,
    );
    repeat(&mut m, &part, &turns);
    great_dome(&mut m, s);
    // floor slab
    let n = (2.0 * (h - 0.45) / 2.0).round();
    let d = 2.0 * (h - 0.45) / n;
    let flag = m.shape(
        soft_box(
            v3(-d * 0.5 + 0.001, -0.12, -d * 0.5 + 0.001),
            v3(d * 0.5 - 0.001, 0.02, d * 0.5 - 0.001),
            0.003,
        ),
        STAFF,
    );
    for i in 0..n as i32 {
        for k in 0..n as i32 {
            m.tint = if (i + k) % 2 == 0 {
                tone::PALE
            } else {
                tone::DARK
            };
            let at = |i: i32| -h + 0.45 + d * (f64::from(i) + 0.5);
            m.stand(flag, v3(at(i), 0.0, at(k)), 0.0);
        }
    }
    rotunda(&mut m, s);
    // ---- all of this was plaster on a frame ----
    hang_staff(&mut m);
    frame(&mut m, s);
    m.bears = false;
    let marks: Vec<f64> = m.storeys.iter().map(|s| s.elevation).collect();
    let at: Vec<usize> = m
        .boxes()
        .iter()
        .map(|b| marks.iter().rposition(|y| b.center.y >= *y).unwrap_or(0))
        .collect();
    for (p, k) in m.pieces.iter_mut().zip(at) {
        p.storey = k as u16;
    }
    m.tint = tone::WALL;
    seal(&mut m);
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn court_administration_has_its_published_measures() {
        let s = AdministrationSpec::default();
        let m = administration_building(&s).unwrap();
        println!(
            "{} pieces, {} shapes, {} triangles",
            m.pieces.len(),
            m.shapes.len(),
            m.triangles(0)
        );
        assert!(m.pieces.len() <= crate::demolish::MOST);
        crate::demolish::demolishable(&m).unwrap();
        let (lo, hi) = m.bounds().unwrap();
        assert!((hi.y / FT / 275.0 - 1.0).abs() < 0.02, "{}", hi.y / FT);
        // cornices stand 3 ft out on both sides
        assert!(
            ((hi.x - lo.x) / FT / 266.0 - 1.0).abs() < 0.02,
            "{}",
            (hi.x - lo.x) / FT
        );
        assert_no_loose_pieces("administration", &m, 0.0);
        assert_eq!(m, administration_building(&s).unwrap());
    }

    #[test]
    fn court_administration_changes_size() {
        let s = AdministrationSpec::default();
        for k in [0.6, 1.4] {
            let t = AdministrationSpec {
                side: s.side * k,
                pavilion: s.pavilion * k,
                first: s.first * k,
                parapet: s.parapet * k,
                second: s.second * k,
                column_foot: s.column_foot * k,
                column: s.column * k,
                diameter: s.diameter * k,
                second_top: s.second_top * k,
                drum_top: s.drum_top * k,
                dome_width: s.dome_width * k,
                top: s.top * k,
            };
            let m = administration_building(&t).unwrap();
            assert!((m.bounds().unwrap().1.y / t.top - 1.0).abs() < 0.02);
        }
        assert!(
            administration_building(&AdministrationSpec {
                side: f64::NAN,
                ..s
            })
            .is_err()
        );
    }
}
