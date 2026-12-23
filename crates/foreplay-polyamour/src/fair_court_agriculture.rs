// SPDX-License-Identifier: MPL-2.0
//! The Agricultural Building of 1893 (`foreplay-polyamour::fair_court_agriculture`).
//!
//! Licensed under `MPL-2.0`.
//!
//! McKim, Mead & White. What was published: 800 by 500 ft, cornice 65 ft over the ground,
//! Corinthian pillars 50 ft high and 5 ft thick, main entrance opening 64 ft, centre pavilion 144
//! ft square with a rotunda of 100 ft whose dome rises 130 ft inside, corner pavilions under domes 96 ft
//! high (J. W. Buel, "The Magic City"; "Picturesque World's Fair", 1894, on the dome; the last two
//! also in the building profiles of the 1893 Expo).
//!
//! ESTIMATES, scaled from W. H. Jackson's "Main North Entrance of Agricultural Building" by the 50
//! ft of the columns (5.64 pixels to a foot) and from "North Front of Agricultural Building" by
//! the 800 ft: columns of the portico at 12.5 and 33.5 ft from the middle; wings of three groups of
//! three arched bays of 24.7 ft with two pavilions of 25.5 ft; corner pavilions 56 ft wide with
//! four pilasters; arches 18.8 ft wide springing 33 ft over the floor; attics; the shells on the
//! drum; the crown of the dome outside at 150 ft, which both photographs give when its distance
//! behind the front is counted. The side fronts were not seen in a photograph at hand: they repeat the wings and are an
//! ESTIMATE as a whole, as are the roofs behind the front.
//!
//! Left out, as they were figures: Diana on the dome (Saint-Gaudens), the relief of the gable, the
//! Seasons, the zodiac maidens, the groups with horses and oxen on the pavilions and the globe
//! bearers over the corner domes. Their pedestals stand empty.
//!
//! The front looks along +Z, the ground is Y = 0, X = 0 the middle.

use crate::building_model::{BuildingModel, Stuff};
use crate::building_pieces::PieceMesh;
use crate::building_trim::{join, shifted, soft_box, tube};
use crate::classical::*;
use crate::classical_column::stand_column;
use crate::classical_run::{BalustradeSpec, PedimentSpec, Run, balustrade, pediment};
use crate::classical_wall::{Hood, flight, hood, surround};
use crate::fair_agriculture_frame::{Plan, crossing};
use crate::fair_court_halls::sheet;
use crate::fair_court_kit::*;
use crate::fair_frame::{Works, hang_staff};
use crate::fair_pieces::seal;
use bevy_math::{DMat3, DVec2, DVec3};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

/// Measures of the Agricultural Building in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AgricultureSpec {
    pub length: f64,
    pub depth: f64,
    /// Top of the main cornice over the ground.
    pub cornice: f64,
    pub column: f64,
    pub diameter: f64,
    /// Floor over the ground.
    pub floor: f64,
    /// Side of the centre pavilion.
    pub centre: f64,
    /// Outer width of the drum and the top of the dome over the ground.
    pub drum: f64,
    pub dome: f64,
    /// Width of the corner pavilions and the top of their domes.
    pub corner: f64,
    pub corner_dome: f64,
    /// Bays in each wing: groups with this many arches each, a pavilion between groups.
    pub groups: u32,
    pub arches: u32,
    pub pavilion: f64,
}

impl Default for AgricultureSpec {
    fn default() -> Self {
        Self {
            length: 800.0 * FT,
            depth: 500.0 * FT,
            cornice: 65.0 * FT,
            column: 50.0 * FT,
            diameter: 5.0 * FT,
            floor: 6.5 * FT,
            centre: 144.0 * FT,
            drum: 108.0 * FT,
            dome: 150.0 * FT,
            corner: 56.0 * FT,
            corner_dome: 96.0 * FT,
            groups: 3,
            arches: 3,
            pavilion: 25.5 * FT,
        }
    }
}

impl AgricultureSpec {
    pub fn check(&self) -> Result<(), ClassicalError> {
        check_size("the length", self.length, 80.0, 600.0)?;
        check_size("the depth", self.depth, self.centre + 5.0, 400.0)?;
        check_size("the diameter", self.diameter, 0.5, 4.0)?;
        check_size(
            "the column",
            self.column,
            self.diameter * 7.0,
            self.diameter * 13.0,
        )?;
        check_size("the floor", self.floor, 0.3, 6.0)?;
        check_size(
            "the entablature",
            self.cornice - self.floor - self.column,
            self.column * 0.08,
            self.column * 0.4,
        )?;
        check_size(
            "the centre",
            self.centre,
            self.diameter * 20.0,
            self.length * 0.5,
        )?;
        check_size("the drum", self.drum, 10.0, self.centre * 0.95)?;
        check_size(
            "the dome",
            self.dome,
            self.cornice * 1.5,
            self.cornice * 4.0,
        )?;
        check_size(
            "the corners",
            self.corner,
            self.diameter * 8.0,
            self.length * 0.2,
        )?;
        check_size(
            "the corner domes",
            self.corner_dome,
            self.cornice * 1.35,
            self.cornice * 3.0,
        )?;
        check_count("groups", self.groups, 1, 8)?;
        check_count("arches", self.arches, 1, 9)?;
        check_size("the pavilions", self.pavilion, self.diameter * 4.0, 40.0)?;
        check_size(
            "the bays",
            self.bay(self.wing()),
            self.column * 0.36,
            self.column * 0.8,
        )
    }
    /// Length of one wing of the front.
    fn wing(&self) -> f64 {
        (self.length - self.centre) * 0.5 - self.corner
    }
    fn bay(&self, wing: f64) -> f64 {
        (wing - f64::from(self.groups - 1) * self.pavilion) / f64::from(self.groups * self.arches)
    }
    /// One foot at the size of the building.
    fn f(&self) -> f64 {
        self.column / 50.0
    }
}

/// Upright Y slice of everything the parts share.
struct Lay {
    f: f64,
    floor: f64,
    beam: f64,
    top: f64,
    /// Tops of the low attic of the wings and of the high attic of the pavilions.
    low: f64,
    high: f64,
    d: f64,
}

/// Lattice before an attic window, `w` by `h`, middle at the origin.
fn lattice(w: f64, h: f64) -> PieceMesh {
    let mut m = PieceMesh::default();
    let s = 0.42;
    let n = ((w + h) / s).ceil() as i32;
    for i in 0..n {
        for flip in [1.0, -1.0] {
            // lines x + y = c, cut to the opening
            let c = -(w + h) * 0.5 + s * (f64::from(i) + 0.5);
            let (x0, x1) = ((c - h * 0.5).max(-w * 0.5), (c + h * 0.5).min(w * 0.5));
            if x1 - x0 > 0.05 {
                join(
                    &mut m,
                    &tube(
                        &[v3(x0 * flip, c - x0, 0.0), v3(x1 * flip, c - x1, 0.0)],
                        0.035,
                        4,
                    ),
                );
            }
        }
    }
    m
}

/// A pavilion front `w` wide on the plane `z`, pilasters at `axes`, doors in the middle or not.
fn pavilion(m: &mut BuildingModel, l: &Lay, w: f64, axes: &[f64], z: f64) {
    let (f, y0) = (l.f, l.floor);
    let pw = 4.7 * f;
    let door = [5.6 * f, 11.2 * f];
    m.bears = true;
    sheets(
        m,
        [-w * 0.5, w * 0.5],
        [y0, l.beam],
        z,
        0.5,
        &[[-door[0] * 0.5, door[0] * 0.5, y0, y0 + door[1]]],
        v2(2.4, 1.5),
        0.004,
    );
    m.bears = false;
    let foot = [
        v2(0.16, 0.0),
        v2(0.16, 0.42 * f / FT),
        v2(0.10, 0.50 * f / FT),
        v2(0.0, 0.66 * f / FT),
    ];
    for r in [
        [-w * 0.5, -door[0] * 0.5 - 0.35],
        [door[0] * 0.5 + 0.35, w * 0.5],
    ] {
        rail(
            m,
            &[v3(r[0], y0, z), v3(r[1], y0, z)],
            false,
            &solid(&foot, 0.02),
            3.0,
        );
    }
    let p = staff_pilaster(m, Order::Corinthian, pw, 0.85 * f, l.beam - y0, 7, 0.0);
    for &x in axes {
        stand_column(m, &p, v3(x, y0, z), 0.0, DVec3::ONE);
    }
    // band at the height where the arches of the wings spring, garlands between the capitals
    let band = [
        v2(0.0, 0.0),
        v2(0.05, 0.02),
        v2(0.05, 0.20),
        v2(0.09, 0.22),
        v2(0.20, 0.32),
        v2(0.21, 0.44),
        v2(0.25, 0.46),
        v2(0.25, 0.50),
    ];
    let mut cuts = vec![-w * 0.5];
    for &x in axes {
        cuts.extend([x - pw * 0.5, x + pw * 0.5]);
    }
    cuts.push(w * 0.5);
    for c in cuts.chunks(2) {
        let (a, b) = (c[0], c[1]);
        if b - a < 0.25 {
            continue;
        }
        rail(
            m,
            &[v3(a, y0 + 32.0 * f, z), v3(b, y0 + 32.0 * f, z)],
            false,
            &solid(&band, 0.02),
            3.4,
        );
        let (mid, g) = ((a + b) * 0.5, b - a);
        if g > 1.6 {
            m.tint = tone::CARVED;
            let n = (g / (4.6 * f)).round().max(1.0);
            let s = garland(m, g / n * 0.80, 1.7 * f);
            for i in 0..n as usize {
                m.stand(
                    s,
                    v3(a + g * (i as f64 + 0.5) / n, l.beam - 1.1 * f, z),
                    0.0,
                );
            }
            m.tint = tone::WALL;
            let line = [v2(0.0, 0.0), v2(0.07, 0.03), v2(0.07, 0.12), v2(0.0, 0.16)];
            rail(
                m,
                &[v3(a, l.beam - 5.4 * f, z), v3(b, l.beam - 5.4 * f, z)],
                false,
                &solid(&line, 0.02),
                3.4,
            );
            let q = m.shape(field(g - 1.0 * f, 10.0 * f, 0.10), STAFF);
            m.stand(q, v3(mid, y0 + 39.2 * f, z), 0.0);
            if mid.abs() > door[0] {
                let q = m.shape(field(g - 1.0 * f, 27.0 * f, 0.10), STAFF);
                m.stand(q, v3(mid, y0 + 17.0 * f, z), 0.0);
            }
        }
    }
    // door with its hood and the tablet over it
    let t = 0.26;
    m.once(
        shifted(surround(door[0], door[1], t), v3(0.0, y0, z)),
        STAFF,
    );
    m.once(
        shifted(
            hood(door[0] * 0.5 + t + 0.25, Hood::Triangular),
            v3(0.0, y0 + door[1] + t - 0.02, z),
        ),
        STAFF,
    );
    m.block(
        v3(-door[0] * 0.5, y0, z - 0.42),
        v3(door[0] * 0.5, y0 + door[1], z - 0.34),
        0.0,
        Stuff::PaintedWood,
    );
    let q = m.shape(field(4.6 * f, 3.6 * f, 0.10), STAFF);
    m.stand(q, v3(0.0, y0 + 23.0 * f, z), 0.0);
    m.tint = tone::CARVED;
    let g = garland(m, 3.0 * f, 0.9 * f);
    m.stand(g, v3(0.0, y0 + 23.6 * f, z), 0.0);
    m.tint = tone::WALL;
}

/// `n` arched bays from X = 0 on the plane Z = 0: free columns under a low entablature, a lunette
/// with two posts over it.
fn arches(m: &mut BuildingModel, l: &Lay, bay: f64, n: u32) {
    let (f, y0) = (l.f, l.floor);
    let r = (bay * 0.38).min(9.6 * f);
    let (cap, spring) = (y0 + 25.2 * f, y0 + 32.5 * f);
    let pier = bay - 2.0 * r;
    let thick = 0.75;
    m.bears = true;
    let small = 2.7 * f;
    let col = staff_column(
        m,
        &Shaft {
            order: Order::Tuscan,
            d: small,
            height: cap - y0,
            filled: 0.0,
            flutes: 0,
        },
    );
    let ped = staff_pilaster(m, Order::Tuscan, small, 0.30 * small, cap - y0, 0, 0.0);
    for i in 0..n {
        let x = bay * f64::from(i);
        let mid = x + bay * 0.5;
        arch_wall(
            m,
            [x, x + bay],
            [spring, l.beam],
            0.0,
            thick,
            mid,
            spring,
            r,
            1.75 * f,
            21,
        );
        for e in [-1.0, 1.0] {
            set_column(m, &col, v3(mid + e * r * 0.36, y0, -0.45), 0.0);
        }
        // posts and glass of the lunette, set back
        for e in [-1.0, 1.0] {
            let xx = mid + e * r * 0.36;
            let h = (r * r - (r * 0.36 + 0.3).powi(2)).max(0.0).sqrt();
            m.once(
                soft_box(
                    v3(xx - 0.85 * f, spring - 0.02, -0.72),
                    v3(xx + 0.85 * f, spring + h + 0.35, -0.16),
                    0.02,
                ),
                STAFF,
            );
        }
        sash_lunette(m, v3(mid, spring, -0.52), r);
    }
    for i in 0..=n {
        let x = bay * f64::from(i);
        let (a, b) = (
            (x - pier * 0.5).max(0.0),
            (x + pier * 0.5).min(bay * f64::from(n)),
        );
        m.once(
            soft_box(v3(a, y0, -thick - 0.2), v3(b, cap, -0.10), 0.01),
            STAFF,
        );
        if i > 0 && i < n {
            stand_column(m, &ped, v3(x, y0, -0.10), 0.0, DVec3::ONE);
        }
        // ornament in the spandrel
        if i > 0 && i < n {
            m.tint = tone::CARVED;
            let c = cartouche(m, 2.6 * f, 4.4 * f);
            m.stand(c, v3(x, spring + r * 0.86, 0.0), 0.0);
            m.tint = tone::WALL;
        }
    }
    let len = bay * f64::from(n);
    let e = Entab {
        architrave: 2.2 * f,
        frieze: 2.2 * f,
        cornice: spring - cap - 4.4 * f,
        projection: 1.5 * f,
        d: small,
        back: thick + 0.1,
        dentils: false,
        brackets: 0.0,
        crown: Crown::Plain,
        cast: 3.0,
    };
    entab(m, &[v3(0.0, cap, 0.0), v3(len, cap, 0.0)], false, &e);
    // inner wall with tall glazed doors, a passage behind the columns
    let back = -3.6;
    m.tint = tone::DEEP;
    let mut holes = Vec::new();
    for i in 0..n {
        let mid = bay * (f64::from(i) + 0.5);
        holes.push([mid - r * 0.8, mid + r * 0.8, y0 + 0.3, y0 + 20.0 * f]);
    }
    sheets(
        m,
        [0.0, len],
        [y0, cap + 3.0 * f],
        back,
        0.3,
        &holes,
        v2(2.6, 1.8),
        0.003,
    );
    for i in 0..n {
        let mid = bay * (f64::from(i) + 0.5);
        sash(
            m,
            v3(mid, y0 + 0.3, back - 0.15),
            r * 1.6,
            20.0 * f - 0.3,
            [4, 5],
            0.09,
            false,
        );
        m.once(
            soft_box(
                v3(mid - bay * 0.5, cap + 2.9 * f, back - 0.3),
                v3(mid + bay * 0.5, cap + 3.3 * f, -thick + 0.05),
                0.0,
            ),
            STAFF,
        );
    }
    m.tint = tone::WALL;
}

fn sash_lunette(m: &mut BuildingModel, at: DVec3, r: f64) {
    let bears = m.bears;
    m.bears = false;
    let mut p = PieceMesh::default();
    let bar = 0.075;
    for i in -5..=5 {
        let x = r * f64::from(i) / 5.6;
        let h = (r * r - x * x).max(0.0).sqrt();
        join(
            &mut p,
            &soft_box(
                v3(x - bar * 0.5, 0.0, -0.04),
                v3(x + bar * 0.5, h, 0.04),
                0.004,
            ),
        );
    }
    for j in 0..5 {
        let y = r * f64::from(j) / 5.2 + bar * 0.5;
        let w = (r * r - y * y).max(0.0).sqrt();
        join(
            &mut p,
            &soft_box(
                v3(-w, y - bar * 0.5, -0.03),
                v3(w, y + bar * 0.5, 0.03),
                0.004,
            ),
        );
    }
    m.once(shifted(p, at), Stuff::PaintedWood);
    let arc: Vec<DVec2> = (0..=20)
        .map(|i| {
            let a = PI * f64::from(i) / 20.0;
            v2(a.cos() * r, a.sin() * r)
        })
        .collect();
    m.once(
        shifted(crate::building_trim::plate(&arc, -0.006, 0.006, 0.0), at),
        Stuff::Glass,
    );
    m.bears = bears;
}

/// Attic wall on the plane `z` between `x`, from the main cornice up to `y1`, with a cornice.
fn attic(
    m: &mut BuildingModel,
    x: [f64; 2],
    y: [f64; 2],
    z: f64,
    panels: u32,
    posts: &[f64],
    f: f64,
) {
    let h = y[1] - y[0];
    m.bears = true;
    sheets(
        m,
        x,
        [y[0], y[1] - 0.07 * h],
        z,
        0.45,
        &[],
        v2(2.6, 1.5),
        0.004,
    );
    m.bears = false;
    let base = [
        v2(0.20, 0.0),
        v2(0.20, h * 0.10),
        v2(0.10, h * 0.135),
        v2(0.0, h * 0.15),
    ];
    rail(
        m,
        &[v3(x[0], y[0], z), v3(x[1], y[0], z)],
        false,
        &solid(&base, 0.02),
        3.0,
    );
    let w = (x[1] - x[0]) / f64::from(panels.max(1));
    for i in 0..panels {
        let q = m.shape(field(w - 5.2 * f, h * 0.58, 0.16), STAFF);
        m.stand(
            q,
            v3(x[0] + w * (f64::from(i) + 0.5), y[0] + h * 0.55, z),
            0.0,
        );
    }
    let strip = m.shape(
        soft_box(v3(-1.9 * f, 0.0, -0.02), v3(1.9 * f, h * 0.90, 0.20), 0.006),
        STAFF,
    );
    let ped = m.shape(pedestal(3.6 * f, h * 0.26, 3.4 * f), STAFF);
    for &p in posts {
        m.stand(strip, v3(p, y[0], z), 0.0);
        m.stand(ped, v3(p, y[0], z + 1.72 * f), 0.0);
    }
}

fn attic_cornice(h: f64) -> Entab {
    Entab {
        architrave: h * 0.14,
        frieze: h * 0.12,
        cornice: h * 0.74,
        projection: h * 0.85,
        d: h,
        back: 0.5,
        dentils: true,
        brackets: 0.0,
        crown: Crown::Plain,
        cast: 2.8,
    }
}

/// Round wall or roof in castings: `p` is a closed profile of (radius, height) about `c`.
pub(crate) fn drum(m: &mut BuildingModel, c: DVec3, p: &[DVec2], size: f64, stuff: Stuff) {
    let r = p.iter().map(|p| p.x).fold(0.0, f64::max);
    let ring: Vec<DVec3> = (0..96)
        .map(|i| {
            let a = TAU * f64::from(i) / 96.0;
            c + v3(a.cos() * r, 0.0, -a.sin() * r)
        })
        .collect();
    let run = Run::new(ring, true);
    let q: Vec<DVec2> = p.iter().map(|p| v2(p.x - r, p.y)).collect();
    let n = (run.length() / size).round().max(8.0);
    for i in 0..n as usize {
        let at = |i: usize| run.length() * i as f64 / n;
        m.once(
            run_profile(
                &q,
                &run.frames(at(i) + JOINT * 0.5, at(i + 1) - JOINT * 0.5),
                false,
            ),
            stuff,
        );
    }
}

fn central_dome(m: &mut BuildingModel, s: &AgricultureSpec, l: &Lay, c: DVec3) -> Vec<DVec2> {
    let (f, r) = (l.f, s.drum * 0.5);
    let at = |y: f64| c + DVec3::Y * y;
    let (y0, y1) = (l.low, s.dome);
    let h = y1 - y0;
    // square base under the drum
    let b = r * 1.04;
    m.bears = true;
    for (g, a, z) in [(1.0, 0.0, 0.05), (0.985, 0.05, 0.10)] {
        let (q, y, t) = (b * g, [h * a, h * z], 0.5);
        for e in [-1.0f64, 1.0] {
            tiles(
                m,
                at(y0) + v3(-q, y[0], (e * q).min(e * (q - t))),
                at(y0) + v3(q, y[1], (e * q).max(e * (q - t))),
                v3(3.6, 2.0, 1.0),
                STAFF,
            );
            tiles(
                m,
                at(y0) + v3((e * q).min(e * (q - t)), y[0], -q + t),
                at(y0) + v3((e * q).max(e * (q - t)), y[1], q - t),
                v3(1.0, 2.0, 3.6),
                STAFF,
            );
        }
    }
    // tin in the corners between the square and the round wall
    for i in 0..4 {
        let a = PI * 0.5 * f64::from(i);
        for k in 0..6 {
            let g = |k: i32| a + PI * 0.5 * f64::from(k) / 6.0;
            let round = |g: f64| at(y0 + h * 0.095) + v3(g.cos(), 0.0, g.sin()) * (r - 0.3);
            let square = |g: f64| {
                at(y0 + h * 0.095)
                    + v3(g.cos(), 0.0, g.sin()) * ((b - 0.3) / g.cos().abs().max(g.sin().abs()))
            };
            m.once(
                sheet(
                    &[round(g(k)), round(g(k + 1))],
                    &[square(g(k)), square(g(k + 1))],
                    0.04,
                ),
                Stuff::Lead,
            );
        }
    }
    let yy = |t: f64| h * t;
    // drum with a band of garlands under the cornice of shells
    drum(
        m,
        at(y0),
        &[
            v2(r - 0.6, yy(0.09)),
            v2(r + 0.14, yy(0.09)),
            v2(r + 0.14, yy(0.12)),
            v2(r, yy(0.13)),
            v2(r, yy(0.435)),
            v2(r - 0.6, yy(0.435)),
        ],
        3.6,
        STAFF,
    );
    let ring = |r: f64, y: f64| -> Vec<DVec3> {
        (0..96)
            .map(|i| {
                let a = TAU * f64::from(i) / 96.0;
                at(y) + v3(a.cos() * r, 0.0, -a.sin() * r)
            })
            .collect()
    };
    let eh = yy(0.115);
    let e = Entab {
        architrave: eh * 0.12,
        frieze: eh * 0.40,
        cornice: eh * 0.48,
        projection: eh * 0.52,
        d: 1.0,
        back: 0.6,
        dentils: true,
        brackets: 0.0,
        crown: Crown::Plain,
        cast: 3.6,
    };
    entab(m, &ring(r, y0 + yy(0.435)), true, &e);
    m.tint = tone::CARVED;
    let run = Run::new(ring(r, y0 + yy(0.435)), true);
    let n = (TAU * r / (5.6 * f)).round();
    let g = garland(m, TAU * r / n * 0.80, eh * 0.24);
    for i in 0..n as usize {
        let (p, o) = run.at(run.length() * (i as f64 + 0.5) / n);
        m.stand(g, p + DVec3::Y * eh * 0.44, o.x.atan2(o.z));
    }
    let n = 40;
    let sh = shell(m, 3.1 * f);
    for i in 0..n {
        let a = TAU * (f64::from(i) + 0.5) / f64::from(n);
        m.stand(
            sh,
            at(y0 + yy(0.548)) + v3(a.sin(), 0.0, a.cos()) * (r + eh * 0.24),
            a,
        );
    }
    m.tint = tone::WALL;
    // upper drum, three steps, the cap in tin
    let r1 = r * 0.905;
    drum(
        m,
        at(y0),
        &[
            v2(r1 - 0.6, yy(0.535)),
            v2(r1, yy(0.535)),
            v2(r1, yy(0.655)),
            v2(r1 + 0.10, yy(0.66)),
            v2(r1 + 0.30, yy(0.685)),
            v2(r1 + 0.32, yy(0.70)),
            v2(r1 - 0.6, yy(0.705)),
        ],
        3.6,
        STAFF,
    );
    drum(
        m,
        at(y0),
        &[
            v2(r1 - 0.2, yy(0.54) - 0.05),
            v2(r - 0.1, yy(0.54) - 0.05),
            v2(r - 0.1, yy(0.54)),
            v2(r1 - 0.2, yy(0.54)),
        ],
        2.6,
        Stuff::Lead,
    );
    let mut rr = r1 - 0.25;
    let mut y = yy(0.70);
    for _ in 0..4 {
        let up = yy(0.028);
        drum(
            m,
            at(y0),
            &[
                v2(rr - 2.6 * f, y - 0.02),
                v2(rr, y - 0.02),
                v2(rr, y + up - 0.05),
                v2(rr - 0.05, y + up),
                v2(rr - 2.6 * f, y + up),
            ],
            3.6,
            STAFF,
        );
        rr -= 1.9 * f;
        y += up;
    }
    // sphere through the eaves of the cap and its crown ring
    let (ya, yb, rb) = (y, yy(0.972), r * 0.255);
    let cap = |t: f64| {
        let a = FRAC_PI_2 * 0.44 + (FRAC_PI_2 - FRAC_PI_2 * 0.44) * t;
        let (c0, s0) = ((FRAC_PI_2 * 0.44).cos(), (FRAC_PI_2 * 0.44).sin());
        let k = rr / c0;
        // drawn to end at the ring
        let q = v2(
            a.cos() * k,
            (a.sin() - s0) / (1.0 - s0) * (yb - ya) * 1.03 + ya,
        );
        v2(q.x.max(rb), q.y.min(yb))
    };
    let rows = 7;
    for i in 0..rows {
        let (t0, t1) = (
            f64::from(i) / f64::from(rows) * 0.84,
            f64::from(i + 1) / f64::from(rows) * 0.84,
        );
        let mut p: Vec<DVec2> = (0..=4)
            .map(|k| cap(t0 + (t1 - t0) * f64::from(k) / 4.0))
            .collect();
        let mut q: Vec<DVec2> = p.iter().map(|p| *p - v2(0.06, 0.14)).collect();
        q.reverse();
        p.extend(q);
        m.tint = 1.0;
        drum(m, at(y0), &p, 2.6, Stuff::Slate);
    }
    m.tint = tone::WALL;
    let rb = cap(0.84).x + 0.1;
    let yb = cap(0.84).y;
    drum(
        m,
        at(y0),
        &[
            v2(rb - 0.7, yb - 0.3),
            v2(rb + 0.1, yb - 0.25),
            v2(rb + 0.1, yb + (h - yb) * 0.25),
            v2(rb, yb + (h - yb) * 0.32),
            v2(rb, h - 0.25),
            v2(rb + 0.18, h - 0.16),
            v2(rb + 0.18, h),
            v2(rb - 0.7, h),
        ],
        2.2,
        STAFF,
    );
    // the eye: glass on twelve bars, and the stand of the figure
    for i in 0..12 {
        let g = |i: i32| TAU * f64::from(i) / 12.0;
        let to = |i: i32, q: f64, y: f64| at(y0 + y) + v3(g(i).cos(), 0.0, g(i).sin()) * q;
        let (lo, hi) = (h - 0.32, h - 0.12);
        m.once(
            sheet(
                &[to(i, rb - 0.6, lo), to(i + 1, rb - 0.6, lo)],
                &[to(i, 0.55, hi), to(i + 1, 0.55, hi)],
                0.012,
            ),
            Stuff::Glass,
        );
        m.once(
            crate::suspension_bridge::member(
                to(i, rb - 0.5, lo - 0.08),
                to(i, 0.2, hi - 0.08),
                0.07,
                0.14,
                DVec3::Y,
            ),
            Stuff::Steel,
        );
    }
    m.once(
        shifted(
            turned(
                &[
                    v2(0.0, h - 0.4),
                    v2(0.62, h - 0.4),
                    v2(0.62, h - 0.06),
                    v2(0.0, h - 0.06),
                ],
                24,
            ),
            at(y0),
        ),
        Stuff::Steel,
    );
    m.once(
        shifted(pedestal(1.6 * f, 1.0 * f, 1.6 * f), at(y1 - 0.08)),
        STAFF,
    );
    // shape of the frame under the skin, for the ribs
    let mut line = vec![
        v2(r - 0.85, yy(0.20)),
        v2(r - 0.85, yy(0.42)),
        v2(r1 - 0.85, yy(0.55)),
        v2(r1 - 0.85, yy(0.70)),
        v2(rr - 0.35, ya - 0.10),
    ];
    line.extend([0.25, 0.5].map(|t| cap(t) - v2(0.14, 0.28)));
    line.push(v2(rb - 0.75, yb - 0.32));
    line.iter().map(|q| v2(q.x, q.y + y0)).collect()
}

/// Corner pavilion with fronts on +Z and on +X (turned), its middle at the origin.
fn corner(s: &AgricultureSpec, l: &Lay) -> BuildingModel {
    let f = l.f;
    let half = s.corner * 0.5;
    let mut side = BuildingModel {
        bears: true,
        ..Default::default()
    };
    pavilion(
        &mut side,
        l,
        s.corner,
        &[-24.0 * f, -10.0 * f, 10.0 * f, 24.0 * f].map(|x| x * s.corner / (56.0 * f)),
        half,
    );
    attic(
        &mut side,
        [-half + 0.2, half - 0.2],
        [l.top, l.high],
        half - 0.35,
        3,
        &[-24.0 * f, -9.0 * f, 9.0 * f, 24.0 * f],
        f,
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
            (DVec3::ZERO, -FRAC_PI_2),
            (DVec3::ZERO, PI),
        ],
    );
    let ring = |g: f64, y: f64| {
        [
            v3(-half - g, y, half + g),
            v3(half + g, y, half + g),
            v3(half + g, y, -half - g),
            v3(-half - g, y, -half - g),
        ]
    };
    let ch = 1.7 * f;
    entab(&mut m, &ring(-0.30, l.high - ch), true, &attic_cornice(ch));
    m.bears = true;
    tiles(
        &mut m,
        v3(-half + 0.1, l.high - 0.10, -half + 0.1),
        v3(half - 0.1, l.high - 0.03, half - 0.1),
        v3(2.4, 1.0, 2.4),
        Stuff::Lead,
    );
    // steps for the sculpture, then the low dome with cut corners
    for i in 0..3 {
        let k = half * (0.90 - 0.09 * f64::from(i));
        let y = l.high - 0.04 + 0.9 * f * f64::from(i);
        shell_box(&mut m, v3(-k, y, -k), v3(k, y + 0.9 * f, k), 0.2, STAFF);
    }
    let y0 = l.high + 2.6 * f;
    let hd = s.corner_dome - y0;
    let r = half * 0.60;
    let plan = |r: f64| -> Vec<DVec2> {
        let c = r * 0.62;
        vec![
            v2(-c, -r),
            v2(c, -r),
            v2(r, -c),
            v2(r, c),
            v2(c, r),
            v2(-c, r),
            v2(-r, c),
            v2(-r, -c),
        ]
    };
    let walls = plan(r);
    for i in 0..8 {
        let (a, b) = (walls[i], walls[(i + 1) % 8]);
        let (mid, d) = ((a + b) * 0.5, b - a);
        let w = d.length() * 0.5;
        let q = [
            v2(0.12, 0.0),
            v2(0.12, 0.3),
            v2(0.0, 0.4),
            v2(0.0, hd * 0.40),
            v2(0.14, hd * 0.44),
            v2(0.24, hd * 0.47),
            v2(0.24, hd * 0.50),
            v2(-0.24, hd * 0.50),
            v2(-0.24, 0.0),
        ];
        // cut on the mitre of the corner
        let face = |e: f64| -> Vec<DVec3> {
            q.iter()
                .map(|q| v3(e * (w + q.x * (PI / 8.0).tan()), q.y, q.x))
                .collect()
        };
        let rows = [face(-1.0), face(1.0)];
        let mut p = skin(&rows, true);
        join(&mut p, &lid(&rows[0], -DVec3::X));
        join(&mut p, &lid(&rows[1], DVec3::X));
        let out = v2(mid.x, mid.y).normalize();
        m.once(
            moved(
                crate::roman_arch::outward(p),
                DMat3::from_rotation_y(out.x.atan2(out.y)),
                v3(mid.x, y0, mid.y),
            ),
            STAFF,
        );
    }
    let rows: Vec<Vec<DVec3>> = (0..=8)
        .map(|i| {
            let a = FRAC_PI_2 * f64::from(i) / 8.0 * 0.80;
            plan(r * a.cos())
                .iter()
                .map(|p| {
                    v3(
                        p.x,
                        y0 + hd * 0.49 + a.sin() / (FRAC_PI_2 * 0.8).sin() * hd * 0.43,
                        p.y,
                    )
                })
                .collect()
        })
        .collect();
    m.tint = 1.0;
    for q in rows.windows(2) {
        for i in 0..8 {
            let k = (i + 1) % 8;
            m.once(
                sheet(&[q[0][i], q[0][k]], &[q[1][i], q[1][k]], 0.05),
                Stuff::Slate,
            );
        }
    }
    m.tint = tone::WALL;
    m.once(
        shifted(
            pedestal(r * 0.42, hd * 0.12, r * 0.42),
            DVec3::Y * (y0 + hd * 0.88),
        ),
        STAFF,
    );
    m
}

/// One wing: groups of arches with pavilions between, from X = 0 to `len`, wall plane at Z = 0.
fn wing(s: &AgricultureSpec, l: &Lay, len: f64, groups: u32) -> (BuildingModel, Vec<[f64; 2]>) {
    let f = l.f;
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let bay = (len - f64::from(groups - 1) * s.pavilion) / f64::from(groups * s.arches);
    let g = bay * f64::from(s.arches);
    let mut group = BuildingModel {
        bears: true,
        ..Default::default()
    };
    arches(&mut group, l, bay, s.arches);
    // low attic: a pair of latticed windows over each arch
    let (y0, y1) = (l.top, l.low);
    let h = y1 - y0;
    let (ww, wh) = (5.6 * f, h * 0.46);
    let yw = y0 + h * 0.33;
    let mut holes = Vec::new();
    for i in 0..s.arches {
        for e in [-1.0, 1.0] {
            let x = bay * (f64::from(i) + 0.5) + e * 4.3 * f;
            holes.push([x - ww * 0.5, x + ww * 0.5, yw, yw + wh]);
        }
    }
    sheets(
        &mut group,
        [0.0, g],
        [y0, y1 - 0.9 * f],
        -0.7,
        0.4,
        &holes,
        v2(2.6, 1.5),
        0.004,
    );
    group.bears = false;
    let lat = group.shape(lattice(ww, wh), Stuff::PaintedWood);
    let q = group.shape(field(ww + 0.5, wh + 0.5, 0.13), STAFF);
    for o in &holes {
        let mid = v3((o[0] + o[1]) * 0.5, (o[2] + o[3]) * 0.5, 0.0);
        group.stand(lat, mid - DVec3::Z * 0.85, 0.0);
        group.stand(q, mid - DVec3::Z * 0.70, 0.0);
    }
    let strip = group.shape(
        soft_box(
            v3(-1.6 * f, 0.0, -0.02),
            v3(1.6 * f, h - 1.0 * f, 0.16),
            0.006,
        ),
        STAFF,
    );
    for i in 1..s.arches {
        group.stand(strip, v3(bay * f64::from(i), y0, -0.70), 0.0);
    }
    let base = [
        v2(0.22, 0.0),
        v2(0.22, h * 0.16),
        v2(0.12, h * 0.21),
        v2(0.0, h * 0.23),
    ];
    rail(
        &mut group,
        &[v3(0.0, y0, -0.7), v3(g, y0, -0.7)],
        false,
        &solid(&base, 0.02),
        3.0,
    );
    let mut at = Vec::new();
    for i in 0..groups {
        at.push((v3((g + s.pavilion) * f64::from(i), 0.0, 0.0), 0.0));
    }
    repeat(&mut m, &group, &at);
    let mut pav = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let (w, fwd) = (s.pavilion, 2.0 * f);
    pavilion(&mut pav, l, w, &[-w * 0.335, w * 0.335], fwd);
    // stepped base of the group of animals, empty
    for i in 0..3 {
        let k = f64::from(i);
        pav.bears = true;
        shell_box(
            &mut pav,
            v3(-w * (0.46 - 0.05 * k), y0 + 2.2 * f * k, -2.0),
            v3(
                w * (0.46 - 0.05 * k),
                y0 + 2.2 * f * (k + 1.0),
                fwd - 0.2 - 0.7 * k * f,
            ),
            0.2,
            STAFF,
        );
    }
    sheets(
        &mut pav,
        [-w * 0.5, w * 0.5],
        [y0, y1 - 0.9 * f],
        -0.7,
        0.4,
        &[],
        v2(2.6, 1.5),
        0.004,
    );
    for e in [-1.0, 1.0] {
        pav.once(
            soft_box(
                v3((e * w * 0.5).min(e * (w * 0.5 - 0.5)), l.floor, -0.9),
                v3((e * w * 0.5).max(e * (w * 0.5 - 0.5)), l.beam, fwd - 0.45),
                0.0,
            ),
            STAFF,
        );
    }
    let mut at = Vec::new();
    let mut fwds = Vec::new();
    for i in 1..groups {
        let x = g * f64::from(i) + s.pavilion * (f64::from(i) - 0.5);
        at.push((v3(x, 0.0, 0.0), 0.0));
        fwds.push([x - w * 0.5, x + w * 0.5]);
    }
    repeat(&mut m, &pav, &at);
    entab(
        &mut m,
        &[v3(0.0, y1 - 1.0 * f, -0.7), v3(len, y1 - 1.0 * f, -0.7)],
        false,
        &Entab {
            dentils: false,
            ..attic_cornice(1.0 * f)
        },
    );
    m.bears = true;
    // small ornaments on the attic and the roof behind
    tiles(
        &mut m,
        v3(0.0, y1 - 0.09, -4.3),
        v3(len, y1 - 0.02, -1.05),
        v3(2.4, 1.0, 2.0),
        Stuff::Lead,
    );
    (m, fwds)
}

/// Builds the Agricultural Building: north front, side fronts, dome and corner domes.
pub fn agricultural_building(s: &AgricultureSpec) -> Result<BuildingModel, ClassicalError> {
    s.check()?;
    let f = s.f();
    let beam = s.floor + s.column;
    let l = Lay {
        f,
        floor: s.floor,
        beam,
        top: s.cornice,
        low: s.cornice + 14.0 * f,
        high: s.cornice + 19.0 * f,
        d: s.diameter,
    };
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let e = Entab {
        brackets: 2.05 * f,
        back: 0.8,
        projection: (s.cornice - beam) * 0.42,
        ..Entab::corinthian(s.cornice - beam, l.d)
    };
    let hx = s.length * 0.5;
    let hc = s.centre * 0.5;
    let out = 3.5 * f;

    // ---- wings of the front and of the sides ----
    let len = s.wing();
    let (w, fwds) = wing(s, &l, len, s.groups);
    repeat(
        &mut m,
        &w,
        &[(v3(hc, 0.0, 0.0), 0.0), (v3(-hc - len, 0.0, 0.0), 0.0)],
    );
    let deep = s.depth - 2.0 * s.corner;
    let groups = ((deep + s.pavilion) / (s.bay(len) * f64::from(s.arches) + s.pavilion))
        .round()
        .max(1.0) as u32;
    let (sw, sfwds) = wing(s, &l, deep, groups);
    let z0 = out - s.corner;
    repeat(
        &mut m,
        &sw,
        &[
            (v3(hx - out, 0.0, z0), FRAC_PI_2),
            (v3(-hx + out, 0.0, z0 - deep), -FRAC_PI_2),
        ],
    );
    let c = corner(s, &l);
    let cz = out - s.corner * 0.5;
    let cx = hx - s.corner * 0.5;
    repeat(
        &mut m,
        &c,
        &[
            (v3(cx, 0.0, cz), 0.0),
            (v3(-cx, 0.0, cz), 0.0),
            (v3(cx, 0.0, cz - s.corner - deep), 0.0),
            (v3(-cx, 0.0, cz - s.corner - deep), 0.0),
        ],
    );

    // ---- centre: side pavilions, recesses, portico ----
    let pw = 27.0 * f;
    let px = hc - 1.0 * f - pw * 0.5;
    let mut p = BuildingModel {
        bears: true,
        ..Default::default()
    };
    pavilion(&mut p, &l, pw, &[-8.25 * f, 8.25 * f], out);
    attic(
        &mut p,
        [-pw * 0.5 + 0.2, pw * 0.5 - 0.2],
        [l.top, l.high],
        out - 0.35,
        1,
        &[-8.0 * f, 8.0 * f],
        f,
    );
    for i in 0..3 {
        let k = f64::from(i);
        p.bears = true;
        shell_box(
            &mut p,
            v3(
                -pw * (0.42 - 0.05 * k),
                l.high - 0.04 + 1.1 * f * k,
                -9.0 * f,
            ),
            v3(
                pw * (0.42 - 0.05 * k),
                l.high - 0.04 + 1.1 * f * (k + 1.0),
                out - 1.5 * f - 0.9 * k * f,
            ),
            0.15,
            STAFF,
        );
    }
    repeat(
        &mut m,
        &p,
        &[(v3(px, 0.0, 0.0), 0.0), (v3(-px, 0.0, 0.0), 0.0)],
    );
    // portico: four free columns, two rows of pilasters on its side walls
    let zp = out + 5.5 * f;
    let neck = l.d * 5.0 / 12.0;
    let ax = [-33.5 * f, -12.5 * f, 12.5 * f, 33.5 * f];
    let col = staff_column(
        &mut m,
        &Shaft {
            order: Order::Corinthian,
            d: l.d,
            height: s.column,
            filled: 0.0,
            flutes: 24,
        },
    );
    for x in ax {
        set_column(&mut m, &col, v3(x, s.floor, zp), 0.0);
    }
    let half = 33.5 * f + neck;
    let zf = zp + neck;
    let (inn, deepp) = (px - pw * 0.5, 20.0 * f);
    // recess beside the portico and the side walls of the porch
    for e in [-1.0f64, 1.0] {
        let (a, b) = (
            (e * (half - 0.9)).min(e * inn),
            (e * (half - 0.9)).max(e * inn),
        );
        sheets(
            &mut m,
            [a, b],
            [s.floor, beam],
            out - 1.6 * f,
            0.5,
            &[],
            v2(2.4, 1.5),
            0.004,
        );
        let x = e * (half - 0.9);
        tiles(
            &mut m,
            v3(x.min(x + e * 0.3), s.floor, out - 1.6 * f - deepp),
            v3(x.max(x + e * 0.3), beam, out - 1.6 * f - 0.5),
            v3(1.0, 1.5, 3.0),
            STAFF,
        );
        let q = staff_pilaster(
            &mut m,
            Order::Corinthian,
            l.d * 0.9,
            0.3 * l.d,
            s.column,
            7,
            0.0,
        );
        for k in 0..2 {
            stand_column(
                &mut m,
                &q,
                v3(x, s.floor, out - (5.5 + 10.0 * f64::from(k)) * f),
                if e > 0.0 { -FRAC_PI_2 } else { FRAC_PI_2 },
                DVec3::ONE,
            );
        }
        // second column behind the outer ones
        set_column(&mut m, &col, v3(e * 33.5 * f, s.floor, zp - 11.0 * f), 0.0);
    }
    // back wall of the porch: a great arched door, two framed doors
    let zb = out - 1.6 * f - deepp;
    let hw = half - 0.9;
    let (r, spring) = (10.2 * f, s.floor + 32.5 * f);
    m.tint = tone::INNER;
    arch_wall(
        &mut m,
        [-r - 2.0 * f, r + 2.0 * f],
        [s.floor, beam],
        zb,
        0.5,
        0.0,
        spring,
        r,
        1.7 * f,
        21,
    );
    for e in [-1.0f64, 1.0] {
        let (a, b) = (
            (e * (r + 2.0 * f)).min(e * hw),
            (e * (r + 2.0 * f)).max(e * hw),
        );
        sheets(
            &mut m,
            [a, b],
            [s.floor, beam],
            zb,
            0.5,
            &[],
            v2(2.4, 1.5),
            0.004,
        );
        let x = (a + b) * 0.5;
        m.once(
            shifted(
                surround(8.0 * f, 17.0 * f, 0.36),
                v3(x, s.floor + 7.5 * f, zb),
            ),
            STAFF,
        );
        m.once(
            shifted(
                hood(5.6 * f, Hood::Triangular),
                v3(x, s.floor + 25.5 * f, zb),
            ),
            STAFF,
        );
        m.block(
            v3(x - 4.0 * f, s.floor + 7.5 * f, zb - 0.02),
            v3(x + 4.0 * f, s.floor + 24.5 * f, zb + 0.04),
            0.0,
            Stuff::PaintedWood,
        );
    }
    sash(
        &mut m,
        v3(0.0, s.floor, zb - 0.35),
        2.0 * r,
        32.5 * f + r,
        [5, 7],
        0.12,
        true,
    );
    let band = Entab {
        architrave: 1.4 * f,
        frieze: 1.8 * f,
        cornice: 1.8 * f,
        projection: 1.2 * f,
        d: 1.0,
        back: 0.3,
        dentils: false,
        brackets: 0.0,
        crown: Crown::Plain,
        cast: 3.0,
    };
    entab(
        &mut m,
        &[
            v3(-r, spring - 5.0 * f, zb + 0.1),
            v3(r, spring - 5.0 * f, zb + 0.1),
        ],
        false,
        &band,
    );
    // ceiling of the porch in three sunk fields
    m.bears = true;
    tiles(
        &mut m,
        v3(-half + 0.5, beam + e.architrave, zb - 0.4),
        v3(half - 0.5, beam + e.architrave + 0.06, zf - 0.6),
        v3(3.0, 1.0, 3.0),
        STAFF,
    );
    m.bears = false;
    for (x, w) in [(-23.0 * f, 17.0 * f), (0.0, 21.0 * f), (23.0 * f, 17.0 * f)] {
        for z in [zp - 6.6 * f, zp - 19.8 * f] {
            m.once(
                shifted(
                    moved(
                        field(w, 13.0 * f, 0.4),
                        DMat3::from_rotation_x(FRAC_PI_2),
                        DVec3::ZERO,
                    ),
                    v3(x, beam + e.architrave, z),
                ),
                STAFF,
            );
        }
    }
    m.bears = true;
    m.once(
        soft_box(
            v3(-hw, beam, zb - 0.5),
            v3(hw, beam + e.architrave, zb),
            0.0,
        ),
        STAFF,
    );
    for x in [-12.5 * f, 12.5 * f] {
        m.once(
            soft_box(
                v3(x - neck, beam, zb),
                v3(x + neck, beam + e.architrave + 0.02, zf - 0.8),
                0.01,
            ),
            STAFF,
        );
    }
    m.tint = tone::WALL;

    // ---- the entablature all round, broken forward with the walls ----
    let mut line: Vec<(f64, f64)> = vec![(-hx + s.corner, out), (-hx + s.corner, 0.0)];
    let put_wing = |line: &mut Vec<(f64, f64)>, x0: f64, fw: &[[f64; 2]]| {
        for q in fw {
            line.extend([
                (x0 + q[0], 0.0),
                (x0 + q[0], 2.0 * f),
                (x0 + q[1], 2.0 * f),
                (x0 + q[1], 0.0),
            ]);
        }
    };
    put_wing(&mut line, -hc - len, &fwds);
    let po = px + pw * 0.5;
    line.extend([
        (-po, 0.0),
        (-po, out),
        (-inn, out),
        (-inn, out - 1.6 * f),
        (-half, out - 1.6 * f),
        (-half, zf),
    ]);
    line.extend([
        (half, zf),
        (half, out - 1.6 * f),
        (inn, out - 1.6 * f),
        (inn, out),
        (po, out),
        (po, 0.0),
    ]);
    put_wing(&mut line, hc, &fwds);
    line.extend([(hx - s.corner, 0.0), (hx - s.corner, out), (hx, out)]);
    // east side back to the south, then round: the back is plain
    let sx = hx - out;
    let zs = z0;
    line.push((hx, zs));
    line.push((sx, zs));
    for q in &sfwds {
        line.extend([
            (sx, zs - q[0]),
            (sx + 2.0 * f, zs - q[0]),
            (sx + 2.0 * f, zs - q[1]),
            (sx, zs - q[1]),
        ]);
    }
    let zc = zs - deep;
    line.extend([
        (sx, zc),
        (hx, zc),
        (hx, zc - s.corner),
        (hx - s.corner, zc - s.corner),
    ]);
    // the long south wall was never seen from the court: plain sheets and a plain cornice
    let zw = zc - s.corner + out;
    let plain = Entab {
        dentils: false,
        brackets: 0.0,
        cast: 4.8,
        ..e
    };
    entab(
        &mut m,
        &[v3(hx - s.corner, beam, zw), v3(-hx + s.corner, beam, zw)],
        false,
        &plain,
    );
    let mut x = -hx + s.corner;
    while x < hx - s.corner - 0.01 {
        let x1 = (x + 6.1).min(hx - s.corner);
        tiles(
            &mut m,
            v3(x, s.floor, zw),
            v3(x1, beam, zw + 0.3),
            v3(3.1, 1.6, 1.0),
            STAFF,
        );
        m.once(
            soft_box(
                v3(x, s.cornice, zw + 0.3),
                v3(x1 - 0.003, l.low, zw + 0.7),
                0.004,
            ),
            STAFF,
        );
        x = x1;
    }
    let first = line.len();
    line.extend([
        (-hx + s.corner, zc - s.corner),
        (-hx, zc - s.corner),
        (-hx, zc),
        (-sx, zc),
    ]);
    for q in sfwds.iter().rev() {
        line.extend([
            (-sx, zs - q[1]),
            (-sx - 2.0 * f, zs - q[1]),
            (-sx - 2.0 * f, zs - q[0]),
            (-sx, zs - q[0]),
        ]);
    }
    line.extend([(-sx, zs), (-hx, zs), (-hx, out)]);
    // one way from the south-west corner round the west, north and east sides
    line.rotate_left(first);
    let ring: Vec<DVec3> = line.iter().map(|&(x, z)| v3(x, beam, z)).collect();
    entab(&mut m, &ring, false, &e);
    m.tint = tone::CARVED;
    let run = Run::new(
        ring.iter()
            .map(|p| *p + DVec3::Y * (e.architrave + e.frieze * 0.78))
            .collect(),
        false,
    );
    let g = garland(&mut m, 2.9 * f, e.frieze * 0.46);
    for (p, o, _) in teeth(&run, 3.6 * f, 0.0) {
        if p.z > z0 {
            m.stand(g, p, o.x.atan2(o.z));
        }
    }
    m.tint = tone::WALL;

    // ---- attic of the portico, gable, centre block, dome ----
    let za = zf - 0.35;
    m.bears = true;
    attic(
        &mut m,
        [-half + 0.1, half - 0.1],
        [l.top, l.high],
        za,
        3,
        &ax,
        f,
    );
    let ch = 1.7 * f;
    for e in [-1.0f64, 1.0] {
        let x = e * (half - 0.1);
        tiles(
            &mut m,
            v3(x.min(x - e * 0.4), l.top, -12.0 * f),
            v3(x.max(x - e * 0.4), l.high, za - 0.45),
            v3(1.0, 1.5, 2.6),
            STAFF,
        );
        let (a, b) = ((e * half).min(e * inn), (e * half).max(e * inn));
        sheets(
            &mut m,
            [a, b],
            [l.top, l.high],
            out - 2.4 * f,
            0.4,
            &[],
            v2(2.6, 1.5),
            0.004,
        );
    }
    let po2 = po - 0.2;
    let (zi, zq) = (out - 0.35, out - 2.4 * f);
    let hh = half - 0.1;
    entab(
        &mut m,
        &[
            v3(-po2, l.high - ch, -10.0 * f),
            v3(-po2, l.high - ch, zi),
            v3(-inn - 0.2, l.high - ch, zi),
            v3(-inn - 0.2, l.high - ch, zq),
            v3(-hh, l.high - ch, zq),
            v3(-hh, l.high - ch, za),
            v3(hh, l.high - ch, za),
            v3(hh, l.high - ch, zq),
            v3(inn + 0.2, l.high - ch, zq),
            v3(inn + 0.2, l.high - ch, zi),
            v3(po2, l.high - ch, zi),
            v3(po2, l.high - ch, -10.0 * f),
        ],
        false,
        &attic_cornice(ch),
    );
    m.bears = true;
    tiles(
        &mut m,
        v3(-po2 + 0.3, l.high - 0.10, -10.0 * f),
        v3(po2 - 0.3, l.high - 0.03, zq - 0.3),
        v3(2.4, 1.0, 2.4),
        Stuff::Lead,
    );
    tiles(
        &mut m,
        v3(-hh + 0.3, l.high - 0.10, zq - 0.3),
        v3(hh - 0.3, l.high - 0.03, za - 0.4),
        v3(2.4, 1.0, 2.4),
        Stuff::Lead,
    );
    let gd = l.d * 0.55;
    let pitch = 17.2 / 38.0;
    let ridge = pediment(
        &mut m,
        &PedimentSpec {
            order: Order::Corinthian,
            diameter: gd,
            half: hh,
            pitch,
            front: za,
            foot: l.high,
            back: 0.5,
            stone: 2.6,
            stuff: STAFF,
        },
    );
    // roof behind the gable
    let at = |t: f64, z: f64| {
        v3(
            t * (hh - 0.2),
            l.high + (1.0 - t.abs()) * (ridge - l.high - 0.35 * f),
            z,
        )
    };
    let (ga, gb) = (za - 0.6, -12.0 * f);
    for e in [-1.0, 1.0] {
        for i in 0..4 {
            for k in 0..3 {
                let t = |i: i32| e * (1.0 - f64::from(i) / 4.0);
                let z = |k: i32| ga + (gb - ga) * f64::from(k) / 3.0;
                m.once(
                    sheet(
                        &[at(t(i), z(k)), at(t(i), z(k + 1))],
                        &[at(t(i + 1), z(k)), at(t(i + 1), z(k + 1))],
                        0.05,
                    ),
                    Stuff::Slate,
                );
            }
        }
        // back of the gable
        for k in 0..4 {
            let t = |k: i32| e * f64::from(k) / 4.0;
            let (a, b) = (at(t(k), gb), at(t(k + 1), gb));
            m.once(
                sheet(
                    &[v3(a.x, l.high, gb), v3(b.x, l.high, gb)],
                    &[v3(a.x, l.high, gb - 0.12), v3(b.x, l.high, gb - 0.12)],
                    0.04,
                ),
                STAFF,
            );
        }
    }
    let tri = m.shape(pedestal(3.0 * f, 2.6 * f, 3.0 * f), STAFF);
    for e in [-1.0, 1.0] {
        m.stand(
            tri,
            v3(e * (hh - 0.4 * f), l.high + 1.4 * f, za - 0.6 * f),
            0.0,
        );
    }
    m.stand(tri, v3(0.0, ridge - 0.3 * f, za - 0.3 * f), 0.0);
    // walls of the centre block over the wings, all round
    let zc = out - hc;
    m.bears = true;
    for e in [-1.0f64, 1.0] {
        let x = e * po2;
        tiles(
            &mut m,
            v3(x.min(x - e * 0.4), l.top - 0.5, out - s.centre),
            v3(x.max(x - e * 0.4), l.high - 0.05, out - 1.0),
            v3(1.0, 1.5, 2.6),
            STAFF,
        );
        tiles(
            &mut m,
            v3((e * (hc - 0.4)).min(e * hc), 0.0, -1.0),
            v3((e * (hc - 0.4)).max(e * hc), l.top, 0.0),
            v3(1.0, 1.5, 2.0),
            STAFF,
        );
    }
    tiles(
        &mut m,
        v3(-po2, l.top - 0.5, out - s.centre),
        v3(po2, l.high - 0.05, out - s.centre + 0.4),
        v3(2.6, 1.5, 1.0),
        STAFF,
    );
    // tin deck of the block, open over the rotunda
    let (da, db) = (
        v2(-po2 + 0.2, out - s.centre + 0.2),
        v2(po2 - 0.2, -9.9 * f),
    );
    let n = ((db - da) / 1.8).round();
    let step = (db - da) / n;
    let deck = m.shape(
        soft_box(
            v3(-step.x * 0.5, -0.05, -step.y * 0.5),
            v3(step.x * 0.5, 0.0, step.y * 0.5),
            0.0,
        ),
        Stuff::Lead,
    );
    for i in 0..n.x as i32 {
        for k in 0..n.y as i32 {
            let c = da + step * (v2(f64::from(i), f64::from(k)) + 0.5);
            if c.distance(v2(0.0, zc)) > s.drum * 0.5 + 0.2 {
                m.stand(deck, v3(c.x, l.low, c.y), 0.0);
            }
        }
    }
    let shell = central_dome(&mut m, s, &l, v3(0.0, 0.0, zc));

    // ---- plinth, steps, low walls before the wings ----
    let terrace = 7.0 * f;
    m.bears = true;
    let mut x = -hx - 1.0;
    let slab = 2.4;
    let front = |x: f64| {
        if x > -hc && x < hc {
            zf + 3.0 * f
        } else {
            out + terrace
        }
    };
    while x < hx + 0.9 {
        let x1 = (x + slab).min(hx + 1.0);
        let z1 = front((x + x1) * 0.5);
        tiles(
            &mut m,
            v3(x, s.floor - 0.10, -4.25),
            v3(x1, s.floor, z1),
            v3(3.0, 1.0, 2.4),
            STAFF,
        );
        tiles(
            &mut m,
            v3(x, 0.0, z1 - 0.2),
            v3(x1, s.floor - 0.10, z1),
            v3(3.0, 2.0, 1.0),
            STAFF,
        );
        // piers of the terrace
        for z in [out + 0.4, z1 - 1.0] {
            m.once(
                soft_box(
                    v3(x - 0.13, 0.0, z - 0.13),
                    v3(x + 0.13, s.floor - 0.10, z + 0.13),
                    0.01,
                ),
                Stuff::Timber,
            );
        }
        x = x1;
    }
    for e in [-1.0f64, 1.0] {
        let (a, z) = (e * hc, [out + terrace, zf + 3.0 * f - 0.2]);
        tiles(
            &mut m,
            v3(a.min(a - e * 0.2), 0.0, z[0].min(z[1])),
            v3(a.max(a - e * 0.2), s.floor - 0.10, z[0].max(z[1])),
            v3(1.0, 2.0, 3.0),
            STAFF,
        );
        let x = e * (hx + 0.6);
        let z = [out - s.depth - 0.6, -4.25];
        tiles(
            &mut m,
            v3(x.min(x - e * 6.4), s.floor - 0.10, z[0]),
            v3(x.max(x - e * 6.4), s.floor, z[1]),
            v3(2.4, 1.0, 3.0),
            STAFF,
        );
        tiles(
            &mut m,
            v3(x.min(x - e * 0.2), 0.0, z[0]),
            v3(x.max(x - e * 0.2), s.floor - 0.10, out + terrace - 0.2),
            v3(1.0, 2.0, 3.0),
            STAFF,
        );
    }
    tiles(
        &mut m,
        v3(-hx - 0.6, 0.0, zw - 0.2),
        v3(hx + 0.6, s.floor, zw + 0.1),
        v3(3.0, 1.2, 1.0),
        STAFF,
    );
    let n = (s.floor / 0.152).round().max(2.0) as u32;
    let mut st = BuildingModel {
        bears: true,
        ..Default::default()
    };
    flight(
        &mut st,
        DVec3::ZERO,
        s.centre * 0.985,
        s.floor,
        n,
        0.36,
        STAFF,
    );
    repeat(&mut m, &st, &[(v3(0.0, s.floor, zf + 3.0 * f), 0.0)]);
    m.bears = false;
    for e in [-1.0f64, 1.0] {
        let (a, b) = (
            (e * (hc + 1.6)).min(e * (hx + 0.7)),
            (e * (hc + 1.6)).max(e * (hx + 0.7)),
        );
        let run = Run::new(
            vec![
                v3(a, s.floor, out + terrace - 0.25),
                v3(b, s.floor, out + terrace - 0.25),
            ],
            false,
        );
        let n = (run.length() / (12.4 * f)).round();
        let posts: Vec<f64> = (0..=n as usize)
            .map(|i| 0.5 + (run.length() - 1.0) * i as f64 / n)
            .collect();
        balustrade(
            &mut m,
            &run,
            &posts,
            &BalustradeSpec {
                height: 1.05,
                post: 0.9,
                thick: 0.36,
                pitch: 0.29,
                stuff: STAFF,
            },
        );
        // cheek of the great steps
        let x = e * (hc * 0.985 + 0.55);
        m.bears = true;
        m.once(
            shifted(
                pedestal(1.1, s.floor + 0.5, f64::from(n as u32).min(14.0) * 0.36),
                v3(x, 0.0, zf + 3.0 * f + 2.6),
            ),
            STAFF,
        );
        m.bears = false;
    }
    let pots = agave_pot(&mut m, 0.6);
    for e in [-1.0, 1.0] {
        put(
            &mut m,
            &pots,
            v3(e * (hc * 0.985 + 0.55), s.floor + 0.5, zf + 3.0 * f + 2.6),
            0.0,
        );
        // staffs and flags along the attic
        let bay = s.bay(len);
        for i in 1..s.groups * s.arches {
            let g = i / s.arches;
            if i % s.arches == 0 {
                continue;
            }
            let x = hc + bay * f64::from(i) + s.pavilion * f64::from(g);
            flag(
                &mut m,
                v3(e * x, l.low - 0.05, -1.6),
                15.0 * f,
                8.5 * f,
                [1.0, 2.0, 4.0, 3.0, 1.0, 5.0, 2.0][(i as usize) % 7],
                -0.5,
            );
        }
        flag(
            &mut m,
            v3(e * px, l.high + 3.0 * f, -6.0 * f),
            28.0 * f,
            13.0 * f,
            1.0,
            -0.5,
        );
    }
    // ---- all that was plaster on a frame: here are the frame and the halls ----
    hang_staff(&mut m);
    crossing(
        &mut m,
        s,
        &Plan {
            f,
            low: l.low,
            high: l.high,
            gallery: s.floor + 28.5 * f,
            dome: v3(0.0, 0.0, zc),
            shell,
            block: po2,
            porch: zb,
            back: out - s.centre,
            door: hw,
            half: hx - out - 4.25,
            north: -4.25,
            south: zw + 0.85,
        },
    )?;
    let mut w = Works::new(&mut m);
    let q = s.corner * 0.5 - 0.95;
    let a = s.corner * 0.5 * 0.40;
    let y = [
        0.0,
        s.floor + 14.0 * f,
        s.floor + 28.5 * f,
        beam,
        l.high - 0.12,
    ];
    for (x, z) in [
        (cx, cz),
        (-cx, cz),
        (cx, cz - s.corner - deep),
        (-cx, cz - s.corner - deep),
    ] {
        w.cage(
            v3(x, 0.0, z),
            0.0,
            &[-q, -a, a, q],
            &[-q, -a, a, q],
            &y,
            0.30,
        );
        let top = l.high + 2.6 * f + (s.corner_dome - l.high - 2.6 * f) * 0.86;
        w.cage(
            v3(x, 0.0, z),
            0.0,
            &[-a, a],
            &[-a, a],
            &[0.0, y[1], y[2], y[3], y[4], y[4] + (top - y[4]) * 0.55, top],
            0.24,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn court_agriculture_has_its_published_measures() {
        let s = AgricultureSpec::default();
        let m = agricultural_building(&s).unwrap();
        println!(
            "{} pieces, {} shapes, {} triangles",
            m.pieces.len(),
            m.shapes.len(),
            m.triangles(0)
        );
        assert!(m.pieces.len() <= crate::demolish::MOST);
        crate::demolish::demolishable(&m).unwrap();
        let near = |a: f64, b: f64| (a / b - 1.0).abs() < 0.02;
        let (lo, hi) = m.bounds().unwrap();
        assert!(near((hi.x - lo.x) / FT, 806.0), "{}", (hi.x - lo.x) / FT);
        assert!(near((hi.z - lo.z) / FT, 526.0) || (hi.z - lo.z) / FT > 500.0);
        // the crown ring of the dome closes at 150 ft, with the pedestal of Diana on it
        let mut d = BuildingModel::default();
        let f = s.f();
        let l = Lay {
            f,
            floor: s.floor,
            beam: s.floor + s.column,
            top: s.cornice,
            low: s.cornice + 14.0 * f,
            high: s.cornice + 19.0 * f,
            d: s.diameter,
        };
        central_dome(&mut d, &s, &l, DVec3::ZERO);
        assert!(
            near(d.bounds().unwrap().1.y / FT, 151.0),
            "{}",
            d.bounds().unwrap().1.y / FT
        );
        assert_no_loose_pieces("agriculture", &m, 0.0);
        assert_eq!(m, agricultural_building(&s).unwrap());
    }

    #[test]
    fn court_agriculture_changes_size() {
        let s = AgricultureSpec::default();
        for k in [0.6, 1.4] {
            let t = AgricultureSpec {
                length: s.length * k,
                depth: s.depth * k,
                cornice: s.cornice * k,
                column: s.column * k,
                diameter: s.diameter * k,
                floor: s.floor * k,
                centre: s.centre * k,
                drum: s.drum * k,
                dome: s.dome * k,
                corner: s.corner * k,
                corner_dome: s.corner_dome * k,
                pavilion: s.pavilion * k,
                ..s
            };
            let n = agricultural_building(&t).unwrap().pieces.len();
            assert!(n < crate::demolish::MOST, "{k}: {n}");
        }
        assert!(agricultural_building(&AgricultureSpec { length: 1.0, ..s }).is_err());
    }
}
