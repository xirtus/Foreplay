// SPDX-License-Identifier: MPL-2.0
//! Paris: the Arc de Triomphe de l'Étoile (`foreplay-polyamour::city_arc`).
//!
//! Licensed under `MPL-2.0`.
//!
//! [`arc_de_triomphe`]: Chalgrin's arch, built 1806-36. Published sizes (English Wikipedia,
//! "Arc de Triomphe"; Centre des monuments nationaux, visitor sheet "Arc de triomphe de l'Étoile"):
//! 49.54 m high, 44.82 m wide, 22.21 m deep; the great vault 29.19 m high (the CMN sheet gives
//! 29.42 m) and 14.62 m wide; the transverse vaults 18.68 m high and 8.44 m wide; a frieze of the
//! entablature 2.12 m high; 30 shields with the names of victories on the attic; coffered vaults
//! with rosettes; the upper reliefs 3.96 m high, the two on the ends 17.26 m long; the groups on
//! the piers about 11.6 m high and 6 m wide; 284 steps to the terrace; 36,695 m³ of stone and
//! rubble from the Château-Landon quarries (Seine-et-Marne), a hard pale limestone.
//!
//! Estimated from photographs and stated here: the cornice standing 1.1 m out from the faces
//! (so that 44.82 by 22.21 m is the outline over the cornice), the architrave 0.6 and the cornice
//! 1.15 times the frieze, the top of the main cornice at 37.0 m, the bands at the springing of
//! both vaults, the shields 1.7 m across, coursing of 0.55 m and stones of about 1.6 m.
//!
//! Honest placeholders: the four great groups (Rude's "Départ des volontaires", Cortot's
//! "Triomphe de 1810", Etex's "Résistance" and "Paix") stand on their real pedestals as a high
//! relief of four large figure silhouettes under a winged one, cut as thick flat slabs, not as
//! statues. The six upper reliefs, the "Grande Frise" and Pradier's Fames in the spandrels are
//! low-relief figures cut from the same simple silhouettes; the names of battles and generals
//! on the inner faces, the masks of the attic and the trophies are left out. The great arch faces +Z (towards the Champs-Élysées); Y = 0 is the paving.

use crate::building_model::{BuildingModel, Storey, Stuff};
use crate::building_pieces::PieceMesh;
use crate::building_trim::{cornice_profile, join, lathe, plate, soft_box};
use crate::city_street::Dice;
use crate::classical::{ClassicalError, check_count, check_size, run_profile, v2, v3};
use crate::classical_run::{Run, modillion};
use crate::classical_wall::{AshlarSpec, Blocks, Face, ashlar};
use crate::roman_arch::{
    ArcadeSpec, ArchRing, BarrelSpec, Cell, Coffer, arcade_bay, barrel_vault, wall_bay,
};
use bevy_math::{DMat3, DQuat, DVec2, DVec3};
use std::f64::consts::{PI, TAU};

/// Sizes in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArcSpec {
    /// Over the cornice, along the great arch's face, and through it.
    pub width: f64,
    pub depth: f64,
    /// Paving to the top of the attic.
    pub height: f64,
    /// The great arch and the transverse arches: clear width and height to the crown.
    pub main: DVec2,
    pub side: DVec2,
    /// Top of the main cornice, where the attic starts.
    pub cornice: f64,
    /// Height of the frieze of the entablature.
    pub frieze: f64,
    /// How far the cornice stands out from the faces.
    pub overhang: f64,
    /// Shields on the attic of each front and each end.
    pub shields: [u32; 2],
    /// Height of a course of stone.
    pub course: f64,
    pub stuff: Stuff,
}

impl Default for ArcSpec {
    fn default() -> Self {
        Self {
            width: 44.82,
            depth: 22.21,
            height: 49.54,
            main: v2(14.62, 29.19),
            side: v2(8.44, 18.68),
            cornice: 37.0,
            frieze: 2.12,
            overhang: 1.1,
            shields: [10, 5],
            course: 0.55,
            stuff: Stuff::Limestone,
        }
    }
}

/// Lines that follow from the spec.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArcPlan {
    /// Half lengths of the faces of the body, under the cornice.
    pub hx: f64,
    pub hz: f64,
    /// Width of a pier on the fronts.
    pub pier: f64,
    /// Springing lines of the great and the transverse vaults.
    pub main_spring: f64,
    pub side_spring: f64,
    /// Foot of the architrave, foot and top of the frieze, foot of the cornice.
    pub entablature: f64,
    pub frieze: [f64; 2],
    pub cornice: f64,
}

impl ArcSpec {
    pub fn plan(&self) -> ArcPlan {
        let (hx, hz) = (
            self.width * 0.5 - self.overhang,
            self.depth * 0.5 - self.overhang,
        );
        let f = self.frieze;
        let crown = 1.15 * f;
        let fr = [self.cornice - crown - f, self.cornice - crown];
        ArcPlan {
            hx,
            hz,
            pier: hx - self.main.x * 0.5,
            main_spring: self.main.y - self.main.x * 0.5,
            side_spring: self.side.y - self.side.x * 0.5,
            entablature: fr[0] - 0.6 * f,
            frieze: fr,
            cornice: fr[1],
        }
    }
    fn check(&self) -> Result<(), ClassicalError> {
        check_size("course", self.course, 0.25, 1.2)?;
        check_size("overhang", self.overhang, 0.2, 3.0)?;
        check_size("depth", self.depth, 8.0, 60.0)?;
        check_size("width", self.width, self.depth, 120.0)?;
        let (hx, hz) = (
            self.width * 0.5 - self.overhang,
            self.depth * 0.5 - self.overhang,
        );
        check_size(
            "width of the great arch",
            self.main.x,
            2.0,
            2.0 * hx - 2.0 * self.side.x,
        )?;
        check_size(
            "width of the transverse arches",
            self.side.x,
            1.5,
            2.0 * hz - 4.0,
        )?;
        let p = self.plan();
        check_size("frieze", self.frieze, 0.4, 6.0)?;
        check_size(
            "height of the transverse arches",
            self.side.y,
            self.side.x * 0.5 + 2.0,
            p.main_spring - 1.2,
        )?;
        check_size(
            "height of the great arch",
            self.main.y,
            self.main.x * 0.5 + self.side.y - self.side.x * 0.5 + 1.2,
            p.entablature - 1.0,
        )?;
        check_size(
            "cornice",
            self.cornice,
            self.main.y * 1.04 + 2.75 * self.frieze,
            self.height - 3.5,
        )?;
        check_count("shields on the fronts", self.shields[0], 1, 40)?;
        check_count("shields on the ends", self.shields[1], 1, 20)?;
        Ok(())
    }
}

fn all(_: DVec2) -> bool {
    true
}

/// Moulding run round a level rectangle, cut into stones about `stone` long.
#[allow(clippy::too_many_arguments)]
fn ring_band(
    m: &mut BuildingModel,
    x: [f64; 2],
    z: [f64; 2],
    y: f64,
    profile: &[DVec2],
    stone: f64,
    stuff: Stuff,
) {
    let run = Run::new(
        vec![
            v3(x[0], y, z[1]),
            v3(x[1], y, z[1]),
            v3(x[1], y, z[0]),
            v3(x[0], y, z[0]),
        ],
        true,
    );
    for (a, c) in run.stones(stone, &[]) {
        m.once(
            run_profile(profile, &run.frames(a + 0.001, c - 0.001), false),
            stuff,
        );
    }
}

/// Rubble core between two corners in blocks of about `size`.
fn fill(m: &mut BuildingModel, lo: DVec3, hi: DVec3, size: f64, stuff: Stuff) {
    let d = hi - lo;
    if d.min_element() < 0.05 {
        return;
    }
    let n = (d / size).round().max(DVec3::ONE);
    for i in 0..n.x as usize {
        for j in 0..n.y as usize {
            for k in 0..n.z as usize {
                let a = lo + d * v3(i as f64, j as f64, k as f64) / n;
                let b = lo + d * v3(i as f64 + 1.0, j as f64 + 1.0, k as f64 + 1.0) / n;
                m.block(a, b - DVec3::splat(0.002), 0.0, stuff);
            }
        }
    }
}

/// Outline of a figure one unit high standing on the origin, anticlockwise: legs apart by
/// `stride`, the right arm raised when `raised`, leaning by `lean` (shear), turned when `flip`.
fn figure(d: &mut Dice) -> Vec<DVec2> {
    let s = d.span(0.0, 0.16);
    let lean = d.span(-0.10, 0.10);
    let raised = d.next() < 0.4;
    let cloak = d.span(0.0, 0.06);
    let mut p = vec![
        v2(-0.12 - s - cloak, 0.0),
        v2(-0.03 - s * 0.5, 0.0),
        v2(0.0, 0.40 - s * 0.6),
        v2(0.03 + s * 0.5, 0.0),
        v2(0.12 + s, 0.0),
        v2(0.12, 0.50),
    ];
    if raised {
        p.extend([
            v2(0.11, 0.70),
            v2(0.25, 0.86),
            v2(0.29, 1.10),
            v2(0.24, 1.12),
            v2(0.19, 0.88),
            v2(0.13, 0.82),
        ]);
    } else {
        p.extend([
            v2(0.12, 0.70),
            v2(0.19, 0.46),
            v2(0.25, 0.48),
            v2(0.17, 0.80),
        ]);
    }
    p.push(v2(0.05, 0.835));
    for i in 0..=8 {
        let a = -PI / 3.0 + (PI + 2.0 * PI / 3.0) * f64::from(i) / 8.0;
        p.push(v2(0.075 * a.cos(), 0.915 + 0.08 * a.sin()));
    }
    p.extend([
        v2(-0.05, 0.835),
        v2(-0.16, 0.80),
        v2(-0.20 - cloak, 0.48),
        v2(-0.15 - cloak, 0.46),
        v2(-0.12, 0.66),
        v2(-0.13 - cloak, 0.42),
    ]);
    for q in &mut p {
        q.x += lean * q.y;
    }
    if d.next() < 0.5 {
        p.iter_mut().for_each(|q| q.x = -q.x);
        p.reverse();
    }
    p
}

#[allow(clippy::too_many_arguments)]
/// Low-relief figure on a cell: feet at `(u, y)`, `h` high, standing out by `out`.
fn relief_figure(
    m: &mut BuildingModel,
    c: &Cell,
    u: f64,
    y: f64,
    h: f64,
    out: f64,
    d: &mut Dice,
    stuff: Stuff,
) {
    let p: Vec<DVec2> = figure(d)
        .iter()
        .map(|q| v2(u + q.x * h, y + q.y * h))
        .collect();
    m.once(c.bend(plate(&p, -0.02, out, (out * 0.3).min(0.04))), stuff);
}

/// Winged Fame lying along the back of an arch: body, wing and trumpet, all in the face of `c`.
fn fame(
    m: &mut BuildingModel,
    c: &Cell,
    at: DVec2,
    along: f64,
    len: f64,
    flip: bool,
    stuff: Stuff,
) {
    let k = if flip { -1.0 } else { 1.0 };
    // drawn lying along +x, head towards +x, then turned by `along`
    let body = [
        (0.0, 0.0),
        (0.18, -0.04),
        (0.42, -0.02),
        (0.62, 0.02),
        (0.78, 0.05),
        (0.86, 0.10),
        (0.92, 0.10),
        (0.96, 0.14),
        (0.93, 0.19),
        (0.86, 0.17),
        (0.80, 0.16),
        (0.62, 0.17),
        (0.40, 0.14),
        (0.16, 0.10),
        (0.02, 0.06),
    ];
    let wing = [
        (0.50, 0.15),
        (0.62, 0.16),
        (0.66, 0.32),
        (0.58, 0.55),
        (0.48, 0.62),
        (0.50, 0.42),
        (0.44, 0.30),
    ];
    let turn = |q: &(f64, f64)| {
        let (s, co) = along.sin_cos();
        let (x, y) = (q.0 * len * k, q.1 * len);
        v2(at.x + x * co - y * s, at.y + x * s + y * co)
    };
    for (pts, out) in [(&body[..], 0.32), (&wing[..], 0.22)] {
        let mut p: Vec<DVec2> = pts.iter().map(turn).collect();
        if flip {
            p.reverse();
        }
        m.once(c.bend(plate(&p, -0.02, out, 0.05)), stuff);
    }
    // the trumpet, held out over the head
    let a = turn(&(0.92, 0.16));
    let b = turn(&(1.22, 0.30));
    let dir = (b - a).normalize_or(DVec2::X);
    let n = dir.perp() * 0.035 * len;
    let p = vec![a - n * 0.4, b - n, b + n, a + n * 0.4];
    let p = if (p[1] - p[0]).perp_dot(p[2] - p[1]) < 0.0 {
        p.into_iter().rev().collect()
    } else {
        p
    };
    m.once(c.bend(plate(&p, 0.05, 0.22, 0.01)), Stuff::Limestone);
}

/// Where a straight figure `len` long lies on the back of an arch about `c` of radius `r`, its
/// feet at the angle `a`, its head towards the crown: the feet and the direction of the body.
fn lying(c: DVec2, r: f64, a: f64, len: f64, e: f64) -> (DVec2, f64) {
    let half = len * 0.5 / r;
    let mid = a - e * half;
    let along = mid - PI * 0.5;
    let dir = v2(along.cos(), along.sin());
    let centre = c + v2(mid.cos(), mid.sin()) * (r + r * (1.0 - half.cos()) * 0.6);
    (centre - dir * e * len * 0.48, along)
}

/// Frame of four moulded strips round a field `x` by `y` on a cell, standing out by `out`.
fn frame(
    m: &mut BuildingModel,
    c: &Cell,
    x: [f64; 2],
    y: [f64; 2],
    w: f64,
    out: f64,
    stuff: Stuff,
) {
    for q in [
        [x[0] - w, y[0] - w, x[1] + w, y[0]],
        [x[0] - w, y[1], x[1] + w, y[1] + w],
        [x[0] - w, y[0], x[0], y[1]],
        [x[1], y[0], x[1] + w, y[1]],
    ] {
        let p = [
            v2(q[0], q[1]),
            v2(q[2], q[1]),
            v2(q[2], q[3]),
            v2(q[0], q[3]),
        ];
        m.once(c.bend(plate(&p, -0.02, out, 0.03)), stuff);
    }
}

/// Rosette of a coffer, lying in XY and standing out along +Z: two rows of petals and a heart.
fn rosette(r: f64) -> PieceMesh {
    let star = |r0: f64, r1: f64, n: usize, turn: f64| -> Vec<DVec2> {
        (0..2 * n)
            .map(|i| {
                let a = TAU * i as f64 / (2 * n) as f64 + turn;
                let r = if i % 2 == 0 { r0 } else { r1 };
                v2(r * a.cos(), r * a.sin())
            })
            .collect()
    };
    let mut m = plate(&star(r, r * 0.62, 8, 0.0), 0.0, r * 0.16, r * 0.04);
    join(
        &mut m,
        &plate(
            &star(r * 0.62, r * 0.38, 8, PI / 8.0),
            r * 0.15,
            r * 0.30,
            r * 0.04,
        ),
    );
    join(
        &mut m,
        &plate(
            &star(r * 0.24, r * 0.22, 6, 0.0),
            r * 0.29,
            r * 0.44,
            r * 0.06,
        ),
    );
    m
}

/// Round shield standing out along +Z: rim, dished field, boss.
fn shield(r: f64) -> PieceMesh {
    let ring = |r: f64, n: usize| -> Vec<DVec2> {
        (0..n)
            .map(|i| {
                let a = TAU * i as f64 / n as f64;
                v2(r * a.cos(), r * a.sin())
            })
            .collect()
    };
    let mut m = plate(&ring(r, 40), 0.0, 0.10, 0.03);
    join(&mut m, &plate(&ring(r * 0.86, 36), 0.09, 0.16, 0.04));
    join(&mut m, &plate(&ring(r * 0.70, 32), 0.15, 0.20, 0.03));
    join(&mut m, &plate(&ring(r * 0.18, 16), 0.19, 0.30, 0.05));
    m
}

/// Palmette between two shields, standing out along +Z, `h` high with its foot at the origin.
fn palmette(h: f64) -> PieceMesh {
    let mut p = vec![v2(-0.06 * h, 0.0), v2(0.06 * h, 0.0)];
    let n = 7;
    for i in 0..=2 * n {
        let a = PI * f64::from(i) / f64::from(2 * n);
        let r = if i % 2 == 0 { 0.62 * h } else { 0.40 * h };
        p.push(v2(r * a.cos() * 0.62, 0.30 * h + r * a.sin()));
    }
    let p: Vec<DVec2> = [p[0], p[1]]
        .into_iter()
        .chain(p[2..].iter().copied())
        .collect();
    plate(&p, 0.0, 0.08, 0.02)
}

/// Places a shape made facing +Z so that it faces `dir` from `at`.
fn facing(m: &mut BuildingModel, shape: u32, at: DVec3, dir: DVec3, scale: f64) -> u32 {
    let turn = DMat3::from_quat(DQuat::from_rotation_arc(
        DVec3::Z,
        dir.normalize_or(DVec3::Z),
    ));
    m.place(shape, at, turn, DVec3::splat(scale))
}

/// Builds the Arc de Triomphe.
pub fn arc_de_triomphe(s: &ArcSpec) -> Result<BuildingModel, ClassicalError> {
    s.check()?;
    let p = s.plan();
    let st = s.stuff;
    let (hx, hz) = (p.hx, p.hz);
    let (mx, sx) = (s.main.x * 0.5, s.side.x * 0.5);
    let t = 1.0;
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let mut dice = Dice(0x00a1_c0de);
    let size = v2(1.6, s.course);
    let wear = 0.008;

    // ---- the faces: fronts, ends and the walls of the great passage ----
    let front = Cell::flat(v3(-hx, 0.0, hz), v3(hx, 0.0, hz));
    let back = Cell::flat(v3(hx, 0.0, -hz), v3(-hx, 0.0, -hz));
    let east = Cell::flat(v3(hx, 0.0, hz - t), v3(hx, 0.0, -hz + t));
    let west = Cell::flat(v3(-hx, 0.0, -hz + t), v3(-hx, 0.0, hz - t));
    let inner_e = Cell::flat(v3(mx, 0.0, -hz + t), v3(mx, 0.0, hz - t));
    let inner_w = Cell::flat(v3(-mx, 0.0, hz - t), v3(-mx, 0.0, -hz + t));
    let great = ArchRing {
        moulded: true,
        key: 0.40,
        wear,
        ..ArchRing::new(s.main.x, 1.5, 27)
    };
    let small = ArchRing {
        moulded: true,
        key: 0.28,
        wear,
        ..ArchRing::new(s.side.x, 1.05, 19)
    };
    let faces = [
        (front, great, p.main_spring, p.entablature),
        (back, great, p.main_spring, p.entablature),
        (east, small, p.side_spring, p.entablature),
        (west, small, p.side_spring, p.entablature),
        (inner_e, small, p.side_spring, p.main_spring),
        (inner_w, small, p.side_spring, p.main_spring),
    ];
    for (c, ring, spring, top) in faces {
        let w = c.width();
        let pier = (w - ring.span) * 0.5;
        let spec = ArcadeSpec {
            height: top,
            spring,
            ring,
            thick: t,
            course: s.course,
            length: size.x,
            wear,
            impost: 0.0,
            rings: 1,
            stuff: st,
        };
        arcade_bay(&mut m, &c, &spec, &|q: DVec2| q.y > spring);
        for part in [c.part(0.0, pier / w), c.part(1.0 - pier / w, 1.0)] {
            wall_bay(&mut m, &part, [0.0, spring], t, size, None, wear, st, &all);
        }
    }
    // walls of the transverse passages, inside the piers
    for e in [-1.0, 1.0] {
        let (x0, x1) = (mx + t, hx - t);
        let (a, b) = (v3(e * x0, 0.0, sx), v3(e * x1, 0.0, sx));
        let (c, d) = (v3(e * x0, 0.0, -sx), v3(e * x1, 0.0, -sx));
        let walls = if e > 0.0 {
            [Cell::flat(b, a), Cell::flat(c, d)]
        } else {
            [Cell::flat(a, b), Cell::flat(d, c)]
        };
        for c in walls {
            wall_bay(
                &mut m,
                &c,
                [0.0, p.side_spring],
                0.8,
                size,
                None,
                wear,
                st,
                &all,
            );
        }
    }

    // ---- coffered vaults with a rosette in every coffer ----
    let rose = m.shape(rosette(1.0), st);
    let coffer = Coffer {
        steps: 2,
        rib: 0.16,
        deep: 0.30,
        lean: 0.0,
    };
    let vault = |m: &mut BuildingModel, c: &Cell, u: [f64; 2], z: [f64; 2], y: f64, around: u32| {
        let r = (u[1] - u[0]) * 0.5;
        let n = ((z[1] - z[0]) / (PI * r / f64::from(around)))
            .round()
            .max(1.0) as u32;
        m.bears = true;
        barrel_vault(
            m,
            c,
            u,
            z,
            y,
            &BarrelSpec {
                along: false,
                thick: 0.6,
                panels: [around, n],
                coffer: Some(coffer),
                stuff: st,
            },
        );
        m.bears = false;
        let side = (PI * r / f64::from(around)).min((z[1] - z[0]) / f64::from(n));
        for i in 0..around {
            for j in 0..n {
                let a = PI * (1.0 - (f64::from(i) + 0.5) / f64::from(around));
                let q = (f64::from(j) + 0.5) / f64::from(n);
                let rr = r + coffer.deep;
                let at = c.at(
                    u[0] + r + rr * a.cos(),
                    y + rr * a.sin(),
                    z[0] + (z[1] - z[0]) * q,
                );
                let dir = c.dir(v3(-a.cos(), -a.sin(), 0.0));
                facing(m, rose, at, dir, side * 0.24);
            }
        }
        m.bears = true;
    };
    vault(
        &mut m,
        &front,
        [hx - mx, hx + mx],
        [-(2.0 * hz - t), -t],
        p.main_spring,
        13,
    );
    let along = 2.0 * hz - 2.0 * t;
    for c in [inner_e, inner_w] {
        vault(
            &mut m,
            &c,
            [along * 0.5 - sx, along * 0.5 + sx],
            [-(hx - mx - t), -t],
            p.side_spring,
            7,
        );
    }

    // ---- rubble cores of the piers and over the vaults ----
    let core = Stuff::Limestone;
    let leg_top = p.side_spring + sx + 0.6;
    for e in [-1.0, 1.0] {
        let (x0, x1) = (e * (mx + t), e * (hx - t));
        let (xl, xh) = (x0.min(x1), x0.max(x1));
        for f in [-1.0, 1.0] {
            let (z0, z1) = (f * (sx + 0.8), f * (hz - t));
            fill(
                &mut m,
                v3(xl, 0.0, z0.min(z1)),
                v3(xh, leg_top, z0.max(z1)),
                3.0,
                core,
            );
        }
        fill(
            &mut m,
            v3(xl, leg_top, -hz + t),
            v3(xh, p.entablature, hz - t),
            3.2,
            core,
        );
    }
    let ext = mx + 0.6;
    let slices = 8;
    for i in 0..slices {
        let (a, b) = (
            -ext + 2.0 * ext * f64::from(i) / f64::from(slices),
            -ext + 2.0 * ext * f64::from(i + 1) / f64::from(slices),
        );
        let near = if a < 0.0 && b > 0.0 {
            0.0
        } else {
            a.abs().min(b.abs())
        };
        let y0 = p.main_spring + (ext * ext - near * near).max(0.0).sqrt();
        fill(
            &mut m,
            v3(a, y0, -hz + t),
            v3(b, p.entablature, hz - t),
            3.2,
            core,
        );
    }

    // ---- socle, bands at both springings ----
    let socle = [
        v2(-0.6, 0.0),
        v2(0.42, 0.0),
        v2(0.42, 0.42),
        v2(0.36, 0.46),
        v2(0.34, 0.52),
        v2(0.30, 0.60),
        v2(0.24, 0.66),
        v2(0.12, 0.70),
        v2(0.10, 0.84),
        v2(0.04, 0.95),
        v2(0.02, 1.05),
        v2(0.0, 1.10),
        v2(-0.6, 1.10),
    ];
    let impost = |h: f64| {
        vec![
            v2(-0.6, 0.0),
            v2(0.0, 0.0),
            v2(0.05, 0.06 * h),
            v2(0.08, 0.22 * h),
            v2(0.15, 0.36 * h),
            v2(0.21, 0.48 * h),
            v2(0.21, 0.74 * h),
            v2(0.25, 0.78 * h),
            v2(0.27, 0.86 * h),
            v2(0.27, h),
            v2(-0.6, h),
        ]
    };
    for e in [-1.0, 1.0] {
        let x = if e > 0.0 { [mx, hx] } else { [-hx, -mx] };
        for f in [-1.0, 1.0] {
            let z = if f > 0.0 { [sx, hz] } else { [-hz, -sx] };
            ring_band(&mut m, x, z, 0.0, &socle, 1.8, st);
            ring_band(&mut m, x, z, p.side_spring - 0.7, &impost(0.7), 1.8, st);
        }
        ring_band(
            &mut m,
            x,
            [-hz, hz],
            p.main_spring - 0.85,
            &impost(0.85),
            1.8,
            st,
        );
    }

    // ---- entablature: architrave, the Grande Frise, cornice on modillions ----
    let (x2, z2) = ([-hx, hx], [-hz, hz]);
    let a = p.frieze[0] - p.entablature;
    let arch = [
        v2(-0.8, 0.0),
        v2(0.06, 0.0),
        v2(0.06, 0.30 * a),
        v2(0.10, 0.32 * a),
        v2(0.10, 0.62 * a),
        v2(0.14, 0.64 * a),
        v2(0.14, 0.84 * a),
        v2(0.20, 0.90 * a),
        v2(0.26, 0.96 * a),
        v2(0.26, a),
        v2(-0.8, a),
    ];
    ring_band(&mut m, x2, z2, p.entablature, &arch, 2.0, st);
    let f = p.frieze[1] - p.frieze[0];
    ring_band(
        &mut m,
        x2,
        z2,
        p.frieze[0],
        &[v2(-0.8, 0.0), v2(0.08, 0.0), v2(0.08, f), v2(-0.8, f)],
        2.0,
        st,
    );
    let ch = s.cornice - p.cornice;
    let mut cp: Vec<DVec2> = cornice_profile(s.overhang - 0.08, ch)
        .into_iter()
        .map(|q| q + v2(0.08, 0.0))
        .collect();
    cp.insert(0, v2(-0.8, 0.0));
    cp.push(v2(-0.8, ch));
    ring_band(&mut m, x2, z2, p.cornice, &cp, 2.0, st);
    // modillions under the corona, the frieze figures, both all round
    let soffit = p.cornice + 0.70 * ch;
    let reach = 0.80 * (s.overhang - 0.08) - 0.27 * (s.overhang - 0.08);
    let mshape = m.shape(modillion(0.34, 0.42, reach), st);
    m.bears = false;
    for c in [front, east, back, west] {
        // the full length of this face, at the face plane
        let (o, w) = if c == front || c == back {
            (0.0, 2.0 * hx)
        } else {
            (-t, 2.0 * hz)
        };
        let k = (w / 1.15).round().max(1.0);
        for i in 0..k as usize {
            let u = o + w * (i as f64 + 0.5) / k;
            let at = c.at(u, soffit, 0.08 + 0.27 * (s.overhang - 0.08));
            m.stand(mshape, at, c.yaw());
        }
        let n = (w / 0.95).round().max(1.0);
        for i in 0..n as usize {
            let u = o + w * (i as f64 + 0.5) / n;
            relief_figure(
                &mut m,
                &c,
                u + dice.span(-0.1, 0.1),
                p.frieze[0] + 0.14,
                f * 0.82,
                0.08 + 0.16,
                &mut dice,
                st,
            );
        }
    }
    m.bears = true;
    // fill behind the entablature
    fill(
        &mut m,
        v3(-hx + 0.8, p.entablature, -hz + 0.8),
        v3(hx - 0.8, s.cornice, hz - 0.8),
        3.6,
        core,
    );

    // ---- the fronts: pedestals with the groups, relief panels, Fames in the spandrels ----
    let pier_mid = mx + p.pier * 0.5;
    for c in [front, back] {
        let yaw = c.yaw();
        let turn = DMat3::from_rotation_y(yaw);
        for e in [-1.0, 1.0] {
            let u = hx + e * pier_mid;
            let x = c.at(u, 0.0, 0.0);
            // pedestal of the group: two courses with base and cap
            let (hw, dp, ph) = (3.7_f64.min(p.pier * 0.3), 2.3, 2.9);
            let lo = turn * v3(-hw, 0.0, 0.0);
            let hi = turn * v3(hw, 0.0, dp);
            let (lo, hi) = (lo.min(hi) + x, lo.max(hi) + x);
            for k in 0..3 {
                let (y0, y1) = (
                    1.1 + (ph - 1.4) * f64::from(k) / 3.0,
                    1.1 + (ph - 1.4) * f64::from(k + 1) / 3.0,
                );
                let half = (hi.x - lo.x).max(hi.z - lo.z) * 0.5;
                let n = if k % 2 == 0 { 2 } else { 3 };
                for j in 0..n {
                    let a = -half + 2.0 * half * f64::from(j) / f64::from(n);
                    let b = -half + 2.0 * half * f64::from(j + 1) / f64::from(n);
                    let q0 = turn * v3(a, y0, 0.0) + x;
                    let q1 = turn * v3(b, y1 - 0.003, dp - 0.25) + x;
                    m.block(q0.min(q1), q0.max(q1), 0.02, st);
                }
            }
            let (bx, bz) = ([lo.x, hi.x], [lo.z, hi.z]);
            ring_band(&mut m, bx, bz, 0.0, &socle, 1.6, st);
            let cap = [
                v2(-0.5, 0.0),
                v2(-0.25, 0.0),
                v2(-0.1, 0.12),
                v2(0.05, 0.25),
                v2(0.05, 0.42),
                v2(0.0, 0.45),
                v2(-0.5, 0.45),
            ];
            ring_band(&mut m, bx, bz, ph - 0.3, &cap, 1.6, st);
            // the group: a high relief of large silhouettes on a ground, in place of the carving
            m.bears = false;
            let y0 = ph + 0.1;
            let tall = (p.side_spring - 0.7 - 0.3 - y0).max(2.0);
            let g = hw.min(3.1);
            let field = [
                v2(u - g, y0),
                v2(u + g, y0),
                v2(u + g, y0 + tall),
                v2(u - g, y0 + tall),
            ];
            m.once(c.bend(plate(&field, -0.02, 0.35, 0.04)), st);
            let low = tall * 0.50;
            for (i, du) in [-0.72, -0.25, 0.25, 0.72].into_iter().enumerate() {
                let deep = 0.35 + [1.3, 1.8, 1.6, 1.1][i];
                let q: Vec<DVec2> = figure(&mut dice)
                    .iter()
                    .map(|q| v2(u + du * g + q.x * low * 1.1, y0 + q.y * low))
                    .collect();
                m.once(c.bend(plate(&q, 0.3, deep, 0.06)), st);
            }
            // the winged genius over them
            let wings = [
                (-0.95, 0.62),
                (-0.55, 0.74),
                (-0.12, 0.70),
                (-0.06, 0.96),
                (-0.40, 0.99),
                (-0.80, 0.90),
            ];
            for side in [-1.0, 1.0] {
                let mut q: Vec<DVec2> = wings
                    .iter()
                    .map(|w| v2(u + side * w.0 * g, y0 + w.1 * tall))
                    .collect();
                if side > 0.0 {
                    q.reverse();
                }
                m.once(c.bend(plate(&q, 0.3, 0.75, 0.05)), st);
            }
            let q: Vec<DVec2> = figure(&mut Dice(7 + e as u32 * 13))
                .iter()
                .map(|q| v2(u + q.x * tall * 0.44, y0 + tall * 0.53 + q.y * tall * 0.44))
                .collect();
            m.once(c.bend(plate(&q, 0.3, 1.25, 0.06)), st);
            m.bears = true;
            // relief panel over the group, with its figures
            let (y0, y1) = (p.side_spring + 0.6, p.side_spring + 0.6 + 3.96);
            let half = (p.pier * 0.5 - 1.0).min(3.5);
            frame(&mut m, &c, [u - half, u + half], [y0, y1], 0.24, 0.20, st);
            m.bears = false;
            let k = (2.0 * half / 1.1).round().max(1.0);
            for i in 0..k as usize {
                let uu = u - half + 2.0 * half * (i as f64 + 0.5) / k;
                relief_figure(
                    &mut m,
                    &c,
                    uu,
                    y0 + 0.12,
                    (y1 - y0) * 0.86,
                    0.26,
                    &mut dice,
                    st,
                );
            }
            m.bears = true;
        }
        // Fames in the spandrels of the great arch
        m.bears = false;
        for e in [-1.0, 1.0] {
            let r = mx + great.depth + 0.12;
            let (at, along) = lying(v2(hx, p.main_spring), r, PI * 0.5 + e * 1.08, 7.0, e);
            fame(&mut m, &c, at, along, 7.0, e < 0.0, st);
        }
        m.bears = true;
    }
    // the ends: the long relief over the transverse arch, figures in its spandrels
    for c in [east, west] {
        let w = c.width();
        let mid = w * 0.5;
        let half = (17.26_f64 * 0.5).min(mid - 0.3);
        let (y0, y1) = (p.main_spring + 0.6, p.main_spring + 0.6 + 3.96);
        frame(
            &mut m,
            &c,
            [mid - half, mid + half],
            [y0, y1],
            0.24,
            0.20,
            st,
        );
        m.bears = false;
        let k = (2.0 * half / 1.1).round().max(1.0);
        for i in 0..k as usize {
            let uu = mid - half + 2.0 * half * (i as f64 + 0.5) / k;
            relief_figure(
                &mut m,
                &c,
                uu,
                y0 + 0.12,
                (y1 - y0) * 0.86,
                0.26,
                &mut dice,
                st,
            );
        }
        for e in [-1.0, 1.0] {
            let r = sx + small.depth + 0.1;
            let (at, along) = lying(v2(mid, p.side_spring), r, PI * 0.5 + e * 1.13, 4.2, e);
            fame(&mut m, &c, at, along, 4.2, e < 0.0, st);
        }
        m.bears = true;
    }

    // ---- attic: plinth, walls with the thirty shields, crowning cornice, terrace ----
    let (ax, az) = (hx - 0.15, hz - 0.15);
    let plinth = 0.9;
    let crown_h = 1.5;
    let coping = 0.35;
    let wall = [s.cornice + plinth, s.height - crown_h - coping];
    let foot = [
        v2(-0.8, 0.0),
        v2(0.22, 0.0),
        v2(0.22, 0.30),
        v2(0.16, 0.36),
        v2(0.12, 0.46),
        v2(0.06, 0.70),
        v2(0.03, 0.82),
        v2(0.0, plinth),
        v2(-0.8, plinth),
    ];
    ring_band(&mut m, [-ax, ax], [-az, az], s.cornice, &foot, 2.0, st);
    let mut blocks = Blocks::default();
    let attic = AshlarSpec {
        thick: 1.3,
        course: s.course,
        length: size.x,
        edge: 0.012,
        stuff: st,
    };
    let sides = [
        (
            Face::Flat {
                origin: v3(0.0, 0.0, az),
                out: DVec3::Z,
            },
            ax,
        ),
        (
            Face::Flat {
                origin: v3(ax, 0.0, 0.0),
                out: DVec3::X,
            },
            az - attic.thick,
        ),
        (
            Face::Flat {
                origin: v3(0.0, 0.0, -az),
                out: DVec3::NEG_Z,
            },
            ax,
        ),
        (
            Face::Flat {
                origin: v3(-ax, 0.0, 0.0),
                out: DVec3::NEG_X,
            },
            az - attic.thick,
        ),
    ];
    for (fc, e) in sides {
        ashlar(&mut m, &mut blocks, &fc, [-e, e], wall, &[], &attic);
    }
    let mut cc: Vec<DVec2> = cornice_profile(0.95, crown_h);
    cc.insert(0, v2(-0.8, 0.0));
    cc.push(v2(-0.8, crown_h));
    ring_band(&mut m, [-ax, ax], [-az, az], wall[1], &cc, 2.0, st);
    let top = wall[1] + crown_h;
    let cope = [
        v2(-0.7, 0.0),
        v2(-0.2, 0.0),
        v2(-0.2, coping - 0.06),
        v2(-0.24, coping),
        v2(-0.7, coping),
    ];
    ring_band(&mut m, [-ax, ax], [-az, az], top, &cope, 1.6, st);
    let sh = m.shape(shield(1.05), Stuff::Limestone);
    let palm = m.shape(palmette(1.3), st);
    m.bears = false;
    let sy = wall[0] + (wall[1] - wall[0]) * 0.60;
    for (i, (fc, e)) in sides.iter().enumerate() {
        let (n, len) = if i % 2 == 0 {
            (s.shields[0], ax)
        } else {
            (s.shields[1], az)
        };
        let o = match *fc {
            Face::Flat { out, .. } => out,
            Face::Arc { .. } => DVec3::Z,
        };
        let _ = e;
        for k in 0..n {
            let u = -len + 2.0 * len * (f64::from(k) + 0.5) / f64::from(n);
            let (at, _) = fc.at(u, sy, 0.0);
            facing(&mut m, sh, at, o, 1.0);
            if k + 1 < n {
                let (at, _) = fc.at(u + len / f64::from(n), sy - 0.75, 0.0);
                facing(&mut m, palm, at, o, 1.0);
            }
        }
    }
    m.bears = true;
    // floors: the hall of the attic and the terrace on its vault
    fill(
        &mut m,
        v3(-ax + 1.3, s.cornice - 0.4, -az + 1.3),
        v3(ax - 1.3, s.cornice, az - 1.3),
        3.0,
        core,
    );
    let terrace = top - 0.25;
    let (nx, nz) = (
        ((2.0 * ax - 2.6) / 2.4).round().max(1.0),
        ((2.0 * az - 2.6) / 2.4).round().max(1.0),
    );
    let (lx, lz) = ((2.0 * ax - 2.6) / nx, (2.0 * az - 2.6) / nz);
    let slab = m.shape(
        soft_box(
            v3(-lx * 0.5 + 0.004, -0.25, -lz * 0.5 + 0.004),
            v3(lx * 0.5 - 0.004, 0.0, lz * 0.5 - 0.004),
            0.01,
        ),
        Stuff::Paving,
    );
    for i in 0..nx as usize {
        for j in 0..nz as usize {
            m.stand(
                slab,
                v3(
                    -ax + 1.3 + lx * (i as f64 + 0.5),
                    terrace + 0.25,
                    -az + 1.3 + lz * (j as f64 + 0.5),
                ),
                0.0,
            );
        }
    }
    fill(
        &mut m,
        v3(-ax + 1.3, terrace - 0.6, -az + 1.3),
        v3(ax - 1.3, terrace, az - 1.3),
        4.0,
        core,
    );

    // ---- paving of the passages and the Tomb of the Unknown Soldier ----
    let set = m.shape(
        soft_box(v3(-0.6, -0.15, -0.45), v3(0.6, 0.0, 0.45), 0.012),
        Stuff::Granite,
    );
    let nz = (2.0 * hz / 0.9).round();
    let nx = (2.0 * mx / 1.2).round();
    for i in 0..nx as usize {
        for j in 0..nz as usize {
            let x = -mx + 2.0 * mx * (i as f64 + 0.5) / nx;
            let z = -hz + 2.0 * hz * (j as f64 + 0.5) / nz;
            if x.abs() < 1.3 && (z - 1.5).abs() < 2.4 {
                continue;
            }
            m.place(
                set,
                v3(x, 0.0, z),
                DMat3::IDENTITY,
                v3(
                    2.0 * mx / nx / 1.2 - 0.003,
                    1.0,
                    2.0 * hz / nz / 0.9 - 0.003,
                ),
            );
        }
    }
    m.block(
        v3(-1.3, -0.15, -0.9),
        v3(1.3, 0.03, 3.9),
        0.01,
        Stuff::Granite,
    );
    m.block(
        v3(-1.0, 0.03, -0.5),
        v3(1.0, 0.06, 3.5),
        0.006,
        Stuff::Granite,
    );
    let flame = m.shape(
        lathe(
            &[
                v2(0.0, 0.0),
                v2(0.32, 0.0),
                v2(0.30, 0.08),
                v2(0.12, 0.14),
                v2(0.10, 0.18),
                v2(0.0, 0.18),
            ],
            DVec3::ZERO,
            24,
        ),
        Stuff::Bronze,
    );
    m.stand(flame, v3(0.0, 0.06, -0.15), 0.0);

    // ---- floors ----
    m.storeys.push(Storey {
        outline: [v2(-hx, -hz), v2(hx, -hz), v2(hx, hz), v2(-hx, hz)].to_vec(),
        holes: vec![],
        elevation: 0.0,
        height: p.main_spring,
    });
    let inside = [
        v2(-ax + 1.3, -az + 1.3),
        v2(ax - 1.3, -az + 1.3),
        v2(ax - 1.3, az - 1.3),
        v2(-ax + 1.3, az - 1.3),
    ]
    .to_vec();
    m.storeys.push(Storey {
        outline: inside.clone(),
        holes: vec![],
        elevation: s.cornice,
        height: terrace - 0.6 - s.cornice,
    });
    m.storeys.push(Storey {
        outline: inside,
        holes: vec![],
        elevation: terrace,
        height: 2.2,
    });
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Width and depth over what stands above `y`, so that the groups in front of the piers are
    /// left out of the measure.
    fn spread_over(m: &BuildingModel, y: f64) -> DVec2 {
        let (mut lo, mut hi) = (DVec2::MAX, DVec2::MIN);
        for b in m.boxes().iter().filter(|b| b.center.y > y) {
            let r = b.axes[0].abs() * b.half.x
                + b.axes[1].abs() * b.half.y
                + b.axes[2].abs() * b.half.z;
            lo = lo.min(v2(b.center.x - r.x, b.center.z - r.z));
            hi = hi.max(v2(b.center.x + r.x, b.center.z + r.z));
        }
        hi - lo
    }

    #[test]
    fn arc_has_the_published_sizes() {
        // 49.54 m high, 44.82 m wide, 22.21 m deep; great vault 29.19 by 14.62 m, transverse
        // vaults 18.68 by 8.44 m (en.wikipedia.org/wiki/Arc_de_Triomphe; monuments-nationaux.fr)
        let s = ArcSpec::default();
        let m = arc_de_triomphe(&s).unwrap();
        let (lo, hi) = m.bounds().unwrap();
        assert!((hi.y - 49.54).abs() < 49.54 * 0.02, "height {}", hi.y);
        assert!(lo.y > -0.5, "foot {}", lo.y);
        let w = spread_over(&m, 30.0);
        assert!((w.x - 44.82).abs() < 44.82 * 0.02, "width {}", w.x);
        assert!((w.y - 22.21).abs() < 22.21 * 0.02, "depth {}", w.y);
        let p = s.plan();
        assert!((p.main_spring + s.main.x * 0.5 - 29.19).abs() < 1e-9);
        assert!((p.side_spring + s.side.x * 0.5 - 18.68).abs() < 1e-9);
        assert!((p.frieze[1] - p.frieze[0] - 2.12).abs() < 1e-9);
        let n = m.pieces.len();
        assert!(n > 5_000 && n < 40_000, "{n} pieces");
    }

    #[test]
    fn arc_builds_when_sizes_change() {
        for k in [0.6, 1.4] {
            let d = ArcSpec::default();
            let s = ArcSpec {
                width: d.width * k,
                depth: d.depth * k,
                height: d.height * k,
                main: d.main * k,
                side: d.side * k,
                cornice: d.cornice * k,
                frieze: d.frieze * k,
                overhang: d.overhang * k,
                ..d
            };
            let m = arc_de_triomphe(&s).unwrap();
            let (_, hi) = m.bounds().unwrap();
            assert!(
                (hi.y - s.height).abs() < s.height * 0.03,
                "{k}: height {}",
                hi.y
            );
            assert!(m.pieces.len() < 40_000);
        }
        let wide = ArcSpec {
            width: 60.0,
            ..ArcSpec::default()
        };
        assert!(
            arc_de_triomphe(&wide).unwrap().pieces.len()
                > arc_de_triomphe(&ArcSpec::default()).unwrap().pieces.len()
        );
        assert!(
            arc_de_triomphe(&ArcSpec {
                main: v2(40.0, 29.0),
                ..ArcSpec::default()
            })
            .is_err()
        );
    }

    #[test]
    fn arc_is_the_same_every_time() {
        let a = arc_de_triomphe(&ArcSpec::default()).unwrap();
        let b = arc_de_triomphe(&ArcSpec::default()).unwrap();
        assert_eq!(a, b);
    }
}
