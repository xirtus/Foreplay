// SPDX-License-Identifier: MPL-2.0
//! Grand Central Terminal, New York (`foreplay-polyamour::nyc_grand_central`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Warren and Wetmore with Reed and Stem, 1903 to 1913: a steel frame clad in Bedford limestone on
//! a base of pink Stony Creek granite. Published (Landmarks Preservation Commission LP-0080,
//! nomination 75001206 and the article on the terminal): 301 ft along 42nd Street, 673 ft long,
//! about 125 ft high; the upper building stands 50 ft back behind the elevated road; three
//! round-headed windows 60 ft high and 30 ft wide between pairs of fluted columns; "Glory of
//! Commerce", 48 ft high and 66 ft wide, over a clock 13 ft across; the steel viaduct across 42nd Street of 1919.
//!
//! Column places, storey heights and mouldings are measured off a head-on photograph with the
//! windows as its scale. The main hall is [`crate::nyc_concourse`]; the waiting room and the offices
//! are dark inside. The office wings to the north are plain, with bays read off photographs. The
//! front looks along +Z (42nd Street); Y = 0 is its pavement; the hall floor lies lower.

use crate::building_model::{BuildingModel, Storey, Stuff};
use crate::building_pieces::PieceMesh;
use crate::building_trim::{join, lathe, plate, soft_box, tube};
use crate::classical::{Order, check_size};
use crate::classical_column::{ColumnShapes, ColumnSpec};
use crate::classical_run::{BalustradeSpec, Run, balustrade};
use crate::classical_wall::{AshlarSpec, Face, merge, surround};
use crate::nyc_commerce::{GLASS, broken_arch, glory_of_commerce, tower_clock};
use crate::nyc_concourse::{ConcourseSpec, concourse};
use crate::nyc_facade::{
    Fill, Opening, Works, base_profile, cap_profile, cartouche, cornice_profile, engaged_column,
    festoon, keystone, lettering, slope,
};
use crate::nyc_masonry::{FT, v2, v3};
use bevy_math::{DVec2, DVec3};
use std::f64::consts::PI;

/// Sizes in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GrandCentralSpec {
    /// Along 42nd Street, and from 42nd Street to the north end.
    pub width: f64,
    pub length: f64,
    /// Pavement to the top of the parapet.
    pub height: f64,
    /// Group and clock: width of the group, diameter of the clock's glass.
    pub group: f64,
    pub clock: f64,
    /// Builds the main hall with everything in it.
    pub hall: bool,
    /// Builds the steel arch over 42nd Street.
    pub viaduct: bool,
}

impl Default for GrandCentralSpec {
    fn default() -> Self {
        Self {
            width: 301.0 * FT,
            length: 673.0 * FT,
            height: 125.0 * FT,
            group: 66.0 * FT,
            clock: 13.0 * FT,
            hall: true,
            viaduct: true,
        }
    }
}

/// Levels in metres for a parapet at 125 ft.
const TERRACE: f64 = 7.0;
const PEDESTAL: f64 = 11.4;
const HEAD: f64 = 27.1;
const CORNICE: f64 = 32.4;
/// The hall's floor against the pavement of 42nd Street.
const HALL: f64 = -4.2;
/// Column axes from the middle of the front.
const COLUMNS: [f64; 6] = [6.3, 9.4, 15.3, 18.4, 31.4, 34.5];
const ARCHES: [f64; 3] = [-24.9, 0.0, 24.9];
const SLITS: [f64; 2] = [-12.35, 12.35];

const L: Stuff = Stuff::Limestone;
const G: Stuff = Stuff::Granite;
/// Tints: sooty Bedford limestone, pink granite.
const BEDFORD: f32 = 1.0;
const STONY: f32 = 4.0;

fn column(k: f64) -> ColumnSpec {
    ColumnSpec {
        height: Some((HEAD - PEDESTAL) * k),
        fluted: true,
        ..ColumnSpec::new(Order::Doric, 1.86 * k, L)
    }
}

fn pushed(f: &Face, by: f64) -> Face {
    match *f {
        Face::Flat { origin, out } => Face::Flat {
            origin: origin + out * by,
            out,
        },
        arc => arc,
    }
}

/// Oval window in a scrolled frame with a garland, 3 wide and 4.6 high before scaling.
fn oval_window(w: &mut Works, k: f64) -> [u32; 4] {
    let n = 48;
    let oval = |a: f64, b: f64| -> Vec<DVec2> {
        (0..n)
            .map(|i| {
                let t = PI * 2.0 * f64::from(i) / f64::from(n);
                v2(a * t.cos(), b * t.sin()) * k
            })
            .collect()
    };
    let mut frame =
        crate::building_trim::frame_ring(&oval(1.30, 1.72), 0.42 * k, -0.02, 0.34 * k, 0.12 * k);
    // scrolls and a head over it
    for (x, y, r, s) in [
        (-1.25, 1.35, 0.42, 1.0),
        (1.25, 1.35, 0.42, -1.0),
        (-1.20, -1.40, 0.36, 1.0),
        (1.20, -1.40, 0.36, -1.0),
    ] {
        let path: Vec<DVec3> = (0..=26)
            .map(|i| {
                let t = f64::from(i) / 26.0;
                let a = t * 10.0 + 0.8;
                let q = r * (1.0 - 0.82 * t);
                v3(x + s * q * a.cos(), y + q * a.sin(), 0.20 + 0.10 * t) * k
            })
            .collect();
        join(&mut frame, &tube(&path, 0.10 * k, 8));
    }
    let shell = crate::building_trim::shifted(cartouche(1.1 * k, 1.1 * k), v3(0.0, 2.05, 0.12) * k);
    join(&mut frame, &shell);
    join(
        &mut frame,
        &crate::building_trim::shifted(festoon(2.0 * k, 0.55 * k), v3(0.0, -1.75, 0.10) * k),
    );
    let mut bars = PieceMesh::default();
    for i in -2..=2 {
        let x = f64::from(i) * 0.34;
        let e = 1.34 * (1.0f64 - (x / 0.92).powi(2)).max(0.0).sqrt();
        join(
            &mut bars,
            &soft_box(v3(x - 0.03, -e, 0.02) * k, v3(x + 0.03, e, 0.08) * k, 0.005),
        );
    }
    for i in -3..=3 {
        let y = f64::from(i) * 0.40;
        let e = 0.92 * (1.0f64 - (y / 1.34).powi(2)).max(0.0).sqrt();
        join(
            &mut bars,
            &soft_box(
                v3(-e, y - 0.025, 0.02) * k,
                v3(e, y + 0.025, 0.07) * k,
                0.005,
            ),
        );
    }
    [
        w.m.shape(frame, L),
        w.m.shape(bars, Stuff::CastIron),
        w.m.shape(
            plate(&oval(0.92, 1.34), 0.01 * k, 0.03 * k, 0.0),
            Stuff::Glass,
        ),
        w.m.shape(
            soft_box(v3(-2.05, -2.7, -0.02) * k, v3(2.05, 3.0, 0.10) * k, 0.03),
            L,
        ),
    ]
}

/// Shield with garlands on the parapet, `w` wide.
fn trophy(m: &mut Works, w: f64) -> u32 {
    let mut p = cartouche(w * 0.50, w * 0.66);
    for e in [-1.0, 1.0] {
        join(
            &mut p,
            &crate::building_trim::shifted(
                festoon(w * 0.40, w * 0.20),
                v3(e * w * 0.40, w * 0.08, w * 0.02),
            ),
        );
        // leaves that fan out behind the shield
        for i in 0..6 {
            let a = 0.15 + 0.24 * f64::from(i);
            let d = v3(e * a.cos(), a.sin(), 0.0);
            let path: Vec<DVec3> = (0..=5)
                .map(|j| {
                    let t = f64::from(j) / 5.0;
                    d * w * (0.22 + 0.26 * t) + v3(0.0, -0.10 * t * t, 0.03) * w
                })
                .collect();
            join(&mut p, &tube(&path, w * 0.028, 7));
        }
    }
    m.m.shape(p, L)
}

/// The great order on a stretch of the upper wall: podium, arches and slits, cornice comes later.
fn front(w: &mut Works, kit: &ColumnShapes, k: f64, kx: f64, z: f64, half: f64) {
    let spec = AshlarSpec {
        thick: 1.0 * k,
        course: 0.76 * k,
        length: 1.95 * k,
        edge: 0.006,
        stuff: L,
    };
    let f = Face::Flat {
        origin: v3(0.0, 0.0, z),
        out: DVec3::Z,
    };
    let back = pushed(&f, -1.25 * k);
    let inner = 36.3 * kx;
    let arch = |c: f64| {
        Opening::round(
            c * kx,
            (TERRACE + 0.35) * k,
            30.0 * FT * k,
            60.0 * FT * k,
            Fill::Metal(12, 18, 4),
        )
        .back(0.55 * k)
    };
    let slit = |c: f64| {
        Opening::flat(c * kx, 9.0 * k, 3.0 * k, 9.1 * k, Fill::Metal(6, 14, 3)).back(0.45 * k)
    };
    // plain ends
    for e in [-1.0, 1.0] {
        let u = if e > 0.0 {
            [inner, half]
        } else {
            [-half, -inner]
        };
        w.wall(&f, u, [TERRACE * k, HEAD * k], &[], 0.0, &spec);
    }
    let mut open: Vec<Opening> = ARCHES.iter().map(|&c| arch(c)).collect();
    open.extend(SLITS.iter().map(|&c| slit(c)));
    w.wall(
        &back,
        [-inner, inner],
        [TERRACE * k, HEAD * k],
        &open,
        0.95 * k,
        &spec,
    );
    // podium with its cap under the columns
    let bench = |w: &mut Works, a: f64, b: f64| {
        let (c, long) = ((a + b) * 0.5, b - a);
        w.wall(
            &Face::Flat {
                origin: v3(c, 0.0, z + 0.22 * k),
                out: DVec3::Z,
            },
            [-long * 0.5, long * 0.5],
            [TERRACE * k, (PEDESTAL - 0.62) * k],
            &[],
            0.0,
            &AshlarSpec {
                thick: 1.45 * k,
                ..spec
            },
        );
        let q = |x: f64, y: f64| v3(x, y * k, z + 0.22 * k);
        let line = |y: f64| {
            Run::new(
                vec![
                    v3(a, y * k, z - 1.2 * k),
                    q(a, y),
                    q(b, y),
                    v3(b, y * k, z - 1.2 * k),
                ],
                false,
            )
        };
        w.moulding(
            &line(PEDESTAL - 0.62),
            &cap_profile(0.20 * k, 0.62 * k, 0.72 * k),
            2.2 * k,
            L,
        );
        w.moulding(
            &line(TERRACE),
            &base_profile(0.20 * k, 0.95 * k, 0.05 * k),
            2.2 * k,
            L,
        );
    };
    for e in [-1.0, 1.0] {
        for pair in COLUMNS.chunks(2) {
            let (a, b) = (e * pair[0] * kx, e * pair[1] * kx);
            bench(w, a.min(b) - 1.45 * k, a.max(b) + 1.45 * k);
            for x in [a, b] {
                w.column(kit, v3(x, PEDESTAL * k, z - 0.80 * k), 0.0);
            }
        }
    }
    // mouldings round the arches, keystones, dress of the slits
    let r = 15.0 * FT * k;
    let key = w.m.shape(keystone(1.3 * k, 2.3 * k, 0.75 * k), L);
    // the plate wants its outline anticlockwise: outer arc first, inner arc back
    let anti = |a: f64, b: f64, z1: f64| {
        let p: Vec<DVec2> = (0..=44)
            .map(|i| {
                let t = PI * f64::from(i) / 44.0;
                v2(t.cos(), t.sin())
            })
            .collect();
        let o: Vec<DVec2> = p
            .iter()
            .map(|q| *q * b)
            .chain(p.iter().rev().map(|q| *q * a))
            .collect();
        plate(&o, -0.02, z1, 0.02 * k)
    };
    let bands = [
        w.m.shape(anti(r + 0.02 * k, r + 0.42 * k, 0.12 * k), L),
        w.m.shape(anti(r + 0.42 * k, r + 0.95 * k, 0.24 * k), L),
        w.m.shape(anti(r + 0.95 * k, r + 1.15 * k, 0.36 * k), L),
    ];
    let spring = (TERRACE + 0.35) * k + 60.0 * FT * k - r;
    w.light(|w| {
        for c in ARCHES {
            for b in bands {
                back.put(&mut w.m, b, c * kx, spring, 0.0);
            }
            back.put(&mut w.m, key, c * kx, spring + r - 0.15 * k, 0.0);
            for e in [-1.0, 1.0] {
                // impost blocks the ring starts from
                let (p, _) = back.at(c * kx + e * (r + 0.60 * k), spring - 0.55 * k, 0.20 * k);
                w.cube(p, v3(1.25, 0.55, 0.42) * k, 0.0, 0.03 * k, L);
            }
        }
        let oval = oval_window(w, k);
        let frame = w.m.shape(surround(3.0 * k, 9.1 * k, 0.42 * k), L);
        let shelf = w.m.shape(
            crate::classical_wall::hood(2.25 * k, crate::classical_wall::Hood::Flat),
            L,
        );
        for c in SLITS {
            back.put(&mut w.m, frame, c * kx, 9.0 * k, 0.0);
            back.put(&mut w.m, shelf, c * kx, 18.75 * k, 0.0);
            for (i, id) in oval.into_iter().enumerate() {
                back.put(
                    &mut w.m,
                    id,
                    c * kx,
                    22.4 * k,
                    if i == 3 { 0.0 } else { 0.10 * k },
                );
            }
        }
    });
}

/// Plain office wing along `f`: shops below, five floors of paired windows between piers.
fn offices(w: &mut Works, f: &Face, half: f64, k: f64, top: f64) {
    let n = (2.0 * half / (5.4 * k)).round().max(1.0);
    let bay = 2.0 * half / n;
    let spec = AshlarSpec {
        thick: 0.9 * k,
        course: 0.92 * k,
        length: 2.3 * k,
        edge: 0.006,
        stuff: L,
    };
    let mids: Vec<f64> = (0..n as usize)
        .map(|i| -half + bay * (i as f64 + 0.5))
        .collect();
    w.m.tint = STONY;
    let shops: Vec<Opening> = mids
        .iter()
        .map(|&u| Opening::flat(u, 0.7 * k, 3.7 * k, 4.9 * k, Fill::Metal(4, 4, 2)).back(0.35 * k))
        .collect();
    w.wall(
        &pushed(f, 0.15 * k),
        [-half, half],
        [-1.0, TERRACE * k],
        &shops,
        0.0,
        &AshlarSpec {
            stuff: G,
            course: 1.0 * k,
            thick: 1.05 * k,
            edge: 0.012,
            ..spec
        },
    );
    w.m.tint = BEDFORD;
    let floors = 5;
    let lift = (top - TERRACE * k) / f64::from(floors);
    let mut open = Vec::new();
    for j in 0..floors {
        for &u in &mids {
            for e in [-1.0, 1.0] {
                open.push(
                    Opening::flat(
                        u + e * 0.98 * k,
                        TERRACE * k + lift * f64::from(j) + 1.0 * k,
                        1.35 * k,
                        lift - 1.75 * k,
                        Fill::Sash(1, 1),
                    )
                    .back(0.32 * k),
                );
            }
        }
    }
    w.wall(f, [-half, half], [TERRACE * k, top], &open, 0.0, &spec);
    // flat piers between the bays, a sill course on every floor
    w.light(|w| {
        for i in 0..=n as usize {
            let u = (-half + bay * i as f64).clamp(-half + 0.55 * k, half - 0.55 * k);
            for j in 0..floors {
                let (p, o) = f.at(u, TERRACE * k + lift * f64::from(j) + 0.01, 0.10 * k);
                w.cube(
                    p,
                    v3(1.1 * k, lift - 0.012, 0.22 * k),
                    o.x.atan2(o.z),
                    0.012,
                    L,
                );
            }
        }
        for j in 0..floors {
            for &u in &mids {
                let (p, o) = f.at(u, TERRACE * k + lift * f64::from(j) + 0.80 * k, 0.09 * k);
                w.cube(
                    p,
                    v3(bay - 1.15 * k, 0.19 * k, 0.24 * k),
                    o.x.atan2(o.z),
                    0.02,
                    L,
                );
            }
        }
    });
}

/// Lamp post with two globes.
fn lamp(w: &mut Works, at: DVec3, k: f64) {
    let mut p = lathe(
        &[
            [0.0, 0.0],
            [0.30, 0.0],
            [0.30, 0.25],
            [0.20, 0.35],
            [0.14, 0.9],
            [0.09, 1.0],
            [0.065, 4.2],
            [0.12, 4.3],
            [0.05, 4.45],
            [0.05, 5.0],
            [0.0, 5.1],
        ]
        .map(|p| v2(p[0], p[1]) * k),
        DVec3::ZERO,
        14,
    );
    let ball = |c: DVec3, r: f64| {
        lathe(
            &(0..=10)
                .map(|i| {
                    let a = PI * (f64::from(i) / 10.0 - 0.5);
                    v2((r * a.cos()).max(0.0), r * a.sin())
                })
                .collect::<Vec<_>>(),
            c,
            20,
        )
    };
    let mut globes = PieceMesh::default();
    for e in [-1.0, 1.0] {
        let path: Vec<DVec3> = (0..=12)
            .map(|i| {
                let t = f64::from(i) / 12.0;
                v3(
                    e * 0.62 * (PI * 0.5 * t).sin(),
                    4.35 + 0.35 * t - 0.25 * (PI * t).sin(),
                    0.0,
                ) * k
            })
            .collect();
        join(&mut p, &tube(&path, 0.035 * k, 8));
        join(&mut globes, &ball(v3(e * 0.62, 4.93, 0.0) * k, 0.24 * k));
    }
    let (p, g) = (
        w.m.shape(p, Stuff::CastIron),
        w.m.shape(globes, Stuff::StainedGlass),
    );
    w.light(|w| {
        w.m.tint = 2.0;
        w.m.stand(p, at, 0.0);
        w.m.tint = 4.0;
        w.m.stand(g, at, 0.0);
    });
}

/// Road deck on two arched plate girders from the terrace over 42nd Street to a granite pier.
fn viaduct(w: &mut Works, k: f64, z0: f64) {
    let (half, span) = (6.4 * k, 27.0 * k);
    let top = (TERRACE - 0.05) * k;
    let (iron, tint) = (Stuff::PaintedSteel, 2.0f32);
    let y = |t: f64| (2.4 + 3.35 * (1.0 - (2.0 * t - 1.0).powi(2))) * k;
    w.m.tint = tint;
    let n = 12;
    for e in [-1.0, 1.0] {
        let f = Face::Flat {
            origin: v3(e * half, 0.0, z0 + span * 0.5),
            out: DVec3::X * e,
        };
        // u runs along -Z on the east side, +Z on the west
        for i in 0..n {
            let (a, b) = (f64::from(i) / f64::from(n), f64::from(i + 1) / f64::from(n));
            let u = |t: f64| (t - 0.5) * span;
            let mid = (u(a) + u(b)) * 0.5;
            let o: Vec<DVec2> = [
                v2(u(a), y(a)),
                v2(u((a + b) * 0.5), y((a + b) * 0.5)),
                v2(u(b), y(b)),
                v2(u(b), top - 0.75 * k),
                v2(u(a), top - 0.75 * k),
            ]
            .iter()
            .map(|p| v2(p.x - mid, p.y))
            .collect();
            let web = w.m.shape(plate(&o, -0.10 * k, 0.0, 0.0), iron);
            f.put(&mut w.m, web, mid, 0.0, 0.0);
            // curved flange, stiffeners
            let path: Vec<DVec3> = (0..=6)
                .map(|j| {
                    let t = a + (b - a) * f64::from(j) / 6.0;
                    f.at(u(t), y(t), 0.0).0
                })
                .collect();
            for s in path.windows(2) {
                let d = s[1] - s[0];
                let c = (s[0] + s[1]) * 0.5;
                let side = f.at(0.0, 0.0, 1.0).0 - f.at(0.0, 0.0, 0.0).0;
                let up = side.cross(d.normalize());
                let up = if up.y < 0.0 { -up } else { up };
                let mesh = soft_box(
                    v3(-d.length() * 0.5 - 0.01, -0.09 * k, -0.30 * k),
                    v3(d.length() * 0.5 + 0.01, 0.09 * k, 0.30 * k),
                    0.01,
                );
                let id = w.m.shape(mesh, iron);
                let x = d.normalize();
                let m = bevy_math::DMat3::from_cols(x, up, x.cross(up));
                w.m.place(id, c, m, DVec3::ONE);
            }
            let h = top - 0.75 * k - y(a) - 0.08 * k;
            if h > 0.15 && i > 0 {
                let (p, o) = f.at(u(a), y(a) + 0.08 * k, 0.06 * k);
                w.cube(p, v3(0.16 * k, h, 0.13 * k), o.x.atan2(o.z), 0.01, iron);
            }
        }
        // cornice of the girder, letters, railing with panels
        let ends = if e > 0.0 {
            [z0 + span, z0]
        } else {
            [z0, z0 + span]
        };
        let line = |y: f64| Run::new(ends.iter().map(|z| v3(e * half, y, *z)).collect(), false);
        w.moulding(
            &line(top - 0.75 * k),
            &cap_profile(0.45 * k, 0.75 * k, 0.25 * k),
            2.2 * k,
            iron,
        );
        let text = w.m.shape(
            lettering("GRAND CENTRAL TERMINAL", 0.52 * k, 0.05 * k),
            iron,
        );
        w.light(|w| f.put(&mut w.m, text, 0.0, top - 1.10 * k - 0.36 * k, 0.012 * k));
        let posts: Vec<f64> = (0..=9).map(|i| span * f64::from(i) / 9.0).collect();
        w.light(|w| {
            let run = line(top);
            for (i, s) in posts.iter().enumerate() {
                let (p, o) = run.at(s.clamp(0.02, span - 0.02));
                w.cube(
                    p + o * 0.10 * k,
                    v3(0.34, 1.35, 0.34) * k,
                    o.x.atan2(o.z),
                    0.02,
                    iron,
                );
                if i + 1 < posts.len() {
                    let (q, _) = run.at((s + posts[i + 1]) * 0.5);
                    let yaw = o.x.atan2(o.z);
                    let l = span / 9.0 - 0.36 * k;
                    for y in [0.10, 0.98] {
                        w.cube(
                            q + o * 0.10 * k + DVec3::Y * y * k,
                            v3(l, 0.10 * k, 0.16 * k),
                            yaw,
                            0.01,
                            iron,
                        );
                    }
                    let mut grille = PieceMesh::default();
                    let c = 7;
                    for j in 0..c {
                        let x = l * ((f64::from(j) + 0.5) / f64::from(c) - 0.5);
                        let r = l / f64::from(c) * 0.46;
                        for s in [1.0, 0.45] {
                            join(
                                &mut grille,
                                &tube(
                                    &(0..=18)
                                        .map(|i| {
                                            let a = PI * 2.0 * f64::from(i) / 18.0;
                                            v3(
                                                x + r * s * a.cos(),
                                                0.59 * k + 0.37 * k * s * a.sin(),
                                                0.0,
                                            )
                                        })
                                        .collect::<Vec<_>>(),
                                    0.022 * k,
                                    6,
                                ),
                            );
                        }
                    }
                    let id = w.m.shape(grille, iron);
                    w.m.stand(id, q + o * 0.10 * k, yaw);
                }
            }
        });
    }
    // cross ribs and the deck
    for i in 1..n {
        let t = f64::from(i) / f64::from(n);
        let z = z0 + span * t;
        w.m.block(
            v3(
                -half + 0.1 * k,
                (y(t) + 0.12 * k).max(top - 1.5 * k),
                z - 0.10 * k,
            ),
            v3(half - 0.1 * k, top - 0.45 * k, z + 0.10 * k),
            0.01,
            iron,
        );
    }
    w.m.tint = 3.0;
    w.slabs(
        v2(-half + 0.1 * k, z0),
        v2(half - 0.1 * k, z0 + span),
        [top - 0.44 * k, top],
        2.6 * k,
        Stuff::Paving,
    );
    // the pier on the far side
    w.m.tint = STONY;
    let g = AshlarSpec {
        thick: 0.9 * k,
        course: 0.8 * k,
        length: 1.8 * k,
        edge: 0.03 * k,
        stuff: G,
    };
    let c = v3(0.0, 0.0, z0 + span + 2.2 * k);
    let (hx, hz) = (half + 0.7 * k, 2.15 * k);
    for (out, l, d) in [
        (DVec3::Z, hx, hz),
        (-DVec3::Z, hx, hz),
        (DVec3::X, hz - g.thick, hx),
        (-DVec3::X, hz - g.thick, hx),
    ] {
        w.wall(
            &Face::Flat {
                origin: c + out * d,
                out,
            },
            [-l, l],
            [-1.0, top - 0.6 * k],
            &[],
            0.0,
            &g,
        );
    }
    let r = |y: f64| {
        Run::new(
            vec![
                c + v3(-hx, y, hz),
                c + v3(hx, y, hz),
                c + v3(hx, y, -hz),
                c + v3(-hx, y, -hz),
            ],
            true,
        )
    };
    w.moulding(
        &r(top - 0.6 * k),
        &cap_profile(0.3 * k, 0.6 * k, 0.9 * k),
        1.8 * k,
        G,
    );
    w.slabs(
        v2(-hx + 0.9 * k, c.z - hz + 0.9 * k),
        v2(hx - 0.9 * k, c.z + hz - 0.9 * k),
        [top - 0.4 * k, top],
        2.0 * k,
        G,
    );
}

/// Builds the terminal.
pub fn grand_central(s: &GrandCentralSpec) -> Result<BuildingModel, String> {
    let k = s.height / (125.0 * FT);
    let check = |what, v: f64, lo: f64, hi: f64| {
        check_size(what, v, lo * k, hi * k).map_err(|e| e.to_string())
    };
    check_size("height", s.height, 16.0, 60.0).map_err(|e| e.to_string())?;
    check("width", s.width, 86.0, 110.0)?;
    check("length", s.length, 130.0, 260.0)?;
    check("group", s.group, 15.0, 25.0)?;
    check("clock", s.clock, 3.0, 5.2)?;
    let kx = s.width / (301.0 * FT);
    let mut w = Works::new();
    w.m.tint = BEDFORD;
    w.joinery = Some(Stuff::CastIron);
    let hw = s.width * 0.5;
    // the hall lies round the origin
    let zu = 52.5 * k;
    let zf = zu + 50.0 * FT * k;
    let zn = zf - s.length;
    let zh = -33.0 * k;
    let col = column(k);
    let kit = engaged_column(&mut w.m, &col, 0.62 * k);
    let neck = col.diameter * 0.5 * Order::Doric.canon().top;

    // ---- upper building ----
    front(&mut w, &kit, k, kx, zu, hw);
    let spec = AshlarSpec {
        thick: 1.0 * k,
        course: 0.76 * k,
        length: 1.95 * k,
        edge: 0.006,
        stuff: L,
    };
    let zm = (zu + zh) * 0.5;
    let l = (zu - zh) * 0.5;
    for e in [-1.0, 1.0] {
        let f = Face::Flat {
            origin: v3(e * hw, 0.0, zm),
            out: DVec3::X * e,
        };
        let u = |z: f64| e * (zm - z);
        // the hall's end windows show outside as well
        let mut open: Vec<Opening> = [-12.2, 0.0, 12.2]
            .iter()
            .map(|z| {
                Opening::round(u(z * k), 8.7 * k, 7.8 * k, 17.6 * k, Fill::Metal(12, 16, 4))
                    .back(0.5 * k)
            })
            .collect();
        for z in [27.0, 33.4, 39.8, 46.2] {
            for y in [9.0, 15.0, 21.0] {
                open.push(
                    Opening::flat(u(z * k), y * k, 1.9 * k, 3.6 * k, Fill::Sash(2, 2))
                        .back(0.35 * k),
                );
            }
        }
        let span = if e > 0.0 {
            [-l + spec.thick, l]
        } else {
            [-l, l - spec.thick]
        };
        w.wall(&f, span, [TERRACE * k, HEAD * k], &open, 0.95 * k, &spec);
        // flat piers between the arches, with their own caps
        w.light(|w| {
            for z in [-18.6, -6.1, 6.1, 18.6] {
                for a in [-0.95, 0.95] {
                    let (p, o) = f.at(u((z + a) * k), PEDESTAL * k, 0.10 * k);
                    let yaw = o.x.atan2(o.z);
                    w.cube(
                        p,
                        v3(1.35 * k, (HEAD - PEDESTAL - 0.8) * k, 0.24 * k),
                        yaw,
                        0.012,
                        L,
                    );
                    w.cube(
                        p + DVec3::Y * (HEAD - PEDESTAL - 0.795) * k,
                        v3(1.62 * k, 0.79 * k, 0.40 * k),
                        yaw,
                        0.04 * k,
                        L,
                    );
                    w.cube(
                        p - DVec3::Y * 0.001,
                        v3(1.62 * k, 0.60 * k, 0.40 * k),
                        yaw,
                        0.04 * k,
                        L,
                    );
                }
            }
            let key = w.m.shape(keystone(1.1 * k, 1.9 * k, 0.6 * k), L);
            for z in [-12.2, 0.0, 12.2] {
                f.put(&mut w.m, key, u(z * k), 26.0 * k - 0.95 * k, 0.0);
            }
        });
        let ends = if e > 0.0 { [zu, zh] } else { [zh, zu] };
        let line = |y: f64| Run::new(ends.iter().map(|z| v3(e * hw, y, *z)).collect(), false);
        w.moulding(
            &line((PEDESTAL - 0.5) * k),
            &cap_profile(0.20 * k, 0.5 * k, 0.02 * k),
            2.2 * k,
            L,
        );
        w.moulding(
            &line(TERRACE * k),
            &base_profile(0.18 * k, 0.9 * k, 0.02 * k),
            2.2 * k,
            L,
        );
        // base on the side streets
        w.m.tint = STONY;
        let f0 = pushed(&f, 0.15 * k);
        let shops: Vec<Opening> = (0..11)
            .map(|i| {
                Opening::flat(
                    -l + 2.0 * l * (f64::from(i) + 0.5) / 11.0,
                    0.7 * k,
                    4.4 * k,
                    4.7 * k,
                    Fill::Metal(4, 3, 2),
                )
                .back(0.35 * k)
            })
            .collect();
        w.wall(
            &f0,
            [-l, l],
            [-1.0, TERRACE * k],
            &shops,
            0.0,
            &AshlarSpec {
                stuff: G,
                course: 1.0 * k,
                thick: 1.1 * k,
                edge: 0.012,
                ..spec
            },
        );
        w.m.tint = BEDFORD;
    }
    // back wall over the office wing
    let f = Face::Flat {
        origin: v3(0.0, 0.0, zh),
        out: -DVec3::Z,
    };
    w.wall(
        &f,
        [-hw + spec.thick, hw - spec.thick],
        [24.0 * k, HEAD * k],
        &[],
        0.0,
        &spec,
    );

    // ---- entablature, parapet ----
    let i = neck;
    let ring = |y: f64, d: f64| {
        Run::new(
            vec![
                v3(-hw + d, y, zu - d),
                v3(hw - d, y, zu - d),
                v3(hw - d, y, zh + d),
                v3(-hw + d, y, zh + d),
            ],
            true,
        )
    };
    let tall = (CORNICE - HEAD) * k / (Order::Doric.canon().entablature() * col.diameter);
    let axes: Vec<f64> = COLUMNS
        .iter()
        .flat_map(|c| [-c * kx, c * kx])
        .map(|x| x + hw - i)
        .collect();
    let mut axes = axes;
    axes.sort_by(f64::total_cmp);
    // joints of the architrave on the other sides too
    let run = ring(HEAD * k, i);
    let long = run.length();
    let from = run.station(1);
    let n = ((long - from) / (3.2 * k)).round();
    axes.extend(
        (1..n as usize)
            .map(|j| from + (long - from) * j as f64 / n)
            .filter(|s| {
                run.stretches().iter().all(|q| {
                    (q.from - s).abs() > 0.8 * k
                        && (q.to - s).abs() > 0.8 * k
                        && (q.to - long - s).abs() > 0.8 * k
                })
            }),
    );
    let top = w.entablature(&run, &col, &axes, tall, 0.35 * k, true);
    let par = s.height;
    let d = 0.55 * k;
    let pw = AshlarSpec {
        thick: 0.7 * k,
        course: 0.80 * k,
        length: 2.1 * k,
        edge: 0.006,
        stuff: L,
    };
    let (px, pz0, pz1) = (hw - d, zu - d, zh + d);
    for (out, o, half) in [
        (DVec3::Z, v3(0.0, 0.0, pz0), px),
        (-DVec3::Z, v3(0.0, 0.0, pz1), px),
        (
            DVec3::X,
            v3(px, 0.0, (pz0 + pz1) * 0.5),
            (pz0 - pz1) * 0.5 - pw.thick,
        ),
        (
            -DVec3::X,
            v3(-px, 0.0, (pz0 + pz1) * 0.5),
            (pz0 - pz1) * 0.5 - pw.thick,
        ),
    ] {
        w.wall(
            &Face::Flat { origin: o, out },
            [-half, half],
            [top, par - 0.7 * k],
            &[],
            0.0,
            &pw,
        );
    }
    w.moulding(
        &ring(top, d),
        &base_profile(0.22 * k, 0.75 * k, 0.02 * k),
        2.4 * k,
        L,
    );
    w.moulding(
        &ring(par - 0.7 * k, d),
        &cap_profile(0.38 * k, 0.7 * k, 0.72 * k),
        2.4 * k,
        L,
    );
    // raised middle with the name, trophies beside it and at the corners
    let mz = pz0 + 0.85 * k;
    let mh = 10.0 * k;
    let f = Face::Flat {
        origin: v3(0.0, 0.0, mz),
        out: DVec3::Z,
    };
    w.wall(
        &f,
        [-mh, mh],
        [top, par - 0.62 * k],
        &[],
        0.0,
        &AshlarSpec {
            thick: 0.84 * k,
            ..pw
        },
    );
    let line = |y: f64| {
        Run::new(
            vec![
                v3(-mh, y, pz0 - 0.3 * k),
                v3(-mh, y, mz),
                v3(mh, y, mz),
                v3(mh, y, pz0 - 0.3 * k),
            ],
            false,
        )
    };
    w.moulding(
        &line(par - 0.62 * k),
        &cap_profile(0.45 * k, 0.75 * k, 1.8 * k),
        2.2 * k,
        L,
    );
    w.moulding(
        &line(top),
        &base_profile(0.20 * k, 0.7 * k, 0.02 * k),
        2.2 * k,
        L,
    );
    w.light(|w| {
        let o = [v2(-7.4, 0.0), v2(7.4, 0.0), v2(7.4, 3.1), v2(-7.4, 3.1)].map(|p| p * k);
        let id = w.m.shape(
            crate::building_trim::frame_ring(&o, 0.24 * k, -0.01, 0.14 * k, 0.05 * k),
            L,
        );
        f.put(&mut w.m, id, 0.0, top + 0.95 * k, 0.0);
        for (text, y) in [("GRAND CENTRAL", 2.75), ("TERMINAL", 1.50)] {
            let id = w.m.shape(lettering(text, 0.88 * k, 0.07 * k), L);
            f.put(&mut w.m, id, 0.0, top + y * k, 0.0);
        }
        let small = trophy(w, 4.6 * k);
        let big = trophy(w, 6.4 * k);
        for e in [-1.0, 1.0] {
            w.m.stand(
                small,
                v3(e * 13.5 * k, (top + par) * 0.5 + 0.1 * k, pz0 + 0.1 * k),
                0.0,
            );
            let scroll = w.m.shape(
                crate::building_trim::scroll_bracket(0.7 * k, 2.6 * k, 0.9 * k),
                L,
            );
            w.m.stand(
                scroll,
                v3(e * 10.45 * k, par - 1.0 * k, pz0 + 0.02 * k),
                0.0,
            );
            // raised blocks at the corners with a rounded top
            let c = v3(e * (px - 3.6 * k), 0.0, pz0);
            let mut p: Vec<DVec2> = vec![v2(-3.7, 0.0), v2(3.7, 0.0), v2(3.7, 5.9)];
            p.extend((0..=14).map(|i| {
                let a = PI * f64::from(i) / 14.0;
                v2(3.1 * a.cos(), 6.2 + 2.0 * a.sin())
            }));
            p.push(v2(-3.7, 5.9));
            let block = w.m.shape(
                plate(
                    &p.iter().map(|p| *p * k).collect::<Vec<_>>(),
                    -1.4 * k,
                    0.42 * k,
                    0.05 * k,
                ),
                L,
            );
            w.m.stand(block, v3(c.x, top + 0.02 * k, c.z), 0.0);
            w.m.stand(big, v3(c.x, top + 4.1 * k, c.z + 0.42 * k), 0.0);
            let path: Vec<DVec3> = [v3(-3.75, 5.9, 0.42), v3(-3.1, 6.2, 0.42)]
                .into_iter()
                .chain((1..14).rev().map(|i| {
                    let a = PI * f64::from(i) / 14.0;
                    v3(3.1 * a.cos(), 6.2 + 2.0 * a.sin(), 0.42)
                }))
                .chain([v3(3.1, 6.2, 0.42), v3(3.75, 5.9, 0.42)])
                .map(|p| p * k)
                .collect();
            let rim = w.m.shape(tube(&path, 0.24 * k, 10), L);
            w.m.stand(rim, v3(c.x, top, c.z), 0.0);
        }
    });

    // ---- clock and group ----
    let r = s.clock * 0.5 / GLASS;
    let at = v3(0.0, par + 0.13 * k + r * 0.96, mz + 0.05 * k);
    let gk = s.group / (66.0 * FT);
    broken_arch(
        &mut w.m,
        at,
        s.group * 0.478,
        r * 1.035,
        1.03 * gk,
        r * 0.96,
        0.35 * gk,
        L,
    );
    tower_clock(&mut w.m, at + DVec3::Z * 0.45 * k, r, L);
    w.light(|w| glory_of_commerce(&mut w.m, at, gk, L))?;

    // ---- base on 42nd Street with the elevated road on it ----
    w.m.tint = STONY;
    let f = Face::Flat {
        origin: v3(0.0, 0.0, zf),
        out: DVec3::Z,
    };
    let g = AshlarSpec {
        stuff: G,
        course: 0.86 * k,
        thick: 1.0 * k,
        edge: 0.012,
        length: 1.9 * k,
    };
    let shops = [13.6, 24.6, 35.6].map(|x| x * kx);
    let mut open: Vec<Opening> = [-3.9, 0.0, 3.9]
        .iter()
        .map(|x| Opening::flat(x * k, 0.02, 2.6 * k, 4.2 * k, Fill::Metal(4, 4, 2)).back(0.45 * k))
        .collect();
    open.extend(shops.iter().flat_map(|x| [-x, *x]).map(|x| {
        Opening::flat(x, 0.55 * k, 8.2 * k, 4.2 * k, Fill::Metal(5, 3, 0)).back(0.40 * k)
    }));
    w.wall(&f, [-hw, hw], [-1.0, 6.1 * k], &open, 0.0, &g);
    for e in [-1.0, 1.0] {
        let c = (zf + zu) * 0.5;
        let l = (zf - zu) * 0.5;
        let f = Face::Flat {
            origin: v3(e * hw, 0.0, c),
            out: DVec3::X * e,
        };
        let cut = if e > 0.0 {
            [-l + g.thick, l]
        } else {
            [-l, l - g.thick]
        };
        w.wall(
            &f,
            cut,
            [-1.0, 6.1 * k],
            &[Opening::flat(0.0, 0.55 * k, 7.0 * k, 4.2 * k, Fill::Metal(5, 3, 0)).back(0.4 * k)],
            0.0,
            &g,
        );
    }
    let edge = |y: f64| {
        Run::new(
            vec![v3(-hw, y, zu), v3(-hw, y, zf), v3(hw, y, zf), v3(hw, y, zu)],
            false,
        )
    };
    w.moulding(
        &edge(6.1 * k),
        &cornice_profile(0.62 * k, 0.9 * k, 1.0 * k),
        2.0 * k,
        G,
    );
    w.light(|w| {
        // awnings
        for x in shops.iter().flat_map(|x| [-x, *x]) {
            let a = 4.35 * k;
            let p = [
                [0.05, 4.95],
                [1.75, 3.75],
                [1.75, 3.35],
                [1.72, 3.35],
                [1.72, 3.71],
                [0.05, 4.89],
            ]
            .map(|p| v2(p[0], p[1]) * k);
            let fr = |x: f64| crate::classical::Frame {
                at: v3(x, 0.0, zf),
                out: DVec3::Z,
                up: DVec3::Y,
            };
            w.m.once(
                crate::classical::run_profile(&p, &[fr(x - a), fr(x + a)], false),
                Stuff::Cloth,
            );
        }
        // balustrade, broken in the middle for the road
        let spec = BalustradeSpec {
            post: 1.1 * k,
            thick: 0.5 * k,
            ..BalustradeSpec::new(1.15 * k, L)
        };
        w.m.tint = BEDFORD;
        let y = TERRACE * k;
        let gap = if s.viaduct { 6.9 * k } else { 0.0 };
        for e in [-1.0, 1.0] {
            let (a, b, c) = (
                v3(e * (hw - 0.3 * k), y, zu + 0.3 * k),
                v3(e * (hw - 0.3 * k), y, zf - 0.3 * k),
                v3(e * gap, y, zf - 0.3 * k),
            );
            let pts = if e > 0.0 {
                vec![c, b, a]
            } else {
                vec![a, b, c]
            };
            let run = Run::new(pts, false);
            let mut posts = Vec::new();
            for q in run.stretches() {
                let n = ((q.to - q.from) / (4.6 * k)).round().max(1.0);
                posts.extend((0..n as usize).map(|i| q.from + (q.to - q.from) * i as f64 / n));
            }
            posts.push(run.length());
            balustrade(&mut w.m, &run, &posts, &spec);
        }
    });
    w.m.tint = 3.0;
    w.slabs(
        v2(-hw + 1.0 * k, zu - 0.2 * k),
        v2(hw - 1.0 * k, zf - 1.0 * k),
        [(TERRACE - 0.35) * k, TERRACE * k],
        2.6 * k,
        Stuff::Paving,
    );
    for x in [-31.0, -18.5, 18.5, 31.0] {
        lamp(&mut w, v3(x * kx, TERRACE * k, zu + 6.0 * k), k);
    }
    if s.viaduct {
        viaduct(&mut w, k, zf + 0.62 * k);
    }

    // ---- office wing to the north ----
    let office = 26.6 * k;
    let (zc, half) = ((zh + zn) * 0.5, (zh - zn) * 0.5);
    for e in [-1.0, 1.0] {
        offices(
            &mut w,
            &Face::Flat {
                origin: v3(e * (hw - 0.4 * k), 0.0, zc),
                out: DVec3::X * e,
            },
            half - 0.92 * k,
            k,
            office,
        );
    }
    offices(
        &mut w,
        &Face::Flat {
            origin: v3(0.0, 0.0, zn),
            out: -DVec3::Z,
        },
        hw - 0.4 * k,
        k,
        office,
    );
    let u = hw - 0.4 * k;
    let line = |y: f64| {
        Run::new(
            vec![v3(u, y, zh), v3(u, y, zn), v3(-u, y, zn), v3(-u, y, zh)],
            false,
        )
    };
    w.m.tint = BEDFORD;
    w.moulding(
        &line(office),
        &cornice_profile(1.15 * k, 1.7 * k, 0.9 * k),
        2.4 * k,
        L,
    );
    w.light(|w| {
        w.row(
            &line(office + 0.5 * k),
            0.9 * k,
            0.45 * k,
            0.0,
            v3(0.32, 0.34, 0.6) * k,
            0.02 * k,
            L,
        )
    });
    w.moulding(
        &line(office + 1.7 * k),
        &[
            v2(-1.0, 0.0),
            v2(-0.3, 0.0),
            v2(-0.3, 1.15),
            v2(-0.18, 1.2),
            v2(-0.18, 1.4),
            v2(-1.0, 1.4),
        ]
        .map(|p| p * k),
        2.4 * k,
        L,
    );

    // ---- roofs, courts, dark rooms ----
    w.m.tint = 0.0;
    let green = Stuff::Verdigris;
    let hip = |w: &mut Works, x: f64, z: [f64; 2], y: [f64; 2]| {
        let (zm, h) = ((z[0] + z[1]) * 0.5, (z[1] - z[0]) * 0.5);
        let r = x - h;
        let p = |x: f64, y: f64, z: f64| v3(x, y * k, z);
        slope(
            &mut w.m,
            [
                p(-x, y[0], z[1]),
                p(x, y[0], z[1]),
                p(r, y[1], zm),
                p(-r, y[1], zm),
            ],
            1.2 * k,
            green,
        );
        slope(
            &mut w.m,
            [
                p(x, y[0], z[0]),
                p(-x, y[0], z[0]),
                p(-r, y[1], zm),
                p(r, y[1], zm),
            ],
            1.2 * k,
            green,
        );
        slope(
            &mut w.m,
            [
                p(x, y[0], z[1]),
                p(x, y[0], z[0]),
                p(r, y[1], zm),
                p(r, y[1], zm),
            ],
            1.2 * k,
            green,
        );
        slope(
            &mut w.m,
            [
                p(-x, y[0], z[0]),
                p(-x, y[0], z[1]),
                p(-r, y[1], zm),
                p(-r, y[1], zm),
            ],
            1.2 * k,
            green,
        );
    };
    hip(&mut w, hw - 1.6 * k, [34.0 * k, zu - 1.5 * k], [36.9, 42.6]);
    hip(&mut w, hw - 1.6 * k, [-19.6 * k, 19.6 * k], [35.4, 41.5]);
    // cresting on the ridge towards 42nd Street
    w.light(|w| {
        let (z0, z1) = (34.0 * k, zu - 1.5 * k);
        let (zm, r) = ((z0 + z1) * 0.5, hw - 1.6 * k - (z1 - z0) * 0.5);
        let n = (2.0 * r / (1.9 * k)).round();
        let step = 2.0 * r / n;
        let mut m = crate::building_trim::soft_box(
            v3(-step * 0.5, -0.3 * k, -0.30 * k),
            v3(step * 0.5, 0.45 * k, 0.30 * k),
            0.0,
        );
        let mut add = |p| crate::building_trim::join(&mut m, &p);
        add(crate::building_trim::soft_box(
            v3(-step * 0.5, 0.45 * k, -0.42 * k),
            v3(step * 0.5, 0.60 * k, 0.42 * k),
            0.0,
        ));
        // a leaf of five lobes over each length
        for i in -2..=2 {
            let a = f64::from(i) * 0.55;
            let l = (0.82 - 0.10 * a.abs()) * k;
            let foot = v3(0.0, 0.62 * k, 0.0);
            let tip = foot + v3(a.sin() * l, a.cos() * l, 0.0);
            add(crate::building_trim::tube(
                &[foot, foot.lerp(tip, 0.6), tip],
                0.11 * k,
                6,
            ));
        }
        let id = w.m.shape(m, green);
        for i in 0..n as usize {
            w.m.stand(id, v3(-r + step * (i as f64 + 0.5), 42.6 * k, zm), 0.0);
        }
    });
    let spec = ConcourseSpec {
        length: s.width - 26.0 * FT * k,
        width: 120.0 * FT * k,
        height: 125.0 * FT * k,
        rise: (160.25 - 121.5) * FT * k,
        bays: 5,
    };
    w.light(|w| {
        w.m.block(
            v3(-hw + 1.6 * k, 0.0, 34.1 * k),
            v3(hw - 1.6 * k, 36.9 * k, zu - 2.9 * k),
            0.0,
            Stuff::Dark,
        );
        w.m.block(
            v3(-hw + 1.2 * k, -0.9, zu - 0.1 * k),
            v3(hw - 1.2 * k, (TERRACE - 0.36) * k, zf - 1.5 * k),
            0.0,
            Stuff::Dark,
        );
        w.m.block(
            v3(-hw + 2.4 * k, 0.0, zn + 2.0 * k),
            v3(hw - 2.4 * k, office + 0.5 * k, zh - 0.1 * k),
            0.0,
            Stuff::Dark,
        );
        for e in [-1.0, 1.0] {
            // shop rooms along the side streets
            let x = [e * (hw - 1.3 * k), e * (hw - 1.6 * k)];
            w.m.block(
                v3(x[0].min(x[1]), -0.9, zh),
                v3(x[0].max(x[1]), 6.6 * k, zu),
                0.0,
                Stuff::Dark,
            );
        }
    });
    let y = [HALL + 24.9, HALL + 25.2].map(|y| y * k);
    for e in [-1.0, 1.0] {
        let (a, b) = if e > 0.0 {
            (18.6 * k, 34.0 * k)
        } else {
            (zh + 1.0 * k, -18.6 * k)
        };
        w.slabs(
            v2(-hw + 1.1 * k, a),
            v2(hw - 1.1 * k, b),
            y,
            3.0 * k,
            Stuff::Lead,
        );
    }
    w.slabs(
        v2(-hw + 1.3 * k, zn + 1.0 * k),
        v2(hw - 1.3 * k, zh),
        [office + 0.6 * k, office + 0.9 * k],
        4.0 * k,
        Stuff::Lead,
    );
    if s.hall {
        let h = concourse(&spec)?;
        merge(&mut w.m, &h, v3(0.0, HALL * k, 0.0), 0.0, 0);
    }
    let outline = vec![v2(-hw, -zu), v2(hw, -zu), v2(hw, -zn), v2(-hw, -zn)];
    w.m.storeys.push(Storey {
        outline,
        holes: vec![],
        elevation: 0.0,
        height: TERRACE * k,
    });
    Ok(w.m)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_the_published_sizes() {
        let s = GrandCentralSpec {
            hall: false,
            ..Default::default()
        };
        let m = grand_central(&s).unwrap();
        let (mut lo, mut hi) = (DVec3::MAX, DVec3::MIN);
        for (b, p) in m.boxes().iter().zip(&m.pieces) {
            let q = &m.shapes[p.shape as usize];
            // the walls alone, without cornices and viaduct
            if (q.stuff == L || q.stuff == G)
                && p.bears
                && b.half.max_element() < 1.3
                && b.center.y < 30.0
                && b.center.z < 68.0
            {
                let e = b.axes[0].abs() * b.half.x
                    + b.axes[1].abs() * b.half.y
                    + b.axes[2].abs() * b.half.z;
                lo = lo.min(b.center - e);
                hi = hi.max(b.center + e);
            }
        }
        for (what, got, feet) in [
            ("width", hi.x - lo.x, 301.0),
            ("length", hi.z - lo.z, 673.0),
        ] {
            assert!(
                (got / (feet * FT) - 1.0).abs() < 0.02,
                "{what}: {got} against {}",
                feet * FT
            );
        }
    }

    #[test]
    fn stays_under_the_piece_limit() {
        let m = grand_central(&GrandCentralSpec::default()).unwrap();
        assert!(m.pieces.len() <= 40_000, "{}", m.pieces.len());
    }

    #[test]
    fn other_sizes_build() {
        let d = GrandCentralSpec::default();
        for k in [0.6, 1.4] {
            grand_central(&GrandCentralSpec {
                width: d.width * k,
                length: d.length * k,
                height: d.height * k,
                group: d.group * k,
                clock: d.clock * k,
                ..d
            })
            .unwrap();
        }
        assert!(grand_central(&GrandCentralSpec { width: 20.0, ..d }).is_err());
    }
}
