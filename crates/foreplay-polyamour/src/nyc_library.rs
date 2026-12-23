// SPDX-License-Identifier: MPL-2.0
//! The New York Public Library on Fifth Avenue (`foreplay-polyamour::nyc_library`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Carrère and Hastings, 1902 to 1911, Vermont marble. Published sizes (the library's own fact
//! sheet, live-legacy-admin.nypl.org, and the articles on the building): 390 by 270 ft, 68 ft high
//! at the front and 98 ft at the back, a terrace 90 ft deep; a portico of six Corinthian columns on
//! pedestals before three arches, six figures 11 ft high on its attic; five bays between columns to
//! each side, with arched windows below and square ones above, then a pavilion with a pediment;
//! eleven bays on the sides; at the back tall narrow windows for the book stacks under nine great
//! arched windows of the reading room, with eight small pedimented doorways between them.
//!
//! Bay widths and mouldings are read off photographs. The figures and the two lions are our own, not
//! copies of the real sculptures. What stands inside is in `nyc_library_rooms`. The front looks along +Z (Fifth
//! Avenue). Y = 0 is the terrace.

use crate::building_model::{BuildingModel, Storey, Stuff};
use crate::building_trim::{lathe, plate};
use crate::classical::{Order, check_size};
use crate::classical_column::{ColumnShapes, ColumnSpec, column_shapes, pilaster_shapes};
use crate::classical_run::{BalustradeSpec, PedimentSpec, Run, balustrade, pediment};
use crate::classical_wall::{
    AshlarSpec, Face, Hood, WindowSpec, flight, hood, merge, surround, window_shapes,
};
use crate::nyc_facade::{
    Fill, Head, Opening, Works, base_profile, cap_profile, cartouche, cornice_profile,
    engaged_column, festoon, keystone, lettering, slope,
};
use crate::nyc_figures::{Stance, lion, robed};
use crate::nyc_library_rooms::{INNER, Lines, rooms};
use crate::nyc_masonry::{FT, v2, v3};
use crate::nyc_structure::{Wall, Way};
use crate::take_apart::close;
use bevy_math::{DVec2, DVec3};
use std::f64::consts::PI;

/// Sizes in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LibrarySpec {
    pub width: f64,
    pub depth: f64,
    /// Top of the parapet at the front, and of the main cornice at the back.
    pub front_height: f64,
    pub back_height: f64,
    /// Middle block with the portico: its width and how far it stands forward.
    pub portico: f64,
    pub forward: f64,
    /// Bays between columns on each side of the portico, on the short sides, and arches at the back.
    pub bays: u32,
    pub side_bays: u32,
    pub arches: u32,
    /// Height of the six figures.
    pub figure: f64,
    /// Builds what is inside; without it there are dark blocks, for views from far away.
    pub rooms: bool,
}

impl Default for LibrarySpec {
    fn default() -> Self {
        Self {
            width: 390.0 * FT,
            depth: 270.0 * FT,
            front_height: 68.0 * FT,
            back_height: 98.0 * FT,
            portico: 33.0,
            forward: 7.0,
            bays: 5,
            side_bays: 11,
            arches: 9,
            figure: 11.0 * FT,
            rooms: true,
        }
    }
}

/// Levels in metres for a front 68 ft high.
const PLINTH: f64 = 0.9;
const PODIUM: f64 = 3.6;
const PEDESTAL: f64 = 5.4;
const HEAD: f64 = 15.0;
const CORNICE: f64 = 17.4;
const FLOOR: f64 = 3.9;
const SECOND: f64 = 10.9;
const THIRD: f64 = 14.9;
/// Depth of the recess the columns stand in.
const RECESS: f64 = 1.05;

struct Kit {
    k: f64,
    column: ColumnShapes,
    pilaster: ColumnShapes,
    key: u32,
    swag: u32,
    window: crate::classical_wall::WindowShapes,
    hood: u32,
    marble: AshlarSpec,
    quoin: AshlarSpec,
    rooms: bool,
}

const M: Stuff = Stuff::Marble;

fn wing_column(k: f64) -> ColumnSpec {
    ColumnSpec {
        height: Some((HEAD - PEDESTAL) * k),
        fluted: false,
        ..ColumnSpec::new(Order::Corinthian, 0.96 * k, M)
    }
}
fn great_column(k: f64) -> ColumnSpec {
    ColumnSpec {
        height: Some(11.2 * k),
        fluted: false,
        ..ColumnSpec::new(Order::Corinthian, 1.12 * k, M)
    }
}

/// Stretch of a wall with one kind of dress.
#[derive(Clone, Copy, PartialEq)]
enum Part {
    /// Plain blocks, or with deep joints like a quoin.
    Pier(bool),
    /// Columns before a recessed wall; the number of bays, and columns at both ends or not.
    Columns(u32),
    /// Flat piers between the bays.
    Bays(u32),
    /// The niche with a fountain beside the portico.
    Alcove,
}

/// One floor of the podium under a stretch: rusticated, with pairs of small windows.
fn podium(
    w: &mut Works,
    kit: &Kit,
    f: &Face,
    u: [f64; 2],
    windows: &[f64],
    pairs: bool,
) -> Vec<Opening> {
    let k = kit.k;
    let f0 = pushed(f, 0.16 * k);
    let g = AshlarSpec {
        thick: 1.0 * k,
        course: 0.45 * k,
        length: 1.7 * k,
        edge: 0.012,
        stuff: M,
    };
    let mut open = Vec::new();
    for &c in windows {
        if pairs {
            open.extend([-0.62, 0.62].map(|e| {
                Opening::flat(c + e * k, 1.45 * k, 0.92 * k, 1.55 * k, Fill::Sash(2, 2))
                    .back(0.45 * k)
            }));
        } else {
            open.push(
                Opening::flat(c, 1.30 * k, 1.35 * k, 1.70 * k, Fill::Sash(3, 2)).back(0.45 * k),
            );
        }
    }
    w.wall(&f0, u, [-1.0, PLINTH * k], &[], 0.0, &g);
    let r = AshlarSpec {
        thick: 0.92 * k,
        course: 0.52 * k,
        edge: 0.045 * k,
        ..g
    };
    w.wall(
        &pushed(f, 0.08 * k),
        u,
        [PLINTH * k, PODIUM * k],
        &open,
        0.0,
        &r,
    );
    open
}

/// Brick behind the marble of a stretch: from the depth `t[0]` to `t[1]` behind the face, with ways
/// at the openings and plaster on the inside.
fn lining(
    w: &mut Works,
    f: &Face,
    u: [f64; 2],
    t: [f64; 2],
    y: [f64; 2],
    open: &[Opening],
    k: f64,
) {
    let plan = |s: f64, t: f64| {
        let (p, o) = f.at(u[0] + s, 0.0, 0.0);
        v2(p.x - o.x * t, p.z - o.z * t)
    };
    let ways: Vec<Way> = open
        .iter()
        .map(|o| {
            [
                o.u - o.w * 0.5 - u[0],
                o.u + o.w * 0.5 - u[0],
                o.sill,
                o.sill + o.h,
            ]
        })
        .collect();
    Wall {
        plan: &plan,
        long: u[1] - u[0],
        t,
        y0: y[0],
        top: &|_| y[1],
        ways: &ways,
        bend: 1,
        stuff: Stuff::Brick,
        coat: [false, true],
        ends: [false; 2],
        size: 2.9 * k,
    }
    .lay(w);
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

/// Window bay between two columns or piers: arch below, square window above, scroll between.
fn bay(w: &mut Works, kit: &Kit, f: &Face, c: f64) -> Vec<Opening> {
    let k = kit.k;
    let low = Opening::round(
        c,
        (PEDESTAL + 0.05) * k,
        2.05 * k,
        4.75 * k,
        Fill::Metal(4, 6, 2),
    )
    .back(0.35 * k);
    let up = Opening::flat(c, 11.75 * k, 1.75 * k, 2.55 * k, Fill::Open);
    w.light(|w| {
        kit.window.put(&mut w.m, f, c, 11.75 * k);
        f.put(&mut w.m, kit.key, c, 10.05 * k, 0.0);
        f.put(&mut w.m, kit.swag, c, 10.75 * k, 0.02 * k);
        // balusters under the sill
        let (a, _) = f.at(c - 1.15 * k, 4.22 * k, 0.10 * k);
        let (b, _) = f.at(c + 1.15 * k, 4.22 * k, 0.10 * k);
        balustrade(
            &mut w.m,
            &Run::new(vec![a, b], false),
            &[0.0, 2.3 * k],
            &BalustradeSpec {
                post: 0.24 * k,
                thick: 0.30 * k,
                ..BalustradeSpec::new(1.12 * k, M)
            },
        );
    });
    vec![low, up]
}

/// Lays one stretch from the podium to the head of the order. `f` is the plane of the piers.
fn stretch(w: &mut Works, kit: &Kit, f: &Face, u: [f64; 2], part: Part, inner: [f64; 2]) {
    let k = kit.k;
    let y = [PODIUM * k, HEAD * k];
    let back = pushed(f, -RECESS * k);
    let mid = (u[0] + u[1]) * 0.5;
    let wide = u[1] - u[0];
    // the brick goes from the marble to one plane; ends as wide as the corners allow
    let brick = |w: &mut Works, low: &[Opening], open: &[Opening], back: f64| {
        if kit.rooms {
            lining(
                w,
                f,
                inner,
                [0.84 * k, INNER * k],
                [-2.5 * k, PODIUM * k],
                low,
                k,
            );
            lining(
                w,
                f,
                inner,
                [back * k, INNER * k],
                [PODIUM * k, HEAD * k],
                open,
                k,
            );
            // up to the stones of the entablature, which it carries
            lining(
                w,
                f,
                inner,
                [0.88 * k, INNER * k],
                [HEAD * k, 17.7 * k],
                &[],
                k,
            );
        }
    };
    // the brick carries the floors and roofs; the marble before it counts as its skin
    let skin = |w: &mut Works, face: &Face, open: &[Opening], ring: f64, s: &AshlarSpec| {
        let bears = std::mem::replace(&mut w.m.bears, !kit.rooms);
        w.wall(face, u, y, open, ring, s);
        w.m.bears = bears;
    };
    match part {
        Part::Pier(rough) => {
            podium(w, kit, f, u, &[], false);
            skin(w, f, &[], 0.0, if rough { &kit.quoin } else { &kit.marble });
            brick(w, &[], &[], 1.15);
        }
        Part::Columns(n) | Part::Bays(n) => {
            let columns = matches!(part, Part::Columns(_));
            let pitch = wide / f64::from(n);
            let at = |i: u32| u[0] + pitch * (f64::from(i) + 0.5);
            let c: Vec<f64> = (0..n).map(at).collect();
            let low = podium(w, kit, f, u, &c, !columns);
            let face = if columns { back } else { pushed(f, -0.32 * k) };
            let mut open = Vec::new();
            for &c in &c {
                open.extend(bay(w, kit, &face, c));
            }
            skin(
                w,
                &face,
                &open,
                0.42 * k,
                &AshlarSpec {
                    thick: 0.7 * k,
                    ..kit.marble
                },
            );
            brick(w, &low, &open, if columns { RECESS + 0.7 } else { 1.02 });
            if columns {
                // the bench the columns stand on
                for i in 0..=(2 * n) {
                    let half = if i == 0 || i == 2 * n { 0.25 } else { 0.5 };
                    let c = u[0]
                        + pitch * 0.5 * f64::from(i)
                        + if i == 0 {
                            pitch * 0.125
                        } else if i == 2 * n {
                            -pitch * 0.125
                        } else {
                            0.0
                        };
                    if i % 2 == 0 {
                        let (p, o) = f.at(c, PODIUM * k, -RECESS * 0.5 * k);
                        w.cube(
                            p,
                            v3(
                                (half * pitch - 0.004).min(2.0 * k),
                                (PEDESTAL - PODIUM) * k,
                                RECESS * k - 0.004,
                            ),
                            o.x.atan2(o.z),
                            0.01,
                            M,
                        );
                    } else {
                        let (p, o) = f.at(c, PODIUM * k, -RECESS * 0.5 * k);
                        w.cube(
                            p,
                            v3(half * pitch, 0.6 * k, RECESS * k - 0.004),
                            o.x.atan2(o.z),
                            0.01,
                            M,
                        );
                    }
                }
                for i in 0..=n {
                    let c = u[0] + pitch * f64::from(i);
                    let c = if i == 0 {
                        c + 0.62 * k
                    } else if i == n {
                        c - 0.62 * k
                    } else {
                        c
                    };
                    let (p, o) = f.at(c, PEDESTAL * k, -0.56 * k);
                    w.column(&kit.column, p, o.x.atan2(o.z));
                }
            } else {
                for i in 0..=n {
                    let c = (u[0] + pitch * f64::from(i)).clamp(u[0] + 0.75 * k, u[1] - 0.75 * k);
                    let (p, o) = face.at(c, PODIUM * k, 0.17 * k);
                    let yaw = o.x.atan2(o.z);
                    w.cube(
                        p,
                        v3(1.72 * k, (PEDESTAL - PODIUM) * k, 0.40 * k),
                        yaw,
                        0.012,
                        M,
                    );
                    for &(id, up) in &kit.pilaster.parts {
                        face.put(&mut w.m, id, c, PEDESTAL * k + up, 0.0);
                    }
                }
            }
        }
        Part::Alcove => {
            podium(w, kit, f, u, &[], false);
            let r = 1.75 * k;
            let sill = PODIUM * k + 0.004;
            let arch = Opening {
                u: mid,
                sill,
                w: 2.0 * r,
                h: 6.4 * k,
                head: Head::Round,
                fill: Fill::Open,
                back: 0.0,
            };
            let up = Opening::flat(mid, 11.75 * k, 1.75 * k, 2.55 * k, Fill::Open);
            skin(w, f, &[arch, up], 0.45 * k, &kit.marble);
            // the niche stands in the brick, with a thinner wall behind it
            let niche = Opening {
                w: 2.0 * r + 0.84 * k,
                h: 6.84 * k,
                ..arch
            };
            brick(w, &[], &[niche, up], 1.15);
            if kit.rooms {
                lining(
                    w,
                    f,
                    [mid - niche.w * 0.5 - 0.3 * k, mid + niche.w * 0.5 + 0.3 * k],
                    [(INNER + 0.02) * k, (INNER + 0.30) * k],
                    [PODIUM * k, sill + 7.0 * k],
                    &[],
                    k,
                );
            }
            w.light(|w| {
                kit.window.put(&mut w.m, f, mid, 11.75 * k);
                f.put(&mut w.m, kit.key, mid, sill + 6.4 * k, 0.0);
            });
            // half-round niche with a shell of stones
            let (o, out) = f.at(mid, 0.0, -0.02);
            let yaw = out.x.atan2(out.z);
            let n = 9;
            let spring = sill + 6.4 * k - r;
            for j in 0..8 {
                let (y0, y1) = (
                    sill + (spring - sill) * f64::from(j) / 8.0,
                    sill + (spring - sill) * f64::from(j + 1) / 8.0,
                );
                for i in 0..n {
                    let (a, b) = (
                        PI * f64::from(i) / f64::from(n),
                        PI * f64::from(i + 1) / f64::from(n),
                    );
                    let p: Vec<DVec2> = [
                        (r, a),
                        (r, (a + b) * 0.5),
                        (r, b),
                        (r + 0.4 * k, b),
                        (r + 0.4 * k, a),
                    ]
                    .iter()
                    .rev()
                    .map(|&(q, t)| v2(q * t.cos(), q * t.sin()))
                    .collect();
                    let id = w.m.shape(
                        crate::classical::plan_solid(
                            &p,
                            &crate::classical::worn(0.0, y1 - y0, 0.006),
                        ),
                        M,
                    );
                    w.m.stand(id, o + DVec3::Y * y0, yaw);
                }
            }
            let web = |u: f64, v: f64, d: f64| {
                let (a, e) = (PI * u, PI * 0.5 * v);
                v3(
                    (r + d) * e.cos() * a.cos(),
                    (r + d) * e.sin(),
                    -(r + d) * e.cos() * a.sin(),
                )
            };
            let from = w.m.pieces.len();
            crate::roman_arch::vault_web(&mut w.m, &web, [9, 4], 0.3 * k, None, 3, false, M);
            let turn = bevy_math::DMat3::from_rotation_y(yaw);
            for p in &mut w.m.pieces[from..] {
                let c = [0, 1, 2, 3]
                    .map(|c| turn * DVec3::from([0, 1, 2].map(|r| f64::from(p.m[r][c]))));
                for (r, row) in p.m.iter_mut().enumerate() {
                    for (c, v) in c.iter().enumerate() {
                        row[c] = (v[r]
                            + if c == 3 {
                                (o + DVec3::Y * spring)[r]
                            } else {
                                0.0
                            }) as f32;
                    }
                }
            }
        }
    }
}

/// Main cornice with its modillions round a run at the top of the frieze; points on the frieze face.
fn parapet(w: &mut Works, run: &Run, top: f64, bay: f64, k: f64) {
    let y = run.at(0.0).0.y;
    let low = (top - y) * 0.42;
    w.moulding(
        run,
        &[
            v2(-0.9 * k, 0.0),
            v2(-0.10 * k, 0.0),
            v2(-0.10 * k, low * 0.86),
            v2(-0.02 * k, low * 0.92),
            v2(-0.02 * k, low),
            v2(-0.9 * k, low),
        ],
        1.9 * k,
        M,
    );
    let up = Run::new(
        run.points().iter().map(|p| *p + DVec3::Y * low).collect(),
        run.closed,
    );
    let mut posts = Vec::new();
    for q in up.stretches() {
        let n = ((q.to - q.from) / bay).round().max(1.0);
        posts.extend((0..n as usize).map(|i| q.from + (q.to - q.from) * i as f64 / n));
    }
    if !run.closed {
        posts.push(up.length());
    }
    // sits a little behind the face
    w.m.bears = false;
    balustrade(
        &mut w.m,
        &shifted(&up, -0.48 * k),
        &rescaled(&up, &posts, -0.48 * k),
        &BalustradeSpec {
            post: 1.7 * k,
            thick: 0.62 * k,
            pitch: 0.42 * k,
            height: top - y - low,
            stuff: M,
        },
    );
    w.m.bears = true;
}

/// The same run moved `by` out of its face.
fn shifted(run: &Run, by: f64) -> Run {
    let n = run.points().len();
    let pts = (0..n)
        .map(|i| {
            let l = run.length();
            let s = run.station(i);
            let e = 1e-6;
            let before = if i == 0 && !run.closed {
                run.at(e).1
            } else {
                run.at((s - e).rem_euclid(l)).1
            };
            let after = if i + 1 == n && !run.closed {
                run.at(l - e).1
            } else {
                run.at(s + e).1
            };
            run.points()[i] + (before + after) / (1.0 + before.dot(after)).max(0.15) * by
        })
        .collect();
    Run::new(pts, run.closed)
}
fn rescaled(run: &Run, at: &[f64], by: f64) -> Vec<f64> {
    let to = shifted(run, by);
    let mut v: Vec<f64> = at
        .iter()
        .map(|s| to.nearest(run.at(s.min(run.length() - 1e-7)).0))
        .collect();
    v.sort_by(f64::total_cmp);
    v.dedup_by(|a, b| (*a - *b).abs() < 0.5);
    v
}

fn column_height(c: &ColumnSpec) -> f64 {
    c.height.unwrap_or_default()
}

/// Top of the attic over the portico, whose columns end at `head`.
fn attic_top(k: f64, head: f64) -> f64 {
    let d = great_column(k).diameter;
    let e = crate::classical_run::EntablatureSpec {
        order: Order::Corinthian,
        diameter: d,
        tall: 1.09,
        face: 0.0,
        back: 0.0,
        stone: 1.0,
        bearings: vec![],
        triglyphs: vec![],
        crown: true,
        stuff: M,
    };
    head + e.height() + 5.7 * k
}

/// The block with the portico, its attic and figures.
fn portico(w: &mut Works, s: &LibrarySpec, k: f64, zc: f64, zw: f64) -> Result<(), String> {
    let half = s.portico * 0.5;
    let col = great_column(k);
    let shapes = column_shapes(&mut w.m, &col);
    let d = col.diameter;
    let neck = d * 0.5 * Order::Corinthian.canon().top;
    let (floor, ped) = (FLOOR * k, 5.6 * k);
    let head = ped + shapes.height;
    let zcol = zc - neck - 0.05 * k;
    let pitch = 8.25 * k * s.portico / 33.0;
    // solid ends
    let anta = half - pitch * 1.5;
    let side = AshlarSpec {
        thick: 1.0 * k,
        course: 0.62 * k,
        length: 1.8 * k,
        edge: 0.008,
        stuff: M,
    };
    let zwall = zcol - 2.0 * k;
    for e in [-1.0, 1.0] {
        let c = e * (half - anta * 0.5 + 0.35 * k);
        let hw = anta * 0.5 - 0.35 * k;
        let f = Face::Flat {
            origin: v3(c, 0.0, zc),
            out: DVec3::Z,
        };
        w.wall(&f, [-hw, hw], [-1.0, head], &[], 0.0, &side);
        let g = Face::Flat {
            origin: v3(e * half, 0.0, (zc + zw) * 0.5),
            out: DVec3::X * e,
        };
        let l = (zc - zw) * 0.5;
        let cut = if e > 0.0 {
            [-l + side.thick, l + 1.0 * k]
        } else {
            [-l - 1.0 * k, l - side.thick]
        };
        w.wall(&g, cut, [-1.0, head], &[], 0.0, &side);
        let inner = Face::Flat {
            origin: v3(e * (half - anta + 0.70 * k), 0.0, (zc + zwall) * 0.5),
            out: -DVec3::X * e,
        };
        let l = (zc - zwall) * 0.5 - side.thick;
        w.wall(
            &inner,
            [-l - side.thick * 0.5 + 0.5 * k, l],
            [floor, head],
            &[],
            0.0,
            &AshlarSpec {
                thick: 0.6 * k,
                ..side
            },
        );
        // great urn beside the steps
        let urn = lathe(
            &[
                v2(0.0, 0.0),
                v2(0.62, 0.0),
                v2(0.62, 0.16),
                v2(0.36, 0.28),
                v2(0.26, 0.52),
                v2(0.52, 0.74),
                v2(0.95, 1.10),
                v2(1.08, 1.50),
                v2(0.98, 1.62),
                v2(1.16, 1.74),
                v2(1.16, 1.84),
                v2(0.90, 1.80),
                v2(0.0, 1.66),
            ]
            .map(|p| p * k),
            v3(c, floor + 0.62 * k, zc + 1.5 * k),
            40,
        );
        w.m.once(urn, M);
        w.cube(
            v3(c, -0.8, zc + 1.5 * k),
            v3(2.7 * k, floor + 0.80 * k, 2.6 * k),
            0.0,
            0.02,
            M,
        );
        w.cube(
            v3(c, floor, zc + 1.5 * k),
            v3(2.0 * k, 0.618 * k, 2.0 * k),
            0.0,
            0.02,
            M,
        );
    }
    // wall with the three arches, vaulted passages and the doors behind
    let f = Face::Flat {
        origin: v3(0.0, 0.0, zwall),
        out: DVec3::Z,
    };
    let r = 2.62 * k * s.portico / 33.0;
    let deep = 3.4 * k;
    let arch = AshlarSpec {
        thick: 0.9 * k,
        course: 0.62 * k,
        length: 1.7 * k,
        edge: 0.01,
        stuff: M,
    };
    let inside = half - anta + 0.70 * k;
    let spring = floor + 8.0 * k;
    let holes: Vec<Opening> = [-1.0, 0.0, 1.0]
        .iter()
        .map(|i| Opening {
            u: i * pitch,
            sill: floor,
            w: 2.0 * r,
            h: spring + r - floor,
            head: Head::Round,
            fill: Fill::Open,
            back: 0.0,
        })
        .collect();
    w.wall(
        &f,
        [-inside, inside],
        [floor, head],
        &holes,
        0.75 * k,
        &arch,
    );
    let back = Face::Flat {
        origin: v3(0.0, 0.0, zwall - deep),
        out: DVec3::Z,
    };
    let glass: Vec<Opening> = holes
        .iter()
        .flat_map(|h| {
            [
                Opening::flat(h.u, floor, 1.9 * k, 3.55 * k, Fill::Door).back(0.25 * k),
                Opening {
                    u: h.u,
                    sill: floor + 4.9 * k,
                    w: 2.0 * r - 0.9 * k,
                    h: spring + r - floor - 5.35 * k,
                    head: Head::Round,
                    fill: Fill::Metal(8, 8, 4),
                    back: 0.2 * k,
                },
            ]
        })
        .collect();
    w.wall(
        &back,
        [-inside, inside],
        [floor, head],
        &glass,
        0.40 * k,
        &arch,
    );
    let key = w.m.shape(cartouche(1.0 * k, 1.5 * k), M);
    let over = w.m.shape(hood(1.55 * k, Hood::Triangular), M);
    let frame = w.m.shape(surround(1.9 * k, 3.55 * k, 0.32 * k), M);
    let lamp = lathe(
        &[
            v2(0.0, 0.0),
            v2(0.12, 0.05),
            v2(0.42, 0.30),
            v2(0.50, 0.55),
            v2(0.46, 0.95),
            v2(0.52, 1.0),
            v2(0.34, 1.22),
            v2(0.06, 1.42),
            v2(0.03, 3.4),
            v2(0.0, 3.4),
        ]
        .map(|p| p * k),
        DVec3::ZERO,
        24,
    );
    let lamp = w.m.shape(lamp, Stuff::Bronze);
    for h in &holes {
        w.light(|w| {
            f.put(&mut w.m, key, h.u, spring + r + 0.62 * k, 0.10 * k);
            back.put(&mut w.m, over, h.u, floor + 3.86 * k, 0.0);
            back.put(&mut w.m, frame, h.u, floor, 0.0);
            w.m.stand(
                lamp,
                v3(h.u, spring + r - 3.42 * k, zwall - deep * 0.42),
                0.0,
            );
        });
        // sides and vault of the passage
        for e in [-1.0, 1.0] {
            let g = Face::Flat {
                origin: v3(h.u + e * r, 0.0, zwall - 0.9 * k - (deep - 0.9 * k) * 0.5),
                out: -DVec3::X * e,
            };
            let l = (deep - 0.9 * k) * 0.5 - 0.003;
            w.wall(
                &g,
                [-l, l],
                [floor, spring],
                &[],
                0.0,
                &AshlarSpec {
                    thick: 0.6 * k,
                    ..arch
                },
            );
            w.moulding(
                &Run::new(
                    if e > 0.0 {
                        vec![
                            v3(h.u + r, spring - 0.32 * k, zwall - deep),
                            v3(h.u + r, spring - 0.32 * k, zwall),
                        ]
                    } else {
                        vec![
                            v3(h.u - r, spring - 0.32 * k, zwall),
                            v3(h.u - r, spring - 0.32 * k, zwall - deep),
                        ]
                    }
                    .into_iter()
                    .rev()
                    .collect(),
                    false,
                ),
                &cap_profile(0.18 * k, 0.32 * k, 0.1 * k),
                1.7 * k,
                M,
            );
        }
        let cx = h.u;
        let z0 = zwall - 0.905 * k;
        let web = |u: f64, v: f64, d: f64| {
            let a = PI * (1.0 - u);
            v3(
                cx + (r + d) * a.cos(),
                spring + (r + d) * a.sin(),
                z0 - (deep - 0.91 * k) * v,
            )
        };
        crate::roman_arch::vault_web(
            &mut w.m,
            &web,
            [11, 3],
            0.45 * k,
            Some(crate::roman_arch::Coffer {
                steps: 2,
                rib: 0.14,
                deep: 0.10 * k,
                lean: 0.0,
            }),
            2,
            false,
            M,
        );
        // moulded ring round the arch
        let path: Vec<DVec2> = (0..=36)
            .map(|i| {
                let a = PI * f64::from(i) / 36.0;
                v2(a.cos(), a.sin()) * (r + 0.02 * k)
            })
            .collect();
        let ring: Vec<DVec2> = path
            .iter()
            .copied()
            .chain(path.iter().rev().map(|p| *p * (1.0 + 0.52 * k / r)))
            .collect();
        let outer = plate(&ring, -0.02, 0.06 * k, 0.012);
        let id = w.m.shape(outer, M);
        w.light(|w| f.put(&mut w.m, id, cx, spring, 0.0));
    }
    // floor, columns on their pedestals
    w.slabs(
        v2(-inside - 0.55 * k, zwall - deep),
        v2(inside + 0.55 * k, zc + 0.35 * k),
        [floor - 0.25 * k, floor],
        1.7 * k,
        M,
    );
    if !s.rooms {
        w.m.block(
            v3(-inside - 0.5 * k, -1.0, zwall - deep),
            v3(inside + 0.5 * k, floor - 0.26 * k, zc + 0.30 * k),
            0.0,
            M,
        );
    }
    let xs = [-1.5, -0.5, 0.5, 1.5].map(|i| i * pitch);
    let mut axes = Vec::new();
    for (i, x) in xs.into_iter().enumerate() {
        if i == 0 || i == 3 {
            axes.push(x * (1.0 - 0.42 * k / x.abs()));
        } else {
            axes.extend([x - 0.98 * k, x + 0.98 * k]);
        }
    }
    for &x in &axes {
        w.column(&shapes, v3(x, ped, zcol), 0.0);
    }
    for (i, x) in xs.into_iter().enumerate() {
        let end = i == 0 || i == 3;
        let (c, wide) = if end {
            (axes[if i == 0 { 0 } else { 5 }], 1.75 * k)
        } else {
            (x, 3.72 * k)
        };
        let z = zcol - 0.10 * k;
        let h = ped - floor;
        w.cube(
            v3(c, floor, z),
            v3(wide + 0.24 * k, h * 0.20, 2.05 * k),
            0.0,
            0.015,
            M,
        );
        w.cube(
            v3(c, floor + h * 0.20, z),
            v3(wide, h * 0.62, 1.82 * k),
            0.0,
            0.012,
            M,
        );
        w.cube(
            v3(c, floor + h * 0.82, z),
            v3(wide + 0.22 * k, h * 0.18 - 0.002, 2.03 * k),
            0.0,
            0.02,
            M,
        );
    }
    // entablature, attic
    let u = |x: f64, z: f64| v3(x, head, z);
    let i = neck + 0.05 * k;
    let run = Run::new(
        vec![
            u(-half + i, zw - 6.0 * k),
            u(-half + i, zcol),
            u(half - i, zcol),
            u(half - i, zw - 6.0 * k),
        ],
        false,
    );
    let st = run.station(1);
    let mut on: Vec<f64> = axes.iter().map(|x| st + x + half - i).collect();
    on.sort_by(f64::total_cmp);
    let top = w.entablature(&run, &col, &on, 1.09, neck, true);
    w.slabs(
        v2(-half + 1.2 * k, zwall - deep),
        v2(half - 1.2 * k, zcol - neck - 0.02),
        [head + 0.02, head + 0.5 * k],
        2.2 * k,
        M,
    );
    let text = w.m.shape(
        lettering("THE NEW YORK PUBLIC LIBRARY", 0.66 * k, 0.018 * k),
        Stuff::Dark,
    );
    let fy = head + (0.75 * d) * 1.09 + 0.10 * k;
    w.light(|w| w.m.stand(text, v3(0.0, fy, zcol + neck + 0.0005), 0.0));
    let ay = [top, top + 5.7 * k];
    let (hx, za) = (half - 0.25 * k, zc - 0.75 * k);
    let att = AshlarSpec {
        thick: 0.8 * k,
        course: 0.60 * k,
        length: 1.9 * k,
        edge: 0.007,
        stuff: M,
    };
    let f = Face::Flat {
        origin: v3(0.0, 0.0, za),
        out: DVec3::Z,
    };
    w.wall(&f, [-hx, hx], [ay[0], ay[1] - 0.8 * k], &[], 0.0, &att);
    for e in [-1.0, 1.0] {
        let (z0, z1) = (zw - 6.0 * k, za - att.thick);
        let g = Face::Flat {
            origin: v3(e * hx, 0.0, (z0 + z1) * 0.5),
            out: DVec3::X * e,
        };
        w.wall(
            &g,
            [-(z1 - z0) * 0.5, (z1 - z0) * 0.5],
            [ay[0], ay[1] - 0.8 * k],
            &[],
            0.0,
            &att,
        );
        // end piers of the attic come forward
        let c = e * (hx - 1.75 * k);
        w.wall(
            &Face::Flat {
                origin: v3(c, 0.0, za + 0.34 * k),
                out: DVec3::Z,
            },
            [-1.75 * k, 1.75 * k],
            [ay[0], ay[1] - 0.8 * k],
            &[],
            0.0,
            &AshlarSpec {
                thick: 0.335 * k,
                ..att
            },
        );
    }
    let cap = Run::new(
        vec![
            v3(-hx, ay[1] - 0.8 * k, zw - 6.0 * k),
            v3(-hx, ay[1] - 0.8 * k, za),
            v3(-hx + 0.001, ay[1] - 0.8 * k, za + 0.34 * k),
            v3(-hx + 3.5 * k, ay[1] - 0.8 * k, za + 0.34 * k),
            v3(-hx + 3.5 * k, ay[1] - 0.8 * k, za),
            v3(hx - 3.5 * k, ay[1] - 0.8 * k, za),
            v3(hx - 3.5 * k, ay[1] - 0.8 * k, za + 0.34 * k),
            v3(hx, ay[1] - 0.8 * k, za + 0.34 * k),
            v3(hx, ay[1] - 0.8 * k, zw - 6.0 * k),
        ]
        .into_iter()
        .enumerate()
        .filter(|(i, _)| *i != 1)
        .map(|(_, p)| p)
        .collect(),
        false,
    );
    w.moulding(&cap, &cap_profile(0.42 * k, 0.8 * k, 0.8 * k), 2.0 * k, M);
    let foot = Run::new(
        vec![v3(-hx + 3.5 * k, ay[0], za), v3(hx - 3.5 * k, ay[0], za)],
        false,
    );
    w.moulding(
        &foot,
        &base_profile(1.05 * k, 0.62 * k, 0.05 * k),
        2.0 * k,
        M,
    );
    // tablets with their mouldings, and the figures
    for i in [-1.0, 0.0, 1.0] {
        let (hw, h) = (2.35 * k * s.portico / 33.0, 2.3 * k);
        let o = [v2(-hw, 0.0), v2(hw, 0.0), v2(hw, h), v2(-hw, h)];
        let b = 0.16 * k;
        let ring = crate::building_trim::frame_ring(&o, b, -0.01, 0.07 * k, 0.02);
        let id = w.m.shape(ring, M);
        w.light(|w| {
            f.put(&mut w.m, id, i * pitch, ay[0] + 1.35 * k, 0.0);
            let words: &[&str] = if i < 0.0 {
                &["THE ASTOR LIBRARY"]
            } else if i == 0.0 {
                &["THE LENOX LIBRARY"]
            } else {
                &["THE TILDEN TRUST"]
            };
            for t in words {
                let id = w.m.shape(lettering(t, 0.36 * k, 0.012 * k), Stuff::Dark);
                f.put(&mut w.m, id, i * pitch, ay[0] + 2.9 * k, 0.0005);
            }
        });
    }
    for (i, &x) in axes.iter().enumerate() {
        let at = v3(x, ay[0] + 0.62 * k, za + 0.62 * k);
        let id = i as u64;
        w.light(|w| {
            robed(
                &mut w.m,
                at,
                0.0,
                s.figure,
                1909 + id,
                Stance::ALL[i % Stance::ALL.len()],
                M,
            )
        })?;
        w.cube(
            v3(x, ay[0] + 0.004, za + 0.60 * k),
            v3(1.35 * k, 0.615 * k, 1.15 * k),
            0.0,
            0.015,
            M,
        );
    }
    if s.rooms {
        return Ok(());
    }
    w.slabs(
        v2(-hx + 0.82 * k, zw - 6.0 * k),
        v2(hx - 0.82 * k, za - 0.82 * k),
        [ay[1] - 1.0 * k, ay[1] - 0.7 * k],
        2.4 * k,
        Stuff::Lead,
    );
    w.light(|w| {
        w.m.block(
            v3(-half + 1.1 * k, 0.0, zw - 6.0 * k),
            v3(half - 1.1 * k, ay[1] - 1.05 * k, zwall - deep - 0.95 * k),
            0.0,
            Stuff::Dark,
        );
    });
    Ok(())
}

/// Steps down to Fifth Avenue with the lions.
fn approach(w: &mut Works, s: &LibrarySpec, k: f64, zc: f64) {
    let g = Stuff::Granite;
    w.m.tint = 0.0;
    let half = s.portico * 0.5 - 4.4 * k;
    let z = zc + 0.36 * k;
    let floor = FLOOR * k;
    let n = (floor / (0.158 * k)).round() as u32;
    let up = n * 2 / 3;
    let r = floor / f64::from(n);
    let tread = 0.36 * k;
    // upper flight, a landing, a broader lower flight
    let land = floor - r * f64::from(up);
    let z1 = z + tread * f64::from(up - 1) + 0.03;
    flight(
        &mut w.m,
        v3(0.0, floor, z),
        2.0 * half,
        floor - land,
        up,
        tread,
        g,
    );
    let wide = half + 4.6 * k;
    w.slabs(
        v2(-wide, z1),
        v2(wide, z1 + 4.2 * k),
        [land - 0.2 * k, land],
        1.8 * k,
        g,
    );
    w.slabs(
        v2(-wide + 0.02, z1 + 0.02),
        v2(wide - 0.02, z1 + 4.18 * k),
        [-0.8, land - 0.2 * k],
        3.0 * k,
        Stuff::Concrete,
    );
    flight(
        &mut w.m,
        v3(0.0, land, z1 + 4.2 * k + 0.003),
        2.0 * wide,
        land,
        n - up,
        tread,
        g,
    );
    for e in [-1.0, 1.0] {
        let x = e * (wide + 1.75 * k);
        let (z0, z2) = (z1 + 1.5 * k, z1 + 7.6 * k);
        let c = v3(x, 0.0, (z0 + z2) * 0.5);
        let (sx, sz) = (2.6 * k, z2 - z0);
        for (a, b, o) in [
            (-0.6, 0.32, 0.18),
            (0.32, 0.50, 0.08),
            (0.50, 1.95, 0.0),
            (1.95, 2.10, 0.10),
            (2.10, 2.32, 0.20),
        ] {
            w.cube(
                c + DVec3::Y * a * k,
                v3(sx + 2.0 * o * k, (b - a) * k - 0.002, sz + 2.0 * o * k),
                0.0,
                0.02,
                Stuff::Marble,
            );
        }
        // the lions lie with their heads towards the avenue
        lion(&mut w.m, c + DVec3::Y * 2.32 * k, 0.0, 3.4 * k, e < 0.0);
    }
}

/// Builds the library.
pub fn public_library(s: &LibrarySpec) -> Result<BuildingModel, String> {
    let k = s.front_height / (68.0 * FT);
    let check = |what, v: f64, lo: f64, hi: f64| {
        check_size(what, v, lo * k, hi * k).map_err(|e| e.to_string())
    };
    check_size("front_height", s.front_height, 8.0, 50.0).map_err(|e| e.to_string())?;
    check("width", s.width, 96.0, 150.0)?;
    check("depth", s.depth, 66.0, 120.0)?;
    check("back_height", s.back_height, 27.0, 36.0)?;
    check("portico", s.portico, 29.0, 38.0)?;
    check("forward", s.forward, 4.0, 14.0)?;
    check("figure", s.figure, 2.0, 4.2)?;
    if !(3..=8).contains(&s.bays)
        || !(5..=15).contains(&s.side_bays)
        || s.side_bays % 2 == 0
        || !(5..=13).contains(&s.arches)
    {
        return Err("bays are 3 to 8, side_bays an odd number from 5 to 15, arches 5 to 13".into());
    }
    let mut w = Works::new();
    w.m.tint = 3.0;
    w.joinery = Some(Stuff::CastIron);
    let kit = Kit {
        k,
        column: engaged_column(&mut w.m, &wing_column(k), 0.485 * k),
        pilaster: pilaster_shapes(
            &mut w.m,
            &ColumnSpec {
                height: Some((HEAD - PEDESTAL) * k),
                fluted: false,
                ..ColumnSpec::new(Order::Tuscan, 0.62 * k, M)
            },
            1.45 * k,
            0.30 * k,
        ),
        key: w.m.shape(keystone(0.46 * k, 0.80 * k, 0.30 * k), M),
        swag: w.m.shape(festoon(1.45 * k, 0.34 * k), M),
        window: window_shapes(
            &mut w.m,
            &WindowSpec {
                width: 1.75 * k,
                height: 2.55 * k,
                panes: [2, 1],
                surround: 0.27 * k,
                hood: Hood::None,
                back: 0.28 * k,
                stuff: M,
            },
        ),
        hood: w.m.shape(hood(1.35 * k, Hood::Triangular), M),
        marble: AshlarSpec {
            thick: 1.15 * k,
            course: 0.60 * k,
            length: 1.7 * k,
            edge: 0.007,
            stuff: M,
        },
        quoin: AshlarSpec {
            thick: 1.15 * k,
            course: 0.60 * k,
            length: 1.7 * k,
            edge: 0.05 * k,
            stuff: M,
        },
        rooms: s.rooms,
    };
    let (hw, hd) = (s.width * 0.5, s.depth * 0.5);
    let zc = hd;
    let zp = hd - s.forward;
    let zw = zp - 0.7 * k;
    let xc = s.portico * 0.5;
    let pav = 14.6 * k;
    let xp = hw - pav;
    let zb = -hd + 1.0 * k;
    let thick = kit.marble.thick;

    // ---- walls ----
    let mut stations: Vec<(DVec3, DVec3, Vec<(f64, Part)>)> = Vec::new();
    // (from, to, [(end of the stretch, dress)])
    let alcove = 6.6 * k;
    let q = 1.9 * k;
    let l = xp - xc;
    stations.push((
        v3(xc, 0.0, zw),
        v3(xp, 0.0, zw),
        vec![
            (alcove, Part::Alcove),
            (alcove + q, Part::Pier(true)),
            (l - q, Part::Columns(s.bays)),
            (l, Part::Pier(true)),
        ],
    ));
    let a = (pav - 5.2 * k) * 0.5;
    let pavilion = vec![
        (a, Part::Pier(false)),
        (pav - a, Part::Columns(1)),
        (pav, Part::Pier(false)),
    ];
    stations.push((v3(xp, 0.0, zp), v3(hw, 0.0, zp), pavilion.clone()));
    let depth = zp + hd;
    let mid = 6.4 * k;
    let end = 3.6 * k;
    let part = (s.side_bays - 1) / 2;
    stations.push((
        v3(hw, 0.0, zp),
        v3(hw, 0.0, -hd),
        vec![
            (end, Part::Pier(true)),
            ((depth - mid) * 0.5, Part::Bays(part)),
            (
                (depth - mid) * 0.5 + (mid - 5.0 * k) * 0.5,
                Part::Pier(false),
            ),
            (
                (depth + mid) * 0.5 - (mid - 5.0 * k) * 0.5,
                Part::Columns(1),
            ),
            ((depth + mid) * 0.5, Part::Pier(false)),
            (depth - end, Part::Bays(part)),
            (depth, Part::Pier(true)),
        ],
    ));
    stations.push((v3(hw, 0.0, -hd), v3(xp, 0.0, -hd), pavilion));
    for (a, b, parts) in &stations {
        for mirror in [false, true] {
            let flip = |p: DVec3| v3(-p.x, p.y, p.z);
            let (a, b) = if mirror {
                (flip(*b), flip(*a))
            } else {
                (*a, *b)
            };
            let len = a.distance(b);
            let out = ((b - a) / len).cross(DVec3::Y);
            let f = Face::Flat {
                origin: (a + b) * 0.5,
                out,
            };
            let mut from = 0.0;
            for &(to, part) in parts {
                let mut u = [from - len * 0.5, to - len * 0.5];
                // the long sides give way at the corners
                if out.x.abs() > 0.5 {
                    if from == 0.0 {
                        u[0] += thick;
                    }
                    if to == len || (to - len).abs() < 1e-9 {
                        u[1] -= thick;
                    }
                }
                // the brick of the long sides goes between that of the others
                let (first, last) = (from == 0.0, (to - len).abs() < 1e-9);
                let mut v = [from - len * 0.5, to - len * 0.5];
                if out.x.abs() > 0.5 {
                    v[0] += if first { INNER * k } else { 0.0 };
                    v[1] -= if last { INNER * k } else { 0.0 };
                } else if a.x.abs().max(b.x.abs()) > hw - 0.01 {
                    // a pavilion: outer corner at one end, the step in the wall at the other
                    let outer = if mirror {
                        b.x.abs() > hw - 0.01
                    } else {
                        a.x.abs() > hw - 0.01
                    };
                    let outer = if mirror { !outer } else { outer };
                    let (at_first, at_last) = if outer {
                        (thick, 0.6 * k)
                    } else {
                        (0.6 * k, thick)
                    };
                    v[0] += if first { at_first } else { 0.0 };
                    v[1] -= if last { at_last } else { 0.0 };
                }
                if mirror {
                    u = [-u[1], -u[0]];
                    v = [-v[1], -v[0]];
                }
                stretch(&mut w, &kit, &f, u, part, v);
                from = to;
            }
        }
    }
    // returns of the pavilions
    for e in [-1.0, 1.0] {
        for (z0, z1, out) in [
            (zw - thick, zp - thick, -1.0),
            (-hd + thick, zb + thick, -1.0),
        ] {
            let f = Face::Flat {
                origin: v3(e * xp, 0.0, (z0 + z1) * 0.5),
                out: DVec3::X * out * e,
            };
            w.wall(
                &f,
                [-(z1 - z0) * 0.5, (z1 - z0) * 0.5],
                [-1.0, HEAD * k],
                &[],
                0.0,
                &AshlarSpec {
                    thick: 0.6 * k,
                    ..kit.marble
                },
            );
        }
    }

    // ---- string course, entablature, parapet ----
    let col = wing_column(k);
    let neck = col.diameter * 0.5 * Order::Corinthian.canon().top;
    for e in [1.0, -1.0] {
        let line = |inset: f64, y: f64, last: f64| {
            let i = inset;
            let mut p = vec![
                v3(xc + 0.01, y, zw - i),
                v3(xp + i, y, zw - i),
                v3(xp + i, y, zp - i),
                v3(hw - i, y, zp - i),
                v3(hw - i, y, -hd + i),
                v3(xp + i, y, -hd + i),
                v3(xp + i, y, zb + last),
            ];
            if e < 0.0 {
                p.reverse();
                p.iter_mut().for_each(|p| p.x = -p.x);
            }
            Run::new(p, false)
        };
        w.moulding(
            &line(0.0, (PODIUM + 0.02) * k, 1.0 * k),
            &cap_profile(0.26 * k, 0.56 * k, 0.02 * k),
            1.8 * k,
            M,
        );
        let top = w.entablature(
            &line(neck + 0.02 * k, HEAD * k, 1.0 * k),
            &col,
            &[],
            1.0,
            0.45 * k,
            true,
        );
        debug_assert!((top / k - CORNICE).abs() < 0.02, "{top}");
        parapet(
            &mut w,
            &line(0.0, CORNICE * k, 1.0 * k),
            s.front_height,
            4.0 * k,
            k,
        );
    }
    // pediments over the pavilions and the middle of the sides
    let mut ped = BuildingModel {
        bears: true,
        tint: 3.0,
        ..Default::default()
    };
    pediment(
        &mut ped,
        &PedimentSpec {
            order: Order::Corinthian,
            diameter: col.diameter,
            half: 5.6 * k,
            pitch: 0.44,
            front: 0.0,
            foot: 0.0,
            back: 1.0 * k,
            stone: 1.6 * k,
            stuff: M,
        },
    );
    ped.bears = false;
    let relief = ped.shape(cartouche(1.5 * k, 1.5 * k), M);
    ped.stand(relief, v3(0.0, 1.05 * k, 0.02 * k), 0.0);
    let garland = ped.shape(festoon(2.0 * k, 0.42 * k), M);
    for e in [-1.0, 1.0] {
        ped.stand(garland, v3(e * 2.1 * k, 0.95 * k, 0.02 * k), 0.0);
    }
    let px = (xp + hw) * 0.5;
    for (x, z, yaw) in [
        (px, zp, 0.0),
        (-px, zp, 0.0),
        (px, -hd, PI),
        (-px, -hd, PI),
        (hw, (zp - hd) * 0.5, PI * 0.5),
        (-hw, (zp - hd) * 0.5, -PI * 0.5),
    ] {
        merge(&mut w.m, &ped, v3(x, CORNICE * k, z), yaw, 1);
    }

    // ---- the back: book stacks and the reading room above them ----
    let back = Face::Flat {
        origin: v3(0.0, 0.0, zb),
        out: DVec3::NEG_Z,
    };
    let n = s.arches * 4;
    let span = 2.0 * xp;
    let wall = AshlarSpec {
        thick: 0.9 * k,
        course: 0.62 * k,
        length: 1.8 * k,
        edge: 0.007,
        stuff: M,
    };
    let pitch = span / f64::from(n);
    let strips: Vec<Opening> = (0..n)
        .filter(|i| *i + 1 != n / 2 && *i != n / 2)
        .map(|i| {
            Opening::flat(
                -span * 0.5 + pitch * (f64::from(i) + 0.5),
                3.9 * k,
                0.86 * k,
                12.6 * k,
                Fill::Metal(2, 18, 6),
            )
            .back(0.42 * k)
        })
        .collect();
    podium(
        &mut w,
        &kit,
        &back,
        [-span * 0.5 + 0.61 * k, span * 0.5 - 0.61 * k],
        &[],
        false,
    );
    let cy = s.back_height - 2.1 * k;
    w.wall(
        &back,
        [-span * 0.5, span * 0.5],
        [PODIUM * k, 17.9 * k],
        &strips,
        0.0,
        &wall,
    );
    let ap = span / f64::from(s.arches);
    let arches = |n: u32, keep: &dyn Fn(f64) -> bool| -> Vec<Opening> {
        (0..n)
            .map(|i| ap * (f64::from(i) - f64::from(n - 1) * 0.5))
            .filter(|u| keep(*u))
            .map(|u| {
                Opening::round(u, 20.4 * k, 4.6 * k, 6.2 * k, Fill::Metal(8, 10, 4)).back(0.45 * k)
            })
            .collect()
    };
    let nine = arches(s.arches, &|_| true);
    w.wall(
        &back,
        [-span * 0.5, span * 0.5],
        [17.9 * k, cy],
        &nine,
        0.62 * k,
        &wall,
    );
    if s.rooms {
        let ends = [-span * 0.5, span * 0.5];
        // the stacks end below the top of their windows
        let third = THIRD * k;
        let slits: Vec<Opening> = strips
            .iter()
            .map(|o| Opening {
                h: o.h.min(third - 0.7 * k - o.sill),
                ..*o
            })
            .collect();
        lining(
            &mut w,
            &back,
            ends,
            [0.90 * k, 1.5 * k],
            [-2.5 * k, 17.9 * k],
            &slits,
            k,
        );
        lining(
            &mut w,
            &back,
            ends,
            [0.90 * k, 1.5 * k],
            [17.9 * k, cy],
            &nine,
            k,
        );
    }
    let edge = |y: f64| Run::new(vec![v3(xp, y, zb), v3(-xp, y, zb)], false);
    w.moulding(
        &edge(PODIUM * k),
        &cap_profile(0.26 * k, 0.4 * k, 0.02 * k),
        1.8 * k,
        M,
    );
    w.moulding(
        &edge(17.5 * k),
        &cap_profile(0.34 * k, 0.62 * k, 0.02 * k),
        1.8 * k,
        M,
    );
    w.moulding(
        &edge(19.9 * k),
        &cap_profile(0.16 * k, 0.30 * k, 0.02 * k),
        1.8 * k,
        M,
    );
    let big_key = w.m.shape(keystone(0.62 * k, 1.0 * k, 0.34 * k), M);
    let leaf = w.m.shape(
        crate::building_trim::soft_box(v3(-0.55, 0.0, -0.02) * k, v3(0.55, 1.75, 0.05) * k, 0.01),
        Stuff::Bronze,
    );
    for i in 0..s.arches {
        let u = ap * (f64::from(i) - f64::from(s.arches - 1) * 0.5);
        w.light(|w| {
            back.put(&mut w.m, big_key, u, 26.58 * k, 0.0);
            if i + 1 < s.arches {
                back.put(&mut w.m, leaf, u + ap * 0.5, 18.14 * k, 0.0);
                back.put(&mut w.m, kit.hood, u + ap * 0.5, 19.95 * k, 0.05 * k);
            }
        });
    }
    // the reading room block stands free above the lower roofs
    let zr = zb + 25.0 * k;
    let low = CORNICE * k - 0.5 * k;
    let cat = 12.6 * k;
    let east = Face::Flat {
        origin: v3(0.0, 0.0, zr),
        out: DVec3::Z,
    };
    for e in [-1.0, 1.0] {
        let keep = |u: f64| u * e > cat + 2.6 * k;
        let u = if e > 0.0 { [cat, xp] } else { [-xp, -cat] };
        w.wall(
            &east,
            u,
            [low, cy],
            &arches(s.arches, &keep),
            0.62 * k,
            &wall,
        );
        let g = Face::Flat {
            origin: v3(e * xp, 0.0, (zb + zr) * 0.5),
            out: DVec3::X * e,
        };
        let l = (zr - zb) * 0.5 - wall.thick;
        w.wall(&g, [-l, l], [low, cy], &[], 0.0, &wall);
        if s.rooms {
            let (a, b) = (
                if e > 0.0 { cat } else { -xp + 0.9 * k },
                if e > 0.0 { xp - 0.9 * k } else { -cat },
            );
            lining(
                &mut w,
                &east,
                [a, b],
                [0.0, 0.9 * k],
                [-2.5 * k, low],
                &[],
                k,
            );
        }
    }
    let ring = |y: f64| {
        Run::new(
            vec![v3(-xp, y, zr), v3(xp, y, zr), v3(xp, y, zb), v3(-xp, y, zb)],
            true,
        )
    };
    w.moulding(
        &ring(cy - 0.9 * k),
        &cap_profile(0.12 * k, 0.22 * k, 0.02 * k),
        2.0 * k,
        M,
    );
    w.moulding(
        &ring(cy),
        &cornice_profile(1.05 * k, 2.1 * k, 0.9 * k),
        1.6 * k,
        M,
    );
    w.light(|w| {
        w.row(
            &ring(cy + 0.52 * k),
            0.95 * k,
            0.45 * k,
            0.0,
            v3(0.34, 0.42, 0.62) * k,
            0.03 * k,
            M,
        )
    });
    let tile = Stuff::Slate;
    let mut roofs: Vec<[DVec3; 4]> = Vec::new();
    let mut tiled = |m: &mut BuildingModel, q: [DVec3; 4], size: f64, stuff: Stuff| {
        slope(m, q, size, stuff);
        roofs.push(q);
    };
    let (x0, x1, z0, z1, y0) = (
        xp + 0.8 * k,
        xp - 9.5 * k,
        zr + 0.8 * k,
        zb - 0.8 * k,
        s.back_height + 0.01,
    );
    let (zm, yr) = ((z0 + z1) * 0.5, s.back_height + 3.6 * k);
    tiled(
        &mut w.m,
        [
            v3(-x0, y0, z0),
            v3(x0, y0, z0),
            v3(x1, yr, zm),
            v3(-x1, yr, zm),
        ],
        1.1 * k,
        tile,
    );
    tiled(
        &mut w.m,
        [
            v3(x0, y0, z1),
            v3(-x0, y0, z1),
            v3(-x1, yr, zm),
            v3(x1, yr, zm),
        ],
        1.1 * k,
        tile,
    );
    for e in [-1.0, 1.0] {
        tiled(
            &mut w.m,
            if e > 0.0 {
                [
                    v3(x0, y0, z0),
                    v3(x0, y0, z1),
                    v3(x1, yr, zm),
                    v3(x1, yr, zm),
                ]
            } else {
                [
                    v3(-x0, y0, z1),
                    v3(-x0, y0, z0),
                    v3(-x1, yr, zm),
                    v3(-x1, yr, zm),
                ]
            },
            1.1 * k,
            tile,
        );
    }

    // ---- the gabled hall behind the portico ----
    let zg = zw - 6.0 * k;
    let ge = 25.4 * k;
    let g = Face::Flat {
        origin: v3(0.0, 0.0, zg),
        out: DVec3::Z,
    };
    w.wall(&g, [-cat, cat], [low, ge], &[], 0.0, &wall);
    for e in [-1.0, 1.0] {
        let f = Face::Flat {
            origin: v3(e * cat, 0.0, (zg + zr) * 0.5),
            out: DVec3::X * e,
        };
        let l = (zg - zr) * 0.5;
        let c: Vec<Opening> = [-0.55, 0.0, 0.55]
            .iter()
            .map(|u| {
                Opening::round(u * l, 20.2 * k, 3.6 * k, 4.0 * k, Fill::Metal(6, 6, 3))
                    .back(0.4 * k)
            })
            .collect();
        let u = if e > 0.0 {
            [-l + wall.thick, l]
        } else {
            [-l, l - wall.thick]
        };
        w.wall(&f, u, [low, ge], &c, 0.5 * k, &wall);
    }
    let lines = if zg > zr {
        vec![
            v3(-cat, ge, zr),
            v3(-cat, ge, zg),
            v3(cat, ge, zg),
            v3(cat, ge, zr),
        ]
    } else {
        return Err("the building is not deep enough".into());
    };
    w.moulding(
        &Run::new(lines, false),
        &cornice_profile(0.8 * k, 1.3 * k, 0.9 * k),
        1.6 * k,
        M,
    );
    let mut gab = BuildingModel {
        bears: true,
        tint: 3.0,
        ..Default::default()
    };
    pediment(
        &mut gab,
        &PedimentSpec {
            order: Order::Corinthian,
            diameter: 0.92 * k,
            half: cat,
            pitch: 0.45,
            front: 0.0,
            foot: 0.0,
            back: 1.0 * k,
            stone: 1.8 * k,
            stuff: M,
        },
    );
    merge(&mut w.m, &gab, v3(0.0, ge + 1.3 * k, zg), 0.0, 1);
    let (ex, ey, ry) = (
        cat + 0.8 * k,
        ge + 1.31 * k,
        ge + 1.31 * k + (cat + 0.8 * k) * 0.45 + 0.62 * k,
    );
    // up to the eaves of the reading room it ends at the wall, above them in a valley on that roof
    let (ze, foot) = (zg - 0.3 * k, ey + 0.3 * k);
    let part = (y0 - foot) / (ry - foot);
    let valley = z0 + (ry - y0) * (zm - z0) / (yr - y0);
    for e in [-1.0, 1.0] {
        let xm = e * ex * (1.0 - part);
        for q in [
            [
                v3(e * ex, foot, ze),
                v3(e * ex, foot, z0),
                v3(xm, y0, z0),
                v3(xm, y0, ze),
            ],
            [
                v3(xm, y0, ze),
                v3(xm, y0, z0),
                v3(0.0, ry, valley),
                v3(0.0, ry, ze),
            ],
        ] {
            tiled(
                &mut w.m,
                if e > 0.0 { q } else { [q[1], q[0], q[3], q[2]] },
                1.1 * k,
                tile,
            );
        }
    }

    // ---- lower roofs, courts, the dark inside ----
    let y = CORNICE * k + 0.6 * k;
    let ry = s.front_height + 1.9 * k;
    let inset = 1.3 * k;
    for e in [-1.0, 1.0] {
        let m = |p: [DVec3; 4]| {
            if e > 0.0 {
                p
            } else {
                [p[1], p[0], p[3], p[2]].map(|p| v3(-p.x, p.y, p.z))
            }
        };
        let (xo, xi) = (hw - inset, xp - 1.0 * k);
        let xr = (xo + xi) * 0.5;
        let (zo, zi) = (zw - inset, zw - 13.0 * k);
        let zq = (zo + zi) * 0.5;
        // over the stairs the roof ends at the catalogue room
        let xs = if s.rooms { cat + 0.02 } else { xc };
        // front wing
        tiled(
            &mut w.m,
            m([v3(xc, y, zo), v3(xo, y, zo), v3(xr, ry, zq), v3(xc, ry, zq)]),
            1.1 * k,
            tile,
        );
        tiled(
            &mut w.m,
            m([v3(xi, y, zi), v3(xs, y, zi), v3(xs, ry, zq), v3(xr, ry, zq)]),
            1.1 * k,
            tile,
        );
        // side wing, hipped at the back
        tiled(
            &mut w.m,
            m([
                v3(xo, y, zo),
                v3(xo, y, -hd + inset),
                v3(xr, ry, -hd + inset + (xo - xr)),
                v3(xr, ry, zq),
            ]),
            1.1 * k,
            tile,
        );
        tiled(
            &mut w.m,
            m([
                v3(xi, y, -hd + inset),
                v3(xi, y, zi),
                v3(xr, ry, zq),
                v3(xr, ry, -hd + inset + (xo - xr)),
            ]),
            1.1 * k,
            tile,
        );
        tiled(
            &mut w.m,
            m([
                v3(xo, y, -hd + inset),
                v3(xi, y, -hd + inset),
                v3(xr, ry, -hd + inset + (xo - xr)),
                v3(xr, ry, -hd + inset + (xo - xr)),
            ]),
            1.1 * k,
            tile,
        );
        if s.rooms {
            continue;
        }
        w.light(|w| {
            let b = |w: &mut Works, x: [f64; 2], z: [f64; 2], y: [f64; 2]| {
                w.m.block(
                    v3((e * x[0]).min(e * x[1]), y[0], z[0]),
                    v3((e * x[0]).max(e * x[1]), y[1], z[1]),
                    0.0,
                    Stuff::Dark,
                )
            };
            let deep = 2.2 * k;
            b(
                w,
                [xc + 0.1, hw - deep],
                [zi, zw - deep],
                [0.0, y - 0.1 * k],
            );
            b(
                w,
                [xi - 1.0 * k, hw - deep],
                [-hd + deep, zi],
                [0.0, y - 0.1 * k],
            );
            b(w, [0.0, xp - deep], [zb + deep, zr - 1.1 * k], [0.0, cy]);
            b(
                w,
                [0.0, cat - 1.1 * k],
                [zr - 1.0 * k, zg - 1.1 * k],
                [0.0, ge],
            );
        });
        // glass and lead over the courts
        w.slabs(
            if e > 0.0 {
                v2(cat + 0.01, zr + 0.01)
            } else {
                v2(-xi + 1.0 * k, zr + 0.01)
            },
            if e > 0.0 {
                v2(xi - 1.0 * k, zi)
            } else {
                v2(-cat - 0.01, zi)
            },
            [low - 0.5 * k, low],
            3.0 * k,
            Stuff::Lead,
        );
    }

    if s.rooms {
        let neck = 1.12 * k * 0.5 * Order::Corinthian.canon().top;
        let zcol = zc - neck - 0.05 * k;
        let head = 5.6 * k + column_height(&great_column(k));
        let l = Lines {
            k,
            deep: -2.5 * k,
            ground: -0.4 * k,
            first: FLOOR * k,
            second: SECOND * k,
            third: THIRD * k,
            eaves: 17.7 * k,
            low,
            cat,
            xc,
            xp,
            hw,
            hd,
            zw,
            zi: zw - 13.0 * k,
            zg,
            zr,
            zb,
            zf: zcol - (2.0 + 3.4 + 0.9) * k,
            za: zc - 1.55 * k,
            attic: attic_top(k, head) - 0.7 * k,
            cy,
            ge,
        };
        rooms(&mut w, s, &l, &roofs);
    }
    portico(&mut w, s, k, zc, zw)?;
    // figures over the fountains in the alcoves
    for e in [-1.0, 1.0] {
        let at = v3(
            e * (xc + alcove * 0.5),
            PODIUM * k + 1.55 * k,
            zw - 0.75 * k,
        );
        w.cube(
            at - DVec3::Y * 1.55 * k,
            v3(2.0 * k, 1.548 * k, 1.3 * k),
            0.0,
            0.03 * k,
            M,
        );
        w.light(|w| {
            robed(
                &mut w.m,
                at,
                0.0,
                2.9 * k,
                1913 + (e > 0.0) as u64,
                Stance::ALL[if e > 0.0 { 1 } else { 2 }],
                M,
            )
        })?;
        // basin
        let p: Vec<DVec2> = [
            [0.0, 0.0],
            [1.55, 0.0],
            [1.60, 0.30],
            [1.35, 0.42],
            [1.55, 0.85],
            [2.05, 1.12],
            [2.10, 1.28],
            [1.90, 1.28],
            [1.45, 0.95],
            [0.0, 0.90],
        ]
        .map(|p| v2(p[0], p[1]) * k)
        .to_vec();
        w.m.once(lathe(&p, v3(at.x, 0.0, zw + 1.9 * k), 48), M);
    }
    approach(&mut w, s, k, zc);
    w.m.tint = 0.0;

    let outline = vec![v2(-hw, -zp), v2(hw, -zp), v2(hw, hd), v2(-hw, hd)];
    for (a, b) in [
        (0.0, FLOOR),
        (FLOOR, SECOND),
        (SECOND, THIRD),
        (THIRD, s.back_height / k),
    ] {
        w.m.storeys.push(Storey {
            outline: outline.clone(),
            holes: vec![],
            elevation: a * k,
            height: (b - a) * k,
        });
    }
    // every piece belongs to the storey its middle lies in
    let ys: Vec<f64> = w.m.boxes().iter().map(|b| b.center.y / k).collect();
    for (p, y) in w.m.pieces.iter_mut().zip(ys) {
        p.storey = [FLOOR, SECOND, THIRD].iter().filter(|l| y >= **l).count() as u16;
    }
    // stones that are drawn without their hidden backs
    for l in w.m.shapes.iter_mut().flat_map(|s| &mut s.lods) {
        l.mesh = close(std::mem::take(&mut l.mesh));
    }
    Ok(w.m)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_can_be_demolished() {
        let m = public_library(&LibrarySpec::default()).unwrap();
        crate::demolish::demolishable(&m).unwrap();
        assert!(
            public_library(&LibrarySpec {
                rooms: false,
                ..Default::default()
            })
            .unwrap()
            .pieces
            .len()
                < 20_000
        );
    }

    #[test]
    fn matches_the_library_fact_sheet() {
        let m = public_library(&LibrarySpec::default()).unwrap();
        let (mut lo, mut hi) = (DVec3::MAX, DVec3::MIN);
        // the walls between podium and cornice
        for (b, p) in m.boxes().iter().zip(&m.pieces) {
            let s = &m.shapes[p.shape as usize];
            if s.stuff == M
                && p.bears
                && b.center.y > 6.0
                && b.center.y < 14.0
                && b.half.max_element() < 1.2
            {
                let e = b.axes[0].abs() * b.half.x + b.axes[2].abs() * b.half.z;
                lo = lo.min(b.center - e);
                hi = hi.max(b.center + e);
            }
        }
        for (what, got, feet) in [("width", hi.x - lo.x, 390.0), ("depth", hi.z - lo.z, 270.0)] {
            assert!(
                (got / (feet * FT) - 1.0).abs() < 0.02,
                "{what}: {got} against {}",
                feet * FT
            );
        }
        assert!(m.pieces.len() <= 60_000, "{}", m.pieces.len());
    }

    #[test]
    fn other_sizes_build() {
        let d = LibrarySpec::default();
        for k in [0.6, 1.4] {
            public_library(&LibrarySpec {
                width: d.width * k,
                depth: d.depth * k,
                front_height: d.front_height * k,
                back_height: d.back_height * k,
                portico: d.portico * k,
                forward: d.forward * k,
                figure: d.figure * k,
                ..d
            })
            .unwrap();
        }
        assert!(public_library(&LibrarySpec { side_bays: 10, ..d }).is_err());
    }
}
