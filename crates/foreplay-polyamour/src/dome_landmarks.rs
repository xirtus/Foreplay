// SPDX-License-Identifier: MPL-2.0
//! St Paul's in London, the cathedral of Berlin and the dome of Florence, from outside
//! (`foreplay-polyamour::dome_landmarks`).
//!
//! Licensed under `MPL-2.0`.
//!
//! The front looks along +Z, the great dome stands over the origin, Y = 0 is the ground there.
//! Published sizes are named at the fields of the specs; everything else is estimated from the
//! canon of the orders and from public photographs, and follows from the published sizes.

use crate::building_model::{BuildingModel, Storey, Stuff};
use crate::building_trim::*;
use crate::classical::*;
use crate::classical_column::*;
use crate::classical_run::*;
use crate::classical_wall::*;
use crate::dome_kit::*;
use crate::gothic::{self, Kit};
use crate::gothic_landmarks::gable as steep_gable;
use crate::landmark_set::{Landmark, built};
use crate::roman_arch::Cell;
use crate::wall_relief::{CofferSpec, bracket_gallery, coffers};
use bevy_math::{DMat3, DVec2, DVec3};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

pub const SET: &[Landmark] = &[
    Landmark {
        id: "st_pauls",
        name: "St Paul's Cathedral",
        place: "London",
        year: 1710,
        style: "English Baroque",
        build: || built(st_pauls(&StPaulsSpec::default())),
    },
    Landmark {
        id: "berlin_cathedral",
        name: "Berlin Cathedral",
        place: "Berlin",
        year: 1905,
        style: "Neo-Renaissance",
        build: || built(berlin_cathedral(&BerlinSpec::default())),
    },
    Landmark {
        id: "florence_dome",
        name: "Cathedral of Florence",
        place: "Florence",
        year: 1436,
        style: "Renaissance",
        build: || built(florence_dome(&FlorenceSpec::default())),
    },
];

// ---------------------------------------------------------------------------------------------
// Walls with an order before them

/// What fills a bay between two pairs of pilasters.
#[derive(Clone, Copy, Debug, PartialEq)]
struct BayStyle {
    width: f64,
    height: f64,
    /// Over the foot of the order.
    sill: f64,
    /// Stone at the back instead of glass.
    blind: bool,
    /// Gable on two little columns round it.
    aedicule: bool,
    swag: bool,
}

/// One storey of a front: an order on a dado, and the wall behind it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Level {
    /// Where the wall starts, where the order stands, and the top of the cornice.
    foot: f64,
    order_foot: f64,
    top: f64,
    order: Order,
    pitch: f64,
    /// Two pilasters at each joint of the bays instead of one.
    paired: bool,
    bay: BayStyle,
    thick: f64,
    course: f64,
    edge: f64,
    stuff: Stuff,
}

impl Level {
    fn d(&self) -> f64 {
        let c = self.order.canon();
        (self.top - self.order_foot) / (c.height + c.entablature())
    }
    fn neck(&self) -> f64 {
        self.order_foot + self.d() * self.order.canon().height
    }
    fn out(&self) -> f64 {
        self.d() * 0.2
    }
}

struct Shapes {
    blocks: Blocks,
    pilaster: ColumnShapes,
    little: ColumnShapes,
    glass: [u32; 2],
    dark: u32,
    hood: u32,
    swag: u32,
    frame: u32,
}

fn shapes_of(m: &mut BuildingModel, l: &Level) -> Shapes {
    let (d, b, st) = (l.d(), l.bay, l.stuff);
    let pil = ColumnSpec {
        fluted: false,
        ..ColumnSpec::new(l.order, d, st)
    };
    let small = b.width * 0.135;
    let arch = opening_line(b.width, b.height);
    Shapes {
        blocks: Blocks::default(),
        pilaster: pilaster_shapes(m, &pil, d * 0.88, l.out()),
        little: pilaster_shapes(
            m,
            &ColumnSpec {
                height: Some(b.height + b.width * 0.10),
                fluted: false,
                ..ColumnSpec::new(Order::Corinthian, small, st)
            },
            small,
            small * 0.9,
        ),
        glass: glazing(m, b.width, b.height, Opening::Arched),
        dark: m.shape(plate(&arch, -0.05, 0.0, 0.0), Stuff::Dark),
        hood: m.shape(hood(b.width * 0.76, Hood::Triangular), st),
        swag: m.shape(swag(b.width * 1.15), st),
        frame: m.shape(arch_frame(b.width, b.height, b.width * 0.13), st),
    }
}

fn opening_line(w: f64, h: f64) -> Vec<DVec2> {
    let r = w * 0.5;
    let mut p = vec![v2(-r, 0.0), v2(r, 0.0)];
    p.extend((0..=16).map(|i| {
        let a = PI * f64::from(i) / 16.0;
        v2(r * a.cos(), h - r + r * a.sin())
    }));
    p
}

/// Moulded band round an arched opening, with a key stone.
fn arch_frame(w: f64, h: f64, s: f64) -> crate::building_pieces::PieceMesh {
    let r = w * 0.5;
    let p = [
        v2(s, -0.02),
        v2(s, s * 0.32),
        v2(s * 0.80, s * 0.36),
        v2(s * 0.62, s * 0.24),
        v2(s * 0.30, s * 0.20),
        v2(s * 0.26, s * 0.12),
        v2(0.0, s * 0.10),
        v2(0.0, -0.10),
        v2(s * 0.5, -0.10),
    ];
    let mut f = vec![Frame {
        at: v3(r, 0.0, 0.0),
        out: DVec3::X,
        up: DVec3::Z,
    }];
    f.extend((0..=18).map(|i| {
        let a = PI * f64::from(i) / 18.0;
        let o = v3(a.cos(), a.sin(), 0.0);
        Frame {
            at: v3(0.0, h - r, 0.0) + o * r,
            out: o,
            up: DVec3::Z,
        }
    }));
    f.push(Frame {
        at: v3(-r, 0.0, 0.0),
        out: DVec3::NEG_X,
        up: DVec3::Z,
    });
    let mut m = run_profile(&p, &f, false);
    join(
        &mut m,
        &shifted(
            plate(
                &[
                    v2(-s * 0.55, -s * 0.2),
                    v2(s * 0.55, -s * 0.2),
                    v2(s * 0.85, s * 1.5),
                    v2(-s * 0.85, s * 1.5),
                ],
                -0.05,
                s * 0.75,
                s * 0.1,
            ),
            v3(0.0, h, 0.0),
        ),
    );
    m
}

/// Wall of one straight or curved stretch from `u[0]` to `u[1]`, with its order, windows and swags.
/// `set` moves the first and last pilasters in from the ends. Returns the bays' middles.
fn front(
    m: &mut BuildingModel,
    sh: &mut Shapes,
    f: &Face,
    u: [f64; 2],
    set: [f64; 2],
    l: &Level,
) -> Vec<f64> {
    let (d, b) = (l.d(), l.bay);
    let (a, e) = (u[0] + set[0], u[1] - set[1]);
    let n = ((e - a) / l.pitch).round().max(1.0) as usize;
    let at = |i: usize| a + (e - a) * i as f64 / n as f64;
    let mids: Vec<f64> = (0..n).map(|i| (at(i) + at(i + 1)) * 0.5).collect();
    let (r, side) = (b.width * 0.5, b.width * 0.5 + (b.width * 0.24).max(0.35));
    let (sill, spring) = (l.order_foot + b.sill, l.order_foot + b.sill + b.height - r);
    let top = spring + side;
    let fits = (e - a) / n as f64 > 2.0 * side + d * if l.paired { 2.9 } else { 1.1 };
    let holes: Vec<Hole> = if fits {
        mids.iter()
            .map(|&c| Hole {
                u: [c - side, c + side],
                y: [sill, top],
            })
            .collect()
    } else {
        vec![]
    };
    let spec = AshlarSpec {
        thick: l.thick,
        course: l.course,
        length: l.course * 2.5,
        edge: l.edge,
        stuff: l.stuff,
    };
    ashlar(m, &mut sh.blocks, f, u, [l.foot, l.neck()], &holes, &spec);
    if fits {
        for &c in &mids {
            for (x0, x1) in [(c - side, c - r), (c + r, c + side)] {
                ashlar(m, &mut sh.blocks, f, [x0, x1], [sill, spring], &[], &spec);
            }
            arch_cell(m, f, [c - side, c + side], [spring, top], r, 11, &spec);
            let bears = m.bears;
            m.bears = false;
            if b.blind {
                ashlar(
                    m,
                    &mut sh.blocks,
                    &shift_face(f, -l.thick * 0.55),
                    [c - side, c + side],
                    [sill, top],
                    &[],
                    &AshlarSpec {
                        thick: l.thick * 0.44,
                        ..spec
                    },
                );
            } else {
                for g in sh.glass {
                    f.put(m, g, c, sill, -l.thick * 0.45);
                }
                f.put(m, sh.dark, c, sill, -l.thick * 0.85);
            }
            f.put(m, sh.frame, c, sill, 0.0);
            if b.aedicule {
                for x in [-1.0, 1.0] {
                    let (q, o) = f.at(c + x * b.width * 0.73, sill, 0.0);
                    stand_column(m, &sh.little, q, yaw_of(o), DVec3::ONE);
                }
                f.put(m, sh.hood, c, sill + b.height + b.width * 0.02, 0.0);
            }
            if b.swag {
                f.put(m, sh.swag, c, (top + l.neck()) * 0.5 + b.width * 0.16, 0.0);
            }
            m.bears = bears;
        }
    }
    let e = if l.paired { d * 0.74 } else { 0.0 };
    for i in 0..=n {
        let xs = if l.paired {
            vec![at(i) - e, at(i) + e]
        } else {
            vec![at(i)]
        };
        for x in xs {
            let (q, o) = f.at(x, l.order_foot, 0.0);
            stand_column(m, &sh.pilaster, q, yaw_of(o), DVec3::ONE);
        }
    }
    mids
}

fn shift_face(f: &Face, d: f64) -> Face {
    match *f {
        Face::Flat { origin, out } => Face::Flat {
            origin: origin + out * d,
            out,
        },
        Face::Arc {
            centre,
            radius,
            start,
        } => Face::Arc {
            centre,
            radius: radius + d,
            start,
        },
    }
}

/// Face through two points at Y = 0, anticlockwise seen from above; `u` runs from minus to plus half
/// the length.
fn face_of(a: DVec2, b: DVec2) -> (Face, f64) {
    let (p, q) = (v3(a.x, 0.0, a.y), v3(b.x, 0.0, b.y));
    let out = (q - p).cross(DVec3::Y).normalize_or(DVec3::Z);
    (
        Face::Flat {
            origin: (p + q) * 0.5,
            out,
        },
        p.distance(q) * 0.5,
    )
}

/// Fronts along an outline given as (x, z) anticlockwise from above, with the entablatures over
/// them. `skip` says which sides stay open.
fn storeys(
    m: &mut BuildingModel,
    line: &[DVec2],
    levels: &[Level],
    skip: &dyn Fn(usize, usize) -> bool,
) {
    let n = line.len();
    for (k, l) in levels.iter().enumerate() {
        m.storey = k as u16;
        let mut sh = shapes_of(m, l);
        for i in 0..n {
            if skip(i, k) {
                continue;
            }
            let (p, a, b, q) = (
                line[(i + n - 1) % n],
                line[i],
                line[(i + 1) % n],
                line[(i + 2) % n],
            );
            let (f, half) = face_of(a, b);
            let turn = |a: DVec2, b: DVec2, c: DVec2| (b - a).perp_dot(c - b);
            // negative = outside corner in this frame
            let end_out = turn(a, b, q) < 0.0;
            let start_out = turn(p, a, b) < 0.0;
            let inset = l.d() * if l.paired { 1.28 } else { 0.55 };
            let set = |out: bool| if out { inset } else { inset + l.out() + 0.05 };
            let u1 = if end_out { half - l.thick } else { half };
            front(
                m,
                &mut sh,
                &f,
                [-half, u1],
                [set(start_out), set(end_out) - (half - u1)],
                l,
            );
        }
        let run = Run::new(line.iter().map(|p| v3(p.x, l.neck(), p.y)).collect(), true);
        entablature(
            m,
            &run,
            &EntablatureSpec {
                order: l.order,
                diameter: l.d(),
                tall: 1.0,
                face: l.out(),
                back: l.thick,
                stone: 2.6,
                bearings: vec![],
                triglyphs: vec![],
                crown: true,
                stuff: l.stuff,
            },
        );
    }
}

/// Rough stone foot of the walls from the ground up to `y`.
fn plinth(m: &mut BuildingModel, line: &[DVec2], y: f64, out: f64, stuff: Stuff) {
    let run = Run::new(line.iter().map(|p| v3(p.x, 0.0, p.y)).collect(), true);
    let h = y / (y / 0.7).round().max(1.0);
    let mut at = 0.0;
    while at + h < y + 0.01 {
        let last = at + h * 1.5 > y;
        let (a, b, o) = (at, at + h, out);
        let p = if last {
            vec![
                v2(-1.0, a),
                v2(o, a),
                v2(o, a + h * 0.25),
                v2(o + 0.10, a + h * 0.45),
                v2(o + 0.10, b - 0.10),
                v2(o, b),
                v2(-1.0, b),
            ]
        } else {
            vec![
                v2(-1.0, a),
                v2(o - 0.03, a),
                v2(o, a + 0.03),
                v2(o, b - 0.03),
                v2(o - 0.03, b),
                v2(-1.0, b),
            ]
        };
        for (s, e) in run.stones(1.9, &[]) {
            m.once(run_profile(&p, &run.frames(s, e), false), stuff);
        }
        at += h;
    }
}

/// Flat roof in strips `along` X, from (x0, z0) to (x1, z1) under the height `y`.
fn deck(m: &mut BuildingModel, x: [f64; 2], z: [f64; 2], y: f64, stuff: Stuff) {
    let n = ((z[1] - z[0]) / 2.4).round().max(1.0);
    for i in 0..n as usize {
        let q = |i: usize| z[0] + (z[1] - z[0]) * i as f64 / n;
        m.block(
            v3(x[0], y - 0.35, q(i) + 0.002),
            v3(x[1], y, q(i + 1) - 0.002),
            0.03,
            stuff,
        );
    }
}

/// Sheet roof with rolled joints over a rectangle; the ridge runs along Z, or along X when `cross`.
#[allow(clippy::too_many_arguments)]
fn ridge_roof(
    m: &mut BuildingModel,
    half: f64,
    from: f64,
    to: f64,
    eaves: f64,
    rise: f64,
    cross: bool,
    stuff: Stuff,
) {
    let mut r = BuildingModel {
        bears: false,
        ..Default::default()
    };
    let n = ((to - from) / 1.6).round().max(1.0);
    for i in 0..n as usize {
        let q = |i: usize| from + (to - from) * i as f64 / n;
        let (a, b) = (q(i), q(i + 1));
        let sec = [
            v2(-half, 0.0),
            v2(half, 0.0),
            v2(half, 0.15),
            v2(0.0, rise + 0.15),
            v2(-half, 0.15),
        ];
        r.once(shifted(plate(&sec, a, b, 0.0), v3(0.0, eaves, 0.0)), stuff);
        for e in [-1.0, 1.0] {
            r.once(
                tube(
                    &[
                        v3(e * half, eaves + 0.16, b),
                        v3(0.0, eaves + rise + 0.16, b),
                    ],
                    0.055,
                    6,
                ),
                stuff,
            );
        }
    }
    r.once(
        tube(
            &[
                v3(0.0, eaves + rise + 0.18, from),
                v3(0.0, eaves + rise + 0.18, to),
            ],
            0.12,
            8,
        ),
        stuff,
    );
    let s = m.storey;
    merge(m, &r, DVec3::ZERO, if cross { FRAC_PI_2 } else { 0.0 }, s);
}

/// Statues on the points, looking along `yaw`.
fn figures(m: &mut BuildingModel, at: &[(DVec3, f64)], h: f64, stuff: Stuff) {
    let bears = m.bears;
    m.bears = false;
    let s = [0, 1, 2, 3].map(|k| m.shape(statue(h, k), stuff));
    for (i, (p, yaw)) in at.iter().enumerate() {
        m.stand(s[(i * 7 + 2) % 4], *p, *yaw);
    }
    m.bears = bears;
}

/// Turned vase with a flame, `h` high.
fn urn(h: f64) -> crate::building_pieces::PieceMesh {
    let p = [
        (0.0, 0.0),
        (0.20, 0.0),
        (0.20, 0.08),
        (0.10, 0.12),
        (0.08, 0.20),
        (0.20, 0.30),
        (0.27, 0.45),
        (0.26, 0.56),
        (0.17, 0.62),
        (0.21, 0.66),
        (0.21, 0.70),
        (0.10, 0.74),
        (0.13, 0.82),
        (0.07, 0.93),
        (0.0, 1.0),
    ];
    turned(&p.map(|q| v2(q.0 * h, q.1 * h)), 18)
}

/// Clock of the radius `r` on the plane Z = 0.
fn clock(m: &mut BuildingModel, at: DVec3, yaw: f64, r: f64) {
    let ring = |r: f64| -> Vec<DVec2> {
        (0..40)
            .map(|i| {
                let a = TAU * f64::from(i) / 40.0;
                v2(a.cos(), a.sin()) * r
            })
            .collect()
    };
    let mut gold = frame_ring(&ring(r), r * 0.05, 0.03, 0.08, 0.01);
    join(
        &mut gold,
        &frame_ring(&ring(r * 0.72), r * 0.025, 0.03, 0.07, 0.005),
    );
    for i in 0..12 {
        let a = TAU * f64::from(i) / 12.0;
        let d = v3(a.sin(), a.cos(), 0.0) * r;
        join(
            &mut gold,
            &tube(
                &[d * 0.76 + DVec3::Z * 0.05, d * 0.93 + DVec3::Z * 0.05],
                r * 0.025,
                5,
            ),
        );
    }
    for (a, l, w) in [(0.9f64, 0.50, 0.035), (4.1, 0.82, 0.022)] {
        let d = v3(a.sin(), a.cos(), 0.0) * r;
        join(
            &mut gold,
            &tube(
                &[d * -0.12 + DVec3::Z * 0.09, d * l + DVec3::Z * 0.09],
                r * w,
                5,
            ),
        );
    }
    let g = m.shape(gold, Stuff::Gilt);
    let f = m.shape(plate(&ring(r), -0.02, 0.04, 0.0), Stuff::Slate);
    m.stand(g, at, yaw);
    m.stand(f, at, yaw);
}

/// Open run of columns with its entablature: `x` are the columns' places on the line Z = `z`.
fn portico_columns(m: &mut BuildingModel, x: &[f64], z: f64, l: &Level, fluted: bool) {
    let c = column_shapes(
        m,
        &ColumnSpec {
            fluted,
            ..ColumnSpec::new(l.order, l.d(), l.stuff)
        },
    );
    let back = l.out() - c.neck;
    for &x in x {
        let ids = stand_column(m, &c, v3(x, l.order_foot, z + back), 0.0, DVec3::ONE);
        press_stack(m, &ids);
    }
}

/// Gable with a relief and statues on it, on the front `z`.
fn gable(m: &mut BuildingModel, l: &Level, half: f64, z: f64, pitch: f64, statues: f64) -> f64 {
    let s = PedimentSpec {
        order: l.order,
        diameter: l.d(),
        half,
        pitch,
        front: z + l.out(),
        foot: l.top,
        back: 1.2,
        stone: 2.0,
        stuff: l.stuff,
    };
    let top = pediment(m, &s);
    // relief: figures sunk into the back wall, smaller towards the corners
    let rise = half * pitch;
    for i in -4i32..=4 {
        let x = f64::from(i) * half * 0.17;
        let h = (rise * (1.0 - x.abs() / half) - 0.25).min(rise * 0.72);
        if h > 0.5 {
            let id = m.shape(statue(h, (i + 7) as u32), l.stuff);
            m.stand(
                id,
                v3(x, l.top + 0.15, z + l.out() + 0.12),
                f64::from(i) * -0.12,
            );
        }
    }
    if statues > 0.0 {
        let y = |x: f64| top - (x.abs() * pitch) - 0.05;
        figures(
            m,
            &[
                (v3(0.0, y(0.0), z + 0.2), 0.0),
                (v3(-half * 0.98, y(half * 0.92), z), -0.2),
                (v3(half * 0.98, y(half * 0.92), z), 0.2),
            ],
            statues,
            l.stuff,
        );
    }
    top
}

// ---------------------------------------------------------------------------------------------
// St Paul's

/// St Paul's Cathedral, London; metres. Sources:
/// <https://en.wikipedia.org/wiki/St_Paul%27s_Cathedral> for the height, length, widths, the west
/// parapet and the inner dome; "London and its Environs" (1927) for the west front and the towers;
/// Thornbury, "Old and New London", for the outside diameter of 112 ft and the gallery round the
/// lantern; the stone gallery is at 173 ft (waymarking.com, after the cathedral's guide).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StPaulsSpec {
    /// 518 ft with the west steps' portico.
    pub length: f64,
    /// Nave with its aisles, 121 ft.
    pub nave: f64,
    /// Across the transepts, 246 ft.
    pub transepts: f64,
    /// 180 ft.
    pub west_front: f64,
    /// 221 ft.
    pub towers: f64,
    /// Ground to the top of the west parapet, about 110 ft.
    pub parapet: f64,
    /// 112 ft.
    pub dome_diameter: f64,
    /// 173 ft.
    pub stone_gallery: f64,
    /// 274 ft 9 in over the nave floor.
    pub golden_gallery: f64,
    /// To the top of the cross, 365 ft.
    pub height: f64,
    /// Columns round the drum; every fourth gap is filled.
    pub columns: u32,
    pub bay: f64,
}

impl Default for StPaulsSpec {
    fn default() -> Self {
        let ft = 0.3048;
        Self {
            length: 158.0,
            nave: 121.0 * ft,
            transepts: 246.0 * ft,
            west_front: 180.0 * ft,
            towers: 221.0 * ft,
            parapet: 110.0 * ft,
            dome_diameter: 112.0 * ft,
            stone_gallery: 173.0 * ft,
            golden_gallery: 274.75 * ft,
            height: 365.0 * ft,
            columns: 32,
            bay: 7.6,
        }
    }
}

impl StPaulsSpec {
    fn check(&self) -> Result<(), ClassicalError> {
        check_size("nave", self.nave, 16.0, 80.0)?;
        check_size(
            "west_front",
            self.west_front,
            self.nave * 1.15,
            self.nave * 2.2,
        )?;
        check_size(
            "transepts",
            self.transepts,
            self.nave * 1.4,
            self.nave * 3.5,
        )?;
        check_size("length", self.length, self.nave * 3.2, self.nave * 8.0)?;
        check_size("dome_diameter", self.dome_diameter, 8.0, self.nave * 1.05)?;
        check_size("parapet", self.parapet, 15.0, 70.0)?;
        check_size(
            "stone_gallery",
            self.stone_gallery,
            self.parapet * 1.3,
            self.parapet * 2.5,
        )?;
        check_size(
            "golden_gallery",
            self.golden_gallery,
            self.stone_gallery + self.dome_diameter * 0.55,
            self.stone_gallery + self.dome_diameter * 1.4,
        )?;
        check_size(
            "height",
            self.height,
            self.golden_gallery * 1.1,
            self.golden_gallery * 1.7,
        )?;
        check_size(
            "towers",
            self.towers,
            self.parapet * 1.6,
            self.parapet * 3.0,
        )?;
        check_count("columns", self.columns, 12, 64)?;
        check_size("bay", self.bay, 5.5, 14.0)
    }
    /// Where the west front stands on Z, the origin being the middle of the dome.
    pub fn west(&self) -> f64 {
        self.length * 0.525
    }
}

fn floor_outline(line: &[DVec2], back: f64) -> Vec<DVec2> {
    crate::building_openings::inset_outline(
        &line.iter().map(|p| v2(p.x, -p.y)).collect::<Vec<_>>(),
        back,
    )
}

/// Builds the cathedral as seen from outside.
pub fn st_pauls(s: &StPaulsSpec) -> Result<BuildingModel, ClassicalError> {
    s.check()?;
    let st = Stuff::Limestone;
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let k = s.parapet / 33.53;
    let (hw, hn, ht) = (s.west_front * 0.5, s.nave * 0.5, s.transepts * 0.5);
    let west = s.west();
    let tower = s.west_front * 0.238;
    let (wb, tr) = (west - tower * 1.62, hn * 0.95);
    let ap = hn * 0.44;
    let east = west - s.length + ap;
    let mut line = vec![
        v2(-hw, west),
        v2(hw, west),
        v2(hw, wb),
        v2(hn, wb),
        v2(hn, tr),
        v2(ht, tr),
        v2(ht, -tr),
        v2(hn, -tr),
        v2(hn, east),
        v2(ap, east),
    ];
    let west_side = 0;
    let (te, tw) = (5usize, line.len() + 14);
    line.extend((1..12).map(|i| {
        let a = FRAC_PI_2 + PI * f64::from(i) / 12.0;
        v2(a.sin() * ap, east + a.cos() * ap)
    }));
    line.extend([
        v2(-ap, east),
        v2(-hn, east),
        v2(-hn, -tr),
        v2(-ht, -tr),
        v2(-ht, tr),
        v2(-hn, tr),
        v2(-hn, wb),
        v2(-hw, wb),
    ]);
    debug_assert!(tw < line.len());
    let foot = 2.95 * k;
    let low = Level {
        foot,
        order_foot: foot,
        top: 18.2 * k,
        order: Order::Corinthian,
        pitch: s.bay,
        paired: true,
        bay: BayStyle {
            width: 2.7 * k,
            height: 6.6 * k,
            sill: 2.3 * k,
            blind: false,
            aedicule: false,
            swag: true,
        },
        thick: 1.2,
        course: 0.86 * k,
        edge: 0.032,
        stuff: st,
    };
    let bal = 1.75 * k;
    let high = Level {
        foot: low.top,
        order_foot: low.top + 0.95 * k,
        top: s.parapet - bal,
        order: Order::Composite,
        bay: BayStyle {
            width: 2.5 * k,
            height: 5.3 * k,
            sill: 1.3 * k,
            blind: true,
            aedicule: true,
            swag: false,
        },
        ..low
    };
    for (y0, y1, l) in [
        (0.0, foot, &low),
        (foot, low.top, &low),
        (low.top, high.top, &high),
    ] {
        m.storeys.push(Storey {
            outline: floor_outline(&line, l.thick),
            holes: vec![],
            elevation: y0,
            height: y1 - y0,
        });
    }
    let last = 2u16;
    let n = line.len();
    let arc = 9..=20usize;
    m.storey = 0;
    plinth(&mut m, &line, foot, low.out() + 0.12, st);
    storeys(&mut m, &line, &[low, high], &|i, _| {
        i == west_side || i == te || i == tw || arc.contains(&i)
    });
    m.pieces
        .iter_mut()
        .for_each(|p| p.storey = p.storey.min(last));
    // ---- apse ----
    let apse = Face::Arc {
        centre: v3(0.0, 0.0, east),
        radius: ap,
        start: PI,
    };
    for l in [&low, &high] {
        let mut sh = shapes_of(&mut m, l);
        let e = ap * FRAC_PI_2;
        let narrow = Level {
            pitch: e * 2.0 / 3.0,
            paired: false,
            ..*l
        };
        front(&mut m, &mut sh, &apse, [-e, e], [l.d() * 0.6; 2], &narrow);
    }
    // ---- roofs ----
    m.storey = last;
    let y = high.top - 0.5 * k;
    let lead = Stuff::Lead;
    deck(
        &mut m,
        [-hw + 0.9, hw - 0.9],
        [wb + 0.9, west - 1.2],
        y,
        lead,
    );
    deck(&mut m, [-hn + 0.9, hn - 0.9], [tr, wb + 0.9], y, lead);
    deck(
        &mut m,
        [-ht + 0.9, ht - 0.9],
        [-tr + 0.9, tr - 0.9],
        y,
        lead,
    );
    deck(
        &mut m,
        [-hn + 0.9, hn - 0.9],
        [east + 0.9, -tr + 0.9],
        y,
        lead,
    );
    let span = hn * 0.46;
    let rise = span * 0.42;
    let base_r = s.dome_diameter * 0.5 * 1.24;
    ridge_roof(&mut m, span, base_r * 0.9, west - 1.0, y, rise, false, lead);
    ridge_roof(&mut m, span, east, -base_r * 0.9, y, rise, false, lead);
    for (a, b) in [(base_r * 0.9, ht - 1.0), (-ht + 1.0, -base_r * 0.9)] {
        ridge_roof(&mut m, span, a, b, y, rise, true, lead);
    }
    // half dome over the apse
    let form = DomeForm::round(ap * 0.96, DomeProfile::Round { rise: 0.5 });
    shell(&mut m, v3(0.0, y, east), &ShellSpec::new(form, Cover::Lead));

    // ---- balustrade round the roof, without the west front ----
    let from_tower = v2(hw, west - tower - 0.2);
    let mut open = vec![from_tower];
    open.extend(line[2..].iter().copied());
    open.push(v2(-hw, from_tower.y));
    // the transept ends carry gables
    let b = BalustradeSpec {
        post: 1.15 * k,
        thick: 0.55 * k,
        pitch: 0.42 * k,
        ..BalustradeSpec::new(bal, st)
    };
    let gable_half = tr * 0.56;
    let cut = |v: &[DVec2]| Run::new(v.iter().map(|p| v3(p.x, high.top, p.y)).collect(), false);
    let parts = [
        [&open[..5], &[v2(ht, gable_half + 0.8)][..]].concat(),
        [
            &[v2(ht, -gable_half - 0.8)][..],
            &open[5..n - 5],
            &[v2(-ht, -gable_half - 0.8)][..],
        ]
        .concat(),
        [&[v2(-ht, gable_half + 0.8)][..], &open[n - 5..]].concat(),
    ];
    let mut on_posts = Vec::new();
    for p in &parts {
        let run = cut(p);
        let mut posts = vec![0.6 * k];
        for q in run.stretches() {
            let c = ((q.to - q.from) / (s.bay * 0.5)).round().max(1.0);
            posts.extend((0..=c as usize).map(|i| q.from + (q.to - q.from) * i as f64 / c));
        }
        posts.retain(|x| *x > 0.4 && *x < run.length() - 0.4);
        posts.sort_by(f64::total_cmp);
        posts.dedup_by(|a, b| (*a - *b).abs() < 1.6 * k);
        balustrade(&mut m, &run, &posts, &b);
        on_posts.extend(posts.iter().map(|x| run.at(*x).0));
    }

    // ---- west portico ----
    let inner = hw - tower;
    let d = low.d();
    let pair = 0.80 * d;
    let mids = [0.26, 0.575, 0.89].map(|t| t * (inner - 0.2));
    let axes = |n: usize| -> Vec<f64> {
        mids[..n]
            .iter()
            .flat_map(|x| [x - pair, x + pair])
            .flat_map(|x| [-x, x])
            .collect()
    };
    m.storey = 0;
    portico_columns(&mut m, &axes(3), west, &low, true);
    m.storey = 1;
    portico_columns(&mut m, &axes(2), west, &high, true);
    let deep = tower * 0.50;
    for (l, w, z) in [
        (&low, inner, west - deep),
        (&high, inner, west - deep * 0.72),
    ] {
        let mut sh = shapes_of(&mut m, l);
        let f = Face::Flat {
            origin: v3(0.0, 0.0, z),
            out: DVec3::Z,
        };
        let open = Level {
            pitch: inner * 0.63,
            bay: BayStyle {
                blind: false,
                aedicule: false,
                ..l.bay
            },
            ..*l
        };
        front(&mut m, &mut sh, &f, [-w, w], [d; 2], &open);
        for e in [-1.0, 1.0] {
            // cheeks of the towers
            let (a, b) = (v2(e * w, west - 0.9), v2(e * w, z));
            let (f, h) = if e < 0.0 {
                face_of(a, b)
            } else {
                face_of(b, a)
            };
            let spec = AshlarSpec {
                thick: l.thick,
                course: l.course,
                length: l.course * 2.5,
                edge: l.edge,
                stuff: st,
            };
            ashlar(
                &mut m,
                &mut sh.blocks,
                &f,
                [-h, h],
                [l.foot, l.neck()],
                &[],
                &spec,
            );
        }
        deck(&mut m, [-w, w], [z, west - 0.4], l.neck() + 0.4, st);
    }
    for e in [-1.0, 1.0] {
        // the upper floor is narrower: a piece of wall beside its columns
        let mut sh = Blocks::default();
        let x0 = mids[1] + pair + high.d() * 0.9;
        let (f, h) = if e > 0.0 {
            face_of(v2(x0, west - 0.5), v2(inner, west - 0.5))
        } else {
            face_of(v2(-inner, west - 0.5), v2(-x0, west - 0.5))
        };
        ashlar(
            &mut m,
            &mut sh,
            &f,
            [-h, h],
            [high.foot, high.neck()],
            &[],
            &AshlarSpec {
                thick: 1.2,
                course: high.course,
                length: 2.0,
                edge: high.edge,
                stuff: st,
            },
        );
    }
    m.storey = 1;
    let bal_run = |a: f64, b: f64, y: f64, z: f64| Run::new(vec![v3(a, y, z), v3(b, y, z)], false);
    for w in [
        [-mids[1] + pair, -mids[0] - pair],
        [-mids[0] + pair, mids[0] - pair],
        [mids[0] + pair, mids[1] - pair],
    ] {
        let r = bal_run(w[0], w[1], low.top, west - high.d() * 0.35);
        let l = r.length();
        balustrade(
            &mut m,
            &r,
            &[0.3, l - 0.3],
            &BalustradeSpec {
                post: 0.4,
                ..BalustradeSpec::new(1.1 * k, st)
            },
        );
    }
    m.storey = last;
    let gh = mids[1] + pair + high.d() * 0.62;
    gable(&mut m, &high, gh, west, 0.46, 4.3 * k);
    // towers' front bays come with the outline: they were left open with the portico
    for e in [-1.0, 1.0] {
        for l in [&low, &high] {
            m.storey = if l.foot < foot + 0.1 { 0 } else { 1 };
            let mut sh = shapes_of(&mut m, l);
            let (f, h) = if e < 0.0 {
                face_of(v2(-hw, west), v2(-inner, west))
            } else {
                face_of(v2(inner, west), v2(hw, west))
            };
            let (a, z) = if e < 0.0 { (-h, h) } else { (-h, h - l.thick) };
            let i = l.d() * 1.28;
            front(
                &mut m,
                &mut sh,
                &f,
                [a, z],
                [i, i - (h - z)],
                &Level { pitch: tower, ..*l },
            );
        }
    }
    // floor and steps
    m.storey = 0;
    let front_edge = west + 1.5 * k;
    deck(
        &mut m,
        [-inner, inner],
        [west - deep, front_edge],
        foot,
        Stuff::Paving,
    );
    m.block(
        v3(-inner, 0.0, west - deep),
        v3(inner, foot - 0.36, front_edge - 0.05),
        0.02,
        st,
    );
    let steps = (foot / 0.150).round() as u32;
    let wide = inner * 2.0;
    let half_way = steps / 2;
    let r = foot / f64::from(steps);
    let landing = 2.6;
    flight(
        &mut m,
        v3(0.0, foot, front_edge),
        wide,
        r * f64::from(half_way),
        half_way,
        0.40,
        st,
    );
    let z1 = front_edge + 0.40 * f64::from(half_way - 1) + landing;
    let y1 = foot - r * f64::from(half_way);
    m.block(
        v3(-inner - 3.0, 0.0, front_edge - 0.5),
        v3(inner + 3.0, y1, z1),
        0.02,
        st,
    );
    flight(
        &mut m,
        v3(0.0, y1, z1),
        wide + 6.0,
        y1,
        steps - half_way,
        0.40,
        st,
    );

    // ---- west towers ----
    m.storey = last;
    for e in [-1.0, 1.0] {
        let c = v3(e * (hw - tower * 0.5), high.top, west - tower * 0.5);
        // inner wall behind the cornice, up to the foot of the tower
        let (out, deep, foot) = (tower * 0.5 - 0.10, tower * 0.045 + 1.4, high.neck() - 0.05);
        for i in 0..4 {
            let turn = DMat3::from_rotation_y(FRAC_PI_2 * f64::from(i));
            let n = (2.0 * out / 1.6).ceil().max(2.0);
            let long = (2.0 * out - deep) / n;
            let courses = ((high.top - foot) / 0.8).ceil().max(1.0);
            let tall = (high.top - foot) / courses;
            let stone = m.shape(
                soft_box(v3(-long * 0.5, 0.0, -deep), v3(long * 0.5, tall, 0.0), 0.01),
                st,
            );
            for j in 0..courses as u32 {
                for q in 0..n as u32 {
                    let at =
                        turn * v3(-out + long * (f64::from(q) + 0.5), tall * f64::from(j), out);
                    m.stand(stone, v3(c.x, foot, c.z) + at, FRAC_PI_2 * f64::from(i));
                }
            }
        }
        west_tower(&mut m, c, tower, s.towers - high.top, e > 0.0, st);
    }

    // ---- transept ends ----
    for (e, yaw) in [(1.0, FRAC_PI_2), (-1.0, -FRAC_PI_2)] {
        let mut t = BuildingModel {
            bears: true,
            ..Default::default()
        };
        t.storeys.push(Storey {
            outline: vec![],
            holes: vec![],
            elevation: 0.0,
            height: 1.0,
        });
        let f = Face::Flat {
            origin: DVec3::ZERO,
            out: DVec3::Z,
        };
        let i = low.d() * 1.28;
        for l in [&low, &high] {
            let mut sh = shapes_of(&mut t, l);
            let l2 = Level {
                pitch: tr * 2.0 / 3.0,
                ..*l
            };
            front(
                &mut t,
                &mut sh,
                &f,
                [-tr, tr - l.thick],
                [i, i - l.thick],
                &l2,
            );
        }
        gable(&mut t, &high, gable_half, 0.0, 0.42, 3.2 * k);
        // half-round porch
        let pr = 5.6 * k;
        let pd = low.d() * 0.90;
        let ph = pd * low.order.canon().height;
        let arc = |r: f64, y: f64| {
            Run::new(
                (0..=32)
                    .map(|i| {
                        let a = -FRAC_PI_2 + PI * f64::from(i) / 32.0;
                        v3(r * a.sin(), y, r * a.cos() + 0.6)
                    })
                    .collect(),
                false,
            )
        };
        let run = arc(pr, foot);
        let l = run.length();
        let top = colonnade(
            &mut t,
            &run,
            &ColonnadeSpec {
                column: ColumnSpec {
                    fluted: true,
                    ..ColumnSpec::new(Order::Corinthian, pd, st)
                },
                axes: (0..6).map(|i| l * (0.045 + 0.182 * f64::from(i))).collect(),
                triglyphs_between: 0,
                tall: 1.0,
                back: pd * 0.5,
                stone: 1.8,
                crown: true,
            },
        );
        let c = v3(0.0, 0.0, 0.6);
        ring_slab(
            &mut t,
            c,
            [0.3, pr - pd * 0.3],
            [-FRAC_PI_2, FRAC_PI_2],
            [foot + ph + 0.02, foot + ph + 0.5],
            10,
            0.01,
            st,
        );
        let bal_run = arc(pr + 0.1, top);
        let bl = bal_run.length();
        balustrade(
            &mut t,
            &bal_run,
            &(0..6)
                .map(|i| bl * (0.045 + 0.182 * f64::from(i)))
                .collect::<Vec<_>>(),
            &BalustradeSpec {
                post: pd * 0.95,
                ..BalustradeSpec::new(1.3 * k, st)
            },
        );
        shell(
            &mut t,
            c + DVec3::Y * (top - 0.1),
            &ShellSpec::new(
                DomeForm::round(pr * 0.86, DomeProfile::Round { rise: 0.42 }),
                Cover::Lead,
            ),
        );
        ring_slab(
            &mut t,
            c,
            [0.3, pr + pd * 0.9],
            [-FRAC_PI_2, FRAC_PI_2],
            [0.0, foot],
            14,
            0.02,
            st,
        );
        for i in 0..steps {
            let q = pr + pd * 0.9 + 0.36 * f64::from(i);
            let y = foot - r * f64::from(i + 1);
            if y > 0.02 {
                ring_slab(
                    &mut t,
                    c,
                    [q - 0.02, q + 0.36],
                    [-FRAC_PI_2, FRAC_PI_2],
                    [0.0, y],
                    14,
                    0.012,
                    st,
                );
            }
        }
        merge(&mut m, &t, v3(e * ht, 0.0, 0.0), yaw, 1);
    }
    m.storeys.truncate(3);

    // ---- the great dome ----
    m.storey = last;
    let r = s.dome_diameter * 0.5;
    let order_d = r * 0.0592;
    let ring_h = 13.2 * k;
    let ring = PeristyleSpec {
        radius: r * 1.172,
        wall: r * 0.985,
        count: s.columns,
        column: ColumnSpec {
            fluted: true,
            height: Some(ring_h - order_d * 2.5 - 0.35 * k),
            ..ColumnSpec::new(Order::Corinthian, order_d * 32.0 / f64::from(s.columns), st)
        },
        solid_every: 4,
        pedestal: 0.35 * k,
        balustrade: 1.45 * k,
    };
    let ring = PeristyleSpec {
        column: ColumnSpec {
            height: Some(ring_h - ring.column.diameter * 2.5 - ring.pedestal),
            ..ring.column
        },
        ..ring
    };
    ring.check()?;
    let foot_y = s.stone_gallery - ring.height();
    let base_y = y - 0.3;
    drum(
        &mut m,
        DVec3::Y * base_y,
        &DrumSpec {
            cornice: 0.9 * k,
            plinth: 0.0,
            course: 0.9 * k,
            thick: 2.0,
            ..DrumSpec::new(base_r, foot_y - base_y, s.columns, st)
        },
    );
    let glass = DrumWindow {
        width: r * 0.10,
        height: 6.4 * k,
        sill: 1.9 * k,
        head: Opening::Arched,
        every: 1,
    };
    drum(
        &mut m,
        DVec3::Y * foot_y,
        &DrumSpec {
            window: Some(glass),
            cornice: 0.0,
            plinth: 0.0,
            thick: 1.4,
            course: 0.8 * k,
            ..DrumSpec::new(ring.wall, ring.height(), s.columns, st)
        },
    );
    peristyle(&mut m, DVec3::Y * foot_y, &ring);
    let attic_r = r * 1.025;
    let attic_h = (s.golden_gallery - s.stone_gallery) * 0.255;
    let small = DrumWindow {
        width: r * 0.075,
        height: attic_h * 0.24,
        sill: attic_h * 0.46,
        head: Opening::Flat,
        every: 1,
    };
    drum(
        &mut m,
        DVec3::Y * s.stone_gallery,
        &DrumSpec {
            window: Some(small),
            pilaster: Some((Order::Doric, r * 0.060)),
            cornice: attic_h * 0.13,
            plinth: attic_h * 0.16,
            thick: 1.2,
            course: 0.7 * k,
            ..DrumSpec::new(attic_r, attic_h, s.columns, st)
        },
    );
    let mut y = s.stone_gallery + attic_h;
    for t in [1.012, 0.998] {
        ring_slab(
            &mut m,
            DVec3::Y * y,
            [r * 0.8, r * t],
            [0.0, TAU],
            [0.0, 0.55 * k],
            s.columns as usize,
            0.03,
            st,
        );
        y += 0.55 * k;
    }
    // the gallery is measured from the floor of the nave
    let gallery = s.golden_gallery + foot * 0.5;
    let eye = r * 0.205;
    let form = DomeForm::round(
        r * 0.99,
        DomeProfile::Round {
            rise: (gallery - y) / (r * 0.99) / (1.0f64 - 0.207 * 0.207).sqrt(),
        },
    )
    .with_eye(eye);
    let ribs = RibSpec {
        count: s.columns,
        width: [r * 0.055, r * 0.016],
        height: r * 0.020,
        rolled: true,
        stuff: lead,
    };
    let holes = Lucarne {
        t: 0.83,
        count: 8,
        shift: 0.5,
        width: r * 0.035,
        height: r * 0.05,
        head: Opening::Arched,
        stuff: lead,
    };
    let up = shell(
        &mut m,
        DVec3::Y * y,
        &ShellSpec {
            ribs: Some(ribs),
            lucarnes: vec![holes],
            sheets: [2, 13],
            thick: 0.12,
            ..ShellSpec::new(form, Cover::Lead)
        },
    );
    let y = y + up;
    let rail = eye * 1.13;
    ring_moulding(
        &mut m,
        DVec3::Y * (y - 0.4),
        eye,
        0,
        0.0,
        &ring_cornice(rail - eye + 0.1, 0.45, eye * 0.6),
        1.2,
        st,
    );
    railing(
        &mut m,
        &(0..=32)
            .map(|i| {
                let a = TAU * f64::from(i) / 32.0;
                v3(rail * a.sin(), y + 0.04, rail * a.cos())
            })
            .collect::<Vec<_>>(),
        1.15,
        Stuff::Gilt,
    );
    let ball_cross = 7.0 * k;
    lantern(
        &mut m,
        DVec3::Y * y,
        &LanternSpec {
            bays: 4,
            columns: 2,
            parts: [0.10, 0.50, 0.20],
            cover: Cover::Lead,
            finial_height: ball_cross,
            ..LanternSpec::new(r * 0.180, s.height - y - ball_cross + 0.02)
        },
    );
    Ok(m)
}

/// Upper part of a west tower on a square of the side `w`: clock stage, round belfry with four
/// groups of columns, small temple, bell-shaped cap and pineapple.
fn west_tower(m: &mut BuildingModel, at: DVec3, w: f64, h: f64, with_clock: bool, st: Stuff) {
    let (h1, h2) = (h * 0.215, h * 0.285);
    let half = w * 0.455;
    let r = w * 0.34;
    let face = DrumWindow {
        width: h1 * 0.44,
        height: h1 * 0.44,
        sill: h1 * 0.24,
        head: Opening::Round,
        every: 1,
    };
    let square = |r: f64| r * std::f64::consts::SQRT_2;
    drum(
        m,
        at,
        &DrumSpec {
            sides: 4,
            bays: 4,
            turn: -PI / 4.0,
            thick: 1.0,
            window: Some(face),
            pilaster: Some((Order::Tuscan, w * 0.09)),
            cornice: h1 * 0.12,
            plinth: h1 * 0.12,
            course: h1 * 0.09,
            ..DrumSpec::new(square(half), h1, 4, st)
        },
    );
    if with_clock {
        for i in 0..4 {
            let a = FRAC_PI_2 * f64::from(i);
            clock(
                m,
                at + v3(a.sin() * half, h1 * 0.46, a.cos() * half),
                a,
                h1 * 0.215,
            );
        }
    }
    let y = at + DVec3::Y * h1;
    m.block(
        y - v3(half * 0.94, 0.02, half * 0.94),
        y + v3(half * 0.94, 0.25, half * 0.94),
        0.03,
        st,
    );
    let y = y + DVec3::Y * 0.25;
    let vase = m.shape(urn(h * 0.075), st);
    for i in 0..4 {
        let a = PI * 0.25 + FRAC_PI_2 * f64::from(i);
        m.stand(vase, y + v3(a.sin(), 0.0, a.cos()) * half * 1.20, 0.0);
    }
    // belfry
    let d = (h2 - 0.25) / 12.5;
    let bell = DrumWindow {
        width: r * 0.62,
        height: d * 8.3,
        sill: d * 0.7,
        head: Opening::Arched,
        every: 2,
    };
    drum(
        m,
        y,
        &DrumSpec {
            window: Some(bell),
            cornice: 0.0,
            plinth: d * 0.5,
            course: d * 0.9,
            thick: 0.7,
            ..DrumSpec::new(r, d * 10.0, 8, st)
        },
    );
    let run = ring_run(y, r * 1.20, 0, 0.0);
    let l = run.length();
    let axes = (0..4)
        .flat_map(|i| {
            [-1.35, -0.45, 0.45, 1.35].map(|e| l * (0.125 + 0.25 * f64::from(i)) + e * d * 1.55)
        })
        .collect();
    let top = colonnade(
        m,
        &run,
        &ColonnadeSpec {
            column: ColumnSpec::new(Order::Corinthian, d, st),
            axes,
            triglyphs_between: 0,
            tall: 1.0,
            back: d * 1.1,
            stone: 1.4,
            crown: true,
        },
    );
    ring_slab(
        m,
        v3(at.x, 0.0, at.z),
        [0.2, r * 1.2],
        [0.0, TAU],
        [top - 0.3, top + 0.005],
        12,
        0.01,
        st,
    );
    let vase = m.shape(urn(h * 0.058), st);
    for i in 0..8 {
        let a = PI * 0.125 + PI * 0.25 * f64::from(i);
        m.stand(
            vase,
            v3(at.x, top, at.z) + v3(a.sin(), 0.0, a.cos()) * r * 1.22,
            0.0,
        );
    }
    let rest = at.y + h - top;
    lantern(
        m,
        v3(at.x, top, at.z),
        &LanternSpec {
            bays: 8,
            columns: 1,
            order: Order::Corinthian,
            parts: [0.05, 0.38, 0.13],
            cap: DomeProfile::Bell { rise: 1.0 },
            finial: Finial::Pineapple,
            finial_height: rest * 0.17,
            ..LanternSpec::new(r * 0.80, rest * 0.83)
        },
    );
}

// ---------------------------------------------------------------------------------------------
// Berlin

/// Cathedral of Berlin as it stands since 1983; metres. Sources: <https://de.wikipedia.org/wiki/Berliner_Dom>
/// (98 m high today, 114 m in 1905; 90 m long today; dome 33 m across; cross 15 m) and
/// <https://structurae.net/en/structures/berliner-dom> (73 m wide, dome 33 m).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BerlinSpec {
    /// Along the park, with the wings.
    pub length: f64,
    /// From the front to the river.
    pub width: f64,
    pub height: f64,
    pub dome_diameter: f64,
    /// Ball and cross.
    pub cross: f64,
    /// Ground to the top of the main cornice (estimate).
    pub cornice: f64,
    /// Bays of the side fronts.
    pub bay: f64,
}

impl Default for BerlinSpec {
    fn default() -> Self {
        Self {
            length: 90.0,
            width: 73.0,
            height: 98.0,
            dome_diameter: 33.0,
            cross: 15.0,
            cornice: 26.0,
            bay: 6.6,
        }
    }
}

/// Builds the cathedral: green dome with eight ribs, four corner towers, arched portal.
pub fn berlin_cathedral(s: &BerlinSpec) -> Result<BuildingModel, ClassicalError> {
    check_size("dome_diameter", s.dome_diameter, 14.0, 70.0)?;
    let r = s.dome_diameter * 0.5;
    check_size("length", s.length, r * 4.4, r * 9.0)?;
    check_size("width", s.width, r * 3.4, r * 7.0)?;
    check_size("cornice", s.cornice, 14.0, 45.0)?;
    check_size("height", s.height, s.cornice + r * 3.2, s.cornice + r * 7.0)?;
    check_size("cross", s.cross, 2.0, s.height * 0.25)?;
    check_size("bay", s.bay, 4.5, 12.0)?;
    let st = Stuff::Sandstone;
    let green = Stuff::Verdigris;
    let k = s.cornice / 26.0;
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let hx = s.length * 0.355;
    let (zf, zb) = (s.width * 0.36, -s.width * 0.46);
    let (wing_l, wing_r) = (-s.length * 0.46, s.length * 0.54);
    let (wf, wb) = (zf * 0.55, zb * 0.62);
    let line = [v2(-hx, zf), v2(hx, zf), v2(hx, zb), v2(-hx, zb)];
    let foot = 2.2 * k;
    let ground = Level {
        foot,
        order_foot: foot,
        top: 11.2 * k,
        order: Order::Doric,
        pitch: s.bay,
        paired: false,
        bay: BayStyle {
            width: 2.3 * k,
            height: 4.4 * k,
            sill: 1.5 * k,
            blind: false,
            aedicule: false,
            swag: false,
        },
        thick: 1.2,
        course: 0.8 * k,
        edge: 0.045,
        stuff: st,
    };
    let main = Level {
        foot: ground.top,
        order_foot: ground.top + 0.9 * k,
        top: s.cornice,
        order: Order::Corinthian,
        bay: BayStyle {
            width: 2.3 * k,
            height: 5.6 * k,
            sill: 1.5 * k,
            blind: false,
            aedicule: true,
            swag: true,
        },
        edge: 0.02,
        ..ground
    };
    for (a, b) in [(0.0, foot), (foot, ground.top), (ground.top, main.top)] {
        m.storeys.push(Storey {
            outline: floor_outline(&line, 1.2),
            holes: vec![],
            elevation: a,
            height: b - a,
        });
    }
    plinth(&mut m, &line, foot, 0.35, st);
    storeys(&mut m, &line, &[ground, main], &|i, _| i == 0);
    // ---- front to the park: portal in the middle, towers at the ends ----
    let mid = hx * 0.36;
    for l in [&ground, &main] {
        m.storey = u16::from(l.foot > foot + 0.1);
        let mut sh = shapes_of(&mut m, l);
        for e in [-1.0, 1.0] {
            let (a, b) = if e < 0.0 {
                (v2(-hx, zf), v2(-mid, zf))
            } else {
                (v2(mid, zf), v2(hx, zf))
            };
            let (f, h) = face_of(a, b);
            let i = l.d() * 0.55;
            front(
                &mut m,
                &mut sh,
                &f,
                [-h, h - if e > 0.0 { l.thick } else { 0.0 }],
                [i, i - if e > 0.0 { l.thick } else { 0.0 }],
                l,
            );
        }
    }
    let portal_z = zf + 3.4 * k;
    berlin_portal(&mut m, mid, portal_z, zf, foot, s.cornice, k, st);
    // ---- lower wings ----
    let wing = Level {
        top: ground.top,
        ..ground
    };
    let upper = Level {
        top: s.cornice * 0.80,
        ..main
    };
    for (a, b) in [(wing_l, -hx), (hx, wing_r)] {
        if b - a < 3.0 {
            continue;
        }
        let line = [v2(a, wf), v2(b, wf), v2(b, wb), v2(a, wb)];
        plinth(&mut m, &line, foot, 0.35, st);
        let hidden = if a < 0.0 { 1 } else { 3 };
        storeys(&mut m, &line, &[wing, upper], &|i, _| i == hidden);
        m.storey = 2;
        deck(
            &mut m,
            [a + 0.8, b - 0.8],
            [wb + 0.8, wf - 0.8],
            upper.top - 0.4,
            Stuff::Lead,
        );
        let run = Run::new(line.iter().map(|p| v3(p.x, upper.top, p.y)).collect(), true);
        balustrade(
            &mut m,
            &run,
            &even_posts(&run, s.bay),
            &BalustradeSpec {
                post: 1.0 * k,
                ..BalustradeSpec::new(1.4 * k, st)
            },
        );
    }
    // ---- roof edge: balustrade with statues ----
    m.storey = 2;
    deck(
        &mut m,
        [-hx + 0.8, hx - 0.8],
        [zb + 0.8, zf - 0.8],
        s.cornice - 0.3,
        Stuff::Lead,
    );
    let tw = hx * 0.44;
    let bal = BalustradeSpec {
        post: 1.15 * k,
        ..BalustradeSpec::new(1.7 * k, st)
    };
    let mut stand = Vec::new();
    for (a, b, yaw) in [
        (v2(-hx + tw, zf), v2(-mid - 0.6, zf), 0.0),
        (v2(mid + 0.6, zf), v2(hx - tw, zf), 0.0),
        (v2(hx, zf - tw), v2(hx, zb + tw), FRAC_PI_2),
        (v2(hx - tw, zb), v2(-hx + tw, zb), PI),
        (v2(-hx, zb + tw), v2(-hx, zf - tw), -FRAC_PI_2),
    ] {
        let run = Run::new(
            [a, b].iter().map(|p| v3(p.x, s.cornice, p.y)).collect(),
            false,
        );
        if run.length() < 2.0 {
            continue;
        }
        let c = (run.length() / s.bay).round().max(1.0);
        let posts: Vec<f64> = (0..=c as usize)
            .map(|i| 0.7 + (run.length() - 1.4) * i as f64 / c)
            .collect();
        balustrade(&mut m, &run, &posts, &bal);
        stand.extend(
            posts
                .iter()
                .map(|x| (run.at(*x).0 + DVec3::Y * bal.height, yaw)),
        );
    }
    figures(&mut m, &stand, 3.1 * k, st);
    // ---- corner towers ----
    let dome_foot = s.height - s.cross - r * 0.42;
    let spring = dome_foot - r * 1.24;
    let tower_top = s.cornice + (spring - s.cornice) * 1.30;
    for (x, z) in [
        (-1.0, zf - tw * 0.5),
        (1.0, zf - tw * 0.5),
        (1.0, zb + tw * 0.5),
        (-1.0, zb + tw * 0.5),
    ] {
        berlin_tower(
            &mut m,
            v3(x * (hx - tw * 0.5), s.cornice, z),
            tw,
            tower_top - s.cornice,
            st,
            green,
        );
    }
    // ---- drum and dome ----
    let mid_z = (zf + zb) * 0.5;
    let at = |y: f64| v3(0.0, y, mid_z);
    let base = s.cornice - 0.3;
    let step = (spring - base) * 0.30;
    // square block with short arms under the drum
    drum(
        &mut m,
        at(base),
        &DrumSpec {
            sides: 8,
            bays: 8,
            turn: -PI / 8.0,
            thick: 1.5,
            cornice: step * 0.14,
            plinth: step * 0.1,
            course: 0.8 * k,
            pilaster: Some((Order::Doric, 1.1 * k)),
            ..DrumSpec::new(r * 1.36, step, 8, st)
        },
    );
    ring_slab(
        &mut m,
        at(base + step),
        [r * 0.9, r * 1.30],
        [0.0, TAU],
        [-0.3, 0.02],
        24,
        0.01,
        Stuff::Lead,
    );
    let high = spring - base - step;
    let bays = 16;
    let gap = TAU * r * 1.06 / f64::from(bays);
    let cd = high * 0.80 / 12.5;
    let win = DrumWindow {
        width: gap * 0.42,
        height: high * 0.52,
        sill: high * 0.16,
        head: Opening::Arched,
        every: 1,
    };
    let col = PeristyleSpec {
        radius: r * 1.065,
        wall: r * 1.01,
        count: bays * 2,
        column: ColumnSpec {
            fluted: false,
            ..ColumnSpec::new(Order::Corinthian, cd, st)
        },
        solid_every: 0,
        pedestal: high * 0.05,
        balustrade: 0.0,
    };
    drum(
        &mut m,
        at(base + step),
        &DrumSpec {
            window: Some(win),
            thick: 1.4,
            cornice: high * 0.10,
            plinth: 0.0,
            course: 0.7 * k,
            ..DrumSpec::new(r * 1.01, high, bays, st)
        },
    );
    // columns in pairs beside the windows
    let run = ring_run(at(base + step), col.radius, 0, 0.0);
    let l = run.length();
    let axes = (0..bays)
        .flat_map(|i| [-0.80, 0.80].map(|e| l * (f64::from(i) + 0.5) / f64::from(bays) + e * cd))
        .collect();
    let top = colonnade(
        &mut m,
        &run,
        &ColonnadeSpec {
            column: col.column,
            axes,
            triglyphs_between: 0,
            tall: 1.0,
            back: r * 0.06,
            stone: 1.8,
            crown: true,
        },
    );
    let attic = Run::new(
        (0..64)
            .map(|i| {
                let a = TAU * f64::from(i) / 64.0;
                v3(a.sin() * r * 1.075, top, a.cos() * r * 1.075 + mid_z)
            })
            .collect(),
        true,
    );
    balustrade(
        &mut m,
        &attic,
        &(0..bays)
            .map(|i| attic.length() * (f64::from(i) + 0.5) / f64::from(bays))
            .collect::<Vec<_>>(),
        &BalustradeSpec {
            post: cd * 2.0,
            ..BalustradeSpec::new((spring - top + 0.6).max(1.0), st)
        },
    );
    figures(
        &mut m,
        &(0..bays)
            .filter(|i| i % 2 == 0)
            .map(|i| {
                let a = TAU * (f64::from(i) + 0.5) / f64::from(bays);
                (
                    v3(
                        a.sin() * r * 1.075,
                        top + (spring - top + 0.6).max(1.0),
                        a.cos() * r * 1.075 + mid_z,
                    ),
                    a,
                )
            })
            .collect::<Vec<_>>(),
        2.8 * k,
        st,
    );
    let form = DomeForm {
        turn: PI / 8.0,
        ..DomeForm::round(r, DomeProfile::Round { rise: 1.24 / 0.965 }).with_eye(r * 0.26)
    };
    let ribs = RibSpec {
        count: 8,
        width: [r * 0.17, r * 0.07],
        height: r * 0.035,
        rolled: false,
        stuff: green,
    };
    let round = Lucarne {
        t: 0.20,
        count: 8,
        shift: 0.5,
        width: r * 0.115,
        height: 0.0,
        head: Opening::Round,
        stuff: green,
    };
    let dormer = Lucarne {
        t: 0.50,
        count: 8,
        shift: 0.5,
        width: r * 0.085,
        height: r * 0.13,
        head: Opening::Arched,
        stuff: green,
    };
    let up = shell(
        &mut m,
        at(spring),
        &ShellSpec {
            ribs: Some(ribs),
            lucarnes: vec![round, dormer],
            sheets: [8, 11],
            thick: 0.10,
            ..ShellSpec::new(form, Cover::Copper)
        },
    );
    let y = spring + up;
    lantern(
        &mut m,
        at(y),
        &LanternSpec {
            columns: 0,
            parts: [0.12, 0.50, 0.08],
            cover: Cover::Copper,
            stuff: green,
            scrolls: false,
            cap: DomeProfile::Round { rise: 0.7 },
            finial_height: s.cross,
            ..LanternSpec::new(r * 0.24, s.height - s.cross - y + 0.02)
        },
    );
    Ok(m)
}

fn even_posts(run: &Run, pitch: f64) -> Vec<f64> {
    let mut v = Vec::new();
    for q in run.stretches() {
        let c = ((q.to - q.from) / pitch).round().max(1.0);
        v.extend((0..c as usize).map(|i| q.from + (q.to - q.from) * i as f64 / c));
    }
    v
}

/// Triumphal arch before the front: a deep round niche between giant columns, attic, Christ.
#[allow(clippy::too_many_arguments)]
fn berlin_portal(
    m: &mut BuildingModel,
    half: f64,
    z: f64,
    back: f64,
    foot: f64,
    cornice: f64,
    k: f64,
    st: Stuff,
) {
    let giant = Level {
        foot,
        order_foot: foot + 2.2 * k,
        top: cornice + 1.2 * k,
        order: Order::Corinthian,
        pitch: half,
        paired: false,
        bay: BayStyle {
            width: 2.0,
            height: 4.0,
            sill: 2.0,
            blind: true,
            aedicule: false,
            swag: false,
        },
        thick: 1.6,
        course: 0.85 * k,
        edge: 0.03,
        stuff: st,
    };
    m.storey = 1;
    let r = half * 0.50;
    let spring = giant.neck() - r - 0.9 * k;
    let f = Face::Flat {
        origin: v3(0.0, 0.0, z),
        out: DVec3::Z,
    };
    let spec = AshlarSpec {
        thick: z - back + 1.0,
        course: giant.course,
        length: 2.0,
        edge: 0.03,
        stuff: st,
    };
    let mut b = Blocks::default();
    for (a, c) in [(-half, -r), (r, half)] {
        ashlar(m, &mut b, &f, [a, c], [0.0, spring], &[], &spec);
    }
    arch_cell(m, &f, [-half, half], [spring, giant.neck()], r, 17, &spec);
    let fr = m.shape(arch_frame(r * 2.0, spring + r - foot, r * 0.17), st);
    f.put(m, fr, 0.0, foot, 0.0);
    // back of the niche: door below, great round window over it
    let f2 = Face::Flat {
        origin: v3(0.0, 0.0, back - 0.6),
        out: DVec3::Z,
    };
    let door = Hole {
        u: [-r * 0.36, r * 0.36],
        y: [foot, foot + r * 1.35],
    };
    let wall = AshlarSpec {
        thick: 0.8,
        course: 0.7 * k,
        length: 1.7,
        edge: 0.012,
        stuff: st,
    };
    ashlar(
        m,
        &mut b,
        &f2,
        [-r - 0.4, r + 0.4],
        [foot, spring + r + 0.5],
        &[door],
        &wall,
    );
    let fr = m.shape(surround(r * 0.72, r * 1.35, r * 0.10), st);
    f2.put(m, fr, 0.0, foot, 0.0);
    let hd = m.shape(hood(r * 0.52, Hood::Triangular), st);
    f2.put(m, hd, 0.0, foot + r * 1.42, 0.0);
    m.bears = false;
    m.block(
        v3(-r * 0.36, foot, back - 1.1),
        v3(r * 0.36, foot + r * 1.35, back - 0.9),
        0.02,
        Stuff::Bronze,
    );
    let g = glazing(m, r * 0.95, r * 0.95, Opening::Round);
    for g in g {
        f2.put(m, g, 0.0, spring - r * 0.30, 0.10);
    }
    let ring: Vec<DVec2> = (0..36)
        .map(|i| {
            let a = TAU * f64::from(i) / 36.0;
            v2(a.cos(), a.sin()) * r * 0.57
        })
        .collect();
    let fr = m.shape(frame_ring(&ring, r * 0.10, -0.05, 0.22, 0.05), st);
    f2.put(m, fr, 0.0, spring - r * 0.30 + r * 0.475, 0.0);
    m.bears = true;
    // giant columns on pedestals
    let d = giant.d();
    let xs = [r + d * 0.95, half - d * 0.80];
    let cs = column_shapes(
        m,
        &ColumnSpec {
            fluted: true,
            ..ColumnSpec::new(giant.order, d, st)
        },
    );
    for x in xs.iter().flat_map(|x| [-x, *x]) {
        let q = v3(x, 0.0, z + d * 0.62);
        m.block(
            q + v3(-d * 0.85, 0.0, -d * 0.9),
            q + v3(d * 0.85, giant.order_foot, d * 0.85),
            0.03,
            st,
        );
        let ids = stand_column(m, &cs, q + DVec3::Y * giant.order_foot, 0.0, DVec3::ONE);
        press_stack(m, &ids);
    }
    let zz = z + d * 0.62 + cs.neck - giant.out();
    let line = Run::new(
        [
            v2(-half, back - 1.0),
            v2(-half, zz),
            v2(half, zz),
            v2(half, back - 1.0),
        ]
        .iter()
        .map(|p| v3(p.x, giant.neck(), p.y))
        .collect(),
        false,
    );
    entablature(
        m,
        &line,
        &EntablatureSpec {
            order: giant.order,
            diameter: d,
            tall: 1.0,
            face: giant.out(),
            back: 2.2,
            stone: 2.2,
            bearings: vec![],
            triglyphs: vec![],
            crown: true,
            stuff: st,
        },
    );
    deck(
        m,
        [-half + 0.5, half - 0.5],
        [back - 1.0, zz - 0.2],
        giant.top - 0.2,
        Stuff::Lead,
    );
    // attic with statues, a raised middle, and Christ in front
    m.storey = 2;
    let ah = 4.2 * k;
    let top = giant.top;
    let att = Run::new(
        [
            v2(-half * 0.95, back - 3.0),
            v2(-half * 0.95, z),
            v2(half * 0.95, z),
            v2(half * 0.95, back - 3.0),
        ]
        .iter()
        .map(|p| v3(p.x, top, p.y))
        .collect(),
        false,
    );
    let mut p = vec![
        v2(-1.0, 0.0),
        v2(0.16, 0.0),
        v2(0.16, ah * 0.12),
        v2(0.0, ah * 0.16),
        v2(0.0, ah * 0.80),
    ];
    p.extend(
        ring_cornice(0.55 * k, ah * 0.20, 1.0)
            .iter()
            .filter(|q| q.x > -0.5)
            .map(|q| *q + v2(0.0, ah * 0.80)),
    );
    p.push(v2(-1.0, ah));
    for (a, b) in att.stones(2.4, &[]) {
        m.once(run_profile(&p, &att.frames(a, b), false), st);
    }
    let raised = [
        v2(-half * 0.42, 0.0),
        v2(half * 0.42, 0.0),
        v2(half * 0.42, ah * 0.5),
        v2(half * 0.30, ah * 0.62),
        v2(half * 0.22, ah * 0.98),
        v2(0.0, ah * 1.16),
        v2(-half * 0.22, ah * 0.98),
        v2(-half * 0.30, ah * 0.62),
        v2(-half * 0.42, ah * 0.5),
    ];
    m.once(
        shifted(plate(&raised, -1.2, 0.0, 0.05), v3(0.0, top + ah, z - 0.1)),
        st,
    );
    m.bears = false;
    let christ = m.shape(statue(4.6 * k, 2), Stuff::Verdigris);
    m.block(
        v3(-1.0, top, z + 0.4),
        v3(1.0, top + ah * 0.72, z + 1.7),
        0.05,
        st,
    );
    m.stand(christ, v3(0.0, top + ah * 0.72, z + 1.1), 0.0);
    m.bears = true;
    figures(
        m,
        &[-0.86, -0.56, 0.56, 0.86].map(|x| (v3(half * x, top + ah, z - 0.5), 0.0)),
        3.4 * k,
        st,
    );
    // broad steps
    m.storey = 0;
    m.block(
        v3(-half, 0.0, back - 0.5),
        v3(half, foot, z + 0.6),
        0.03,
        st,
    );
    let n = (foot / 0.155).round() as u32;
    let edge = z + 0.6;
    flight(
        m,
        v3(0.0, foot, edge),
        half * 2.5,
        foot,
        n,
        0.36,
        Stuff::Granite,
    );
    m.block(
        v3(-half * 1.25, 0.0, back + 0.4),
        v3(half * 1.25, foot - 0.01, edge - 0.01),
        0.03,
        Stuff::Granite,
    );
}

/// Corner tower on a square of the side `w`, `h` high with its copper cap.
fn berlin_tower(m: &mut BuildingModel, at: DVec3, w: f64, h: f64, st: Stuff, green: Stuff) {
    let (h1, h2, h3) = (h * 0.17, h * 0.40, h * 0.31);
    let half = w * 0.47;
    let sq = half * std::f64::consts::SQRT_2;
    drum(
        m,
        at,
        &DrumSpec {
            sides: 4,
            bays: 4,
            turn: -PI / 4.0,
            thick: 1.2,
            cornice: h1 * 0.22,
            plinth: h1 * 0.18,
            course: h1 * 0.2,
            ..DrumSpec::new(sq, h1, 4, st)
        },
    );
    let y = at + DVec3::Y * h1;
    m.block(
        y - v3(half * 0.92, 0.3, half * 0.92),
        y + v3(half * 0.92, 0.02, half * 0.92),
        0.03,
        Stuff::Lead,
    );
    figures(
        m,
        &[0.25, 0.75, 1.25, 1.75].map(|t| {
            let a = PI * t;
            (y + v3(a.sin(), 0.0, a.cos()) * half * 1.22, a)
        }),
        h * 0.105,
        st,
    );
    // open belfry: arches between columns
    let r = half * 0.76;
    let d = h2 / 12.5;
    let win = DrumWindow {
        width: r * 0.40,
        height: d * 8.0,
        sill: d * 1.2,
        head: Opening::Arched,
        every: 1,
    };
    drum(
        m,
        y,
        &DrumSpec {
            window: Some(win),
            thick: 0.8,
            cornice: 0.0,
            plinth: d * 0.6,
            course: d * 0.9,
            ..DrumSpec::new(r, d * 10.0, 8, st)
        },
    );
    let run = ring_run(y, r * 1.08, 0, 0.0);
    let l = run.length();
    let axes = (0..8).map(|i| l * (f64::from(i) + 0.5) / 8.0).collect();
    let top = colonnade(
        m,
        &run,
        &ColonnadeSpec {
            column: ColumnSpec {
                fluted: false,
                ..ColumnSpec::new(Order::Corinthian, d, st)
            },
            axes,
            triglyphs_between: 0,
            tall: 1.0,
            back: r * 0.1,
            stone: 1.4,
            crown: true,
        },
    );
    let at = |y: f64| v3(at.x, y, at.z);
    ring_slab(
        m,
        at(top),
        [0.1, r * 1.1],
        [0.0, TAU],
        [-0.25, 0.0],
        12,
        0.01,
        Stuff::Lead,
    );
    let b = ring_run(at(top), r * 1.14, 0, 0.0);
    balustrade(
        m,
        &b,
        &(0..8)
            .map(|i| b.length() * (f64::from(i) + 0.5) / 8.0)
            .collect::<Vec<_>>(),
        &BalustradeSpec {
            post: d * 1.2,
            ..BalustradeSpec::new(h * 0.045, st)
        },
    );
    let form = DomeForm {
        turn: PI / 8.0,
        ..DomeForm::round(
            r * 1.02,
            DomeProfile::Round {
                rise: h3 / (r * 1.02),
            },
        )
        .with_eye(r * 0.16)
    };
    let ribs = RibSpec {
        count: 8,
        width: [r * 0.17, r * 0.07],
        height: r * 0.05,
        rolled: false,
        stuff: green,
    };
    let luc = Lucarne {
        t: 0.30,
        count: 8,
        shift: 0.5,
        width: r * 0.17,
        height: 0.0,
        head: Opening::Round,
        stuff: green,
    };
    let up = shell(
        m,
        at(top),
        &ShellSpec {
            ribs: Some(ribs),
            lucarnes: vec![luc],
            sheets: [4, 7],
            thick: 0.08,
            ..ShellSpec::new(form, Cover::Copper)
        },
    );
    finial(
        m,
        at(top + up - 0.05),
        h * 0.12 + 0.05,
        Finial::Spike,
        Stuff::Gilt,
    );
}

// ---------------------------------------------------------------------------------------------
// Florence

/// Cathedral of Florence, dome and plain nave; metres. Sources: <https://en.wikipedia.org/wiki/Florence_Cathedral>
/// (153 m long, 114.5 m high, nave 38 m wide, 90 m at the crossing). Width of the dome outside its
/// flat sides 54.8 m, springing 55 m and lantern 21 m high are the usual figures of the guides.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlorenceSpec {
    pub length: f64,
    pub nave: f64,
    pub crossing: f64,
    pub height: f64,
    /// Across the flat sides, outside.
    pub dome_width: f64,
    pub springing: f64,
    pub lantern: f64,
}

impl Default for FlorenceSpec {
    fn default() -> Self {
        Self {
            length: 153.0,
            nave: 38.0,
            crossing: 90.0,
            height: 114.5,
            dome_width: 54.8,
            springing: 55.0,
            lantern: 21.0,
        }
    }
}

/// Builds the octagonal dome with its drum, the three tribunes and the nave towards +Z.
pub fn florence_dome(s: &FlorenceSpec) -> Result<BuildingModel, ClassicalError> {
    check_size("dome_width", s.dome_width, 16.0, 90.0)?;
    let ap = s.dome_width * 0.5;
    check_size(
        "crossing",
        s.crossing,
        s.dome_width * 1.25,
        s.dome_width * 2.4,
    )?;
    check_size("nave", s.nave, 10.0, s.dome_width)?;
    check_size("length", s.length, s.crossing, s.crossing * 3.0)?;
    check_size("springing", s.springing, ap, ap * 4.0)?;
    check_size("lantern", s.lantern, ap * 0.3, ap * 1.4)?;
    let rise = s.height - s.lantern - s.springing;
    check_size("height left for the shell", rise, ap * 0.7, ap * 2.2)?;
    let (st, tile) = (Stuff::Marble, Stuff::Terracotta);
    let turn = -PI / 8.0;
    let corner = ap / (PI / 8.0).cos();
    let k = s.springing / 55.0;
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let drum_h = 14.0 * k;
    let body = s.springing - drum_h;
    let oct = |r: f64| -> Vec<DVec2> {
        (0..8)
            .map(|i| {
                let a = turn + TAU * f64::from(i) / 8.0;
                v2(r * a.sin(), -r * a.cos())
            })
            .collect()
    };
    m.storeys.push(Storey {
        outline: oct(corner - 5.0),
        holes: vec![],
        elevation: 0.0,
        height: body,
    });
    m.storeys.push(Storey {
        outline: oct(corner - 5.0),
        holes: vec![],
        elevation: body,
        height: drum_h,
    });
    // octagon under the drum
    let wall = |r: f64, h: f64, stuff: Stuff| DrumSpec {
        sides: 8,
        turn,
        thick: 2.2,
        course: 0.95 * k,
        plinth: 0.0,
        cornice: 1.3 * k,
        ..DrumSpec::new(r, h, 8, stuff)
    };
    let kit = Kit::new(&mut m, st);
    octagon_relief(
        &mut m,
        DVec3::ZERO,
        corner * 0.985,
        [27.0 * k, body],
        [6, 2],
        turn,
        &[],
        0.42 * k,
        st,
    );
    drum(&mut m, DVec3::ZERO, &wall(corner * 0.985, body, st));
    // drum with round windows
    m.storey = 1;
    let eye = DrumWindow {
        width: 5.6 * k,
        height: 5.6 * k,
        sill: drum_h * 0.24,
        head: Opening::Round,
        every: 1,
    };
    drum(
        &mut m,
        DVec3::Y * body,
        &DrumSpec {
            window: Some(eye),
            ..wall(corner * 0.985, drum_h - 1.0 * k, st)
        },
    );
    let eye_y = body + drum_h * 0.24 + 2.8 * k;
    let hole = Hole {
        u: [-4.0 * k, 4.0 * k],
        y: [eye_y - 4.0 * k, eye_y + 4.0 * k],
    };
    let arcade = [s.springing - 5.0 * k, s.springing - 1.0 * k];
    octagon_relief(
        &mut m,
        DVec3::ZERO,
        corner * 0.985,
        [body + 0.6, arcade[0] - 1.9 * k],
        [6, 1],
        turn,
        &[hole],
        0.45 * k,
        st,
    );
    for c in octagon_cells(DVec3::ZERO, corner * 0.985, turn) {
        let mid = c.width() * 0.5;
        // deep round window, and the open arcade that was planned for all eight sides
        gothic::round_ring(
            &mut m,
            &c,
            mid,
            eye_y,
            2.95 * k,
            &gothic::order_section(0.55 * k, [-0.2, 0.75 * k]),
            24,
            st,
        );
        gothic::round_ring(
            &mut m,
            &c,
            mid,
            eye_y,
            3.55 * k,
            &gothic::order_section(0.35 * k, [-0.2, 0.40 * k]),
            28,
            st,
        );
        bracket_gallery(
            &mut m,
            &c,
            [0.0, c.width()],
            arcade[0] - 1.7 * k,
            1.3 * k,
            1.35 * k,
            1.5 * k,
            0.0,
            st,
        );
        gothic::screen_gallery(
            &mut m,
            &kit,
            &c,
            [0.0, c.width()],
            arcade,
            1.0 * k,
            1.75 * k,
        );
    }
    // gallery at the foot of the shell
    ring_moulding(
        &mut m,
        DVec3::Y * (s.springing - 1.0 * k),
        corner * 0.985,
        8,
        turn,
        &ring_cornice(1.5 * k, 1.0 * k, 2.2),
        2.4,
        st,
    );
    // shell
    let oculus = ap * 0.19;
    let mut arc = (0.52, 1.6);
    let form = |a: f64| {
        DomeForm {
            turn,
            ..DomeForm::octagon(corner, DomeProfile::Pointed { arc: a })
        }
        .with_eye(oculus / (PI / 8.0).cos())
    };
    for _ in 0..40 {
        let a = (arc.0 + arc.1) * 0.5;
        if form(a).height() < rise {
            arc.0 = a
        } else {
            arc.1 = a
        }
    }
    let ribs = RibSpec {
        count: 8,
        width: [ap * 0.105, ap * 0.045],
        height: ap * 0.045,
        rolled: false,
        stuff: st,
    };
    let hole = |t: f64| Lucarne {
        t,
        count: 8,
        shift: 0.5,
        width: 0.9 * k,
        height: 0.0,
        head: Opening::Round,
        stuff: st,
    };
    let up = shell(
        &mut m,
        DVec3::Y * s.springing,
        &ShellSpec {
            ribs: Some(ribs),
            lucarnes: vec![hole(0.18), hole(0.45), hole(0.70)],
            sheets: [4, 26],
            thick: 0.35,
            ..ShellSpec::new(form((arc.0 + arc.1) * 0.5), Cover::Tiles)
        },
    );
    let top = s.springing + up;
    // lantern: eight windows, buttresses with scrolls, cone
    let lr = oculus * 0.92;
    ring_moulding(
        &mut m,
        DVec3::Y * (top - 0.5 * k),
        oculus * 1.02,
        8,
        turn,
        &ring_cornice(oculus * 0.16, 0.6 * k, oculus * 0.8),
        2.0,
        st,
    );
    let ball = s.lantern * 0.22;
    lantern(
        &mut m,
        DVec3::Y * (top + 0.1 * k),
        &LanternSpec {
            bays: 8,
            columns: 1,
            parts: [0.05, 0.54, 0.07],
            cap: DomeProfile::Cone { rise: 1.0 },
            cover: Cover::Stone(st),
            stuff: st,
            finial_height: ball,
            ..LanternSpec::new(lr * 0.82, s.height - top - 0.1 * k - ball + 0.02)
        },
    );
    // ---- tribunes east, north and south, each half an octagon with its own small dome ----
    m.storey = 0;
    let tr = (s.crossing * 0.5 - ap) + ap * 0.34;
    let th = 25.0 * k;
    for i in 0..3 {
        let a = FRAC_PI_2 * f64::from(i + 1);
        let c = v3(a.sin(), 0.0, a.cos()) * (s.crossing * 0.5 - tr);
        let r = tr / (PI / 8.0).cos();
        let win = DrumWindow {
            width: 2.3 * k,
            height: 12.0 * k,
            sill: 5.5 * k,
            head: Opening::Arched,
            every: 1,
        };
        drum(
            &mut m,
            c,
            &DrumSpec {
                window: Some(win),
                ..wall(r, th, st)
            },
        );
        let slit = Hole {
            u: [-2.1 * k, 2.1 * k],
            y: [4.6 * k, 18.6 * k],
        };
        octagon_relief(
            &mut m,
            c,
            r,
            [0.6, th * 0.87],
            [6, 3],
            turn,
            &[slit],
            0.36 * k,
            st,
        );
        for q in octagon_cells(c, r, turn) {
            let mid = q.width() * 0.5;
            gabled_frame(&mut m, &kit, &q, mid, 2.5 * k, [4.8 * k, 17.2 * k]);
            bracket_gallery(
                &mut m,
                &q,
                [0.0, q.width()],
                th - 2.0 * k,
                1.5 * k,
                1.25 * k,
                1.4 * k,
                0.0,
                st,
            );
        }
        let small = DrumSpec {
            thick: 1.0,
            cornice: 0.7 * k,
            ..wall(r * 0.80, 4.5 * k, st)
        };
        drum(&mut m, c + DVec3::Y * th, &small);
        octagon_relief(
            &mut m,
            c + DVec3::Y * th,
            r * 0.80,
            [0.3, 3.7 * k],
            [5, 1],
            turn,
            &[],
            0.24 * k,
            st,
        );
        let f = DomeForm {
            turn,
            ..DomeForm::octagon(r * 0.80, DomeProfile::Round { rise: 0.74 })
        };
        let rib = RibSpec {
            width: [0.8 * k, 0.4 * k],
            height: 0.3 * k,
            ..ribs
        };
        shell(
            &mut m,
            c + DVec3::Y * (th + 4.5 * k),
            &ShellSpec {
                ribs: Some(rib),
                sheets: [3, 8],
                ..ShellSpec::new(f, Cover::Tiles)
            },
        );
        let ring = Run::new(
            (0..8)
                .map(|i| {
                    let a = turn + TAU * f64::from(i) / 8.0;
                    c + v3(a.sin() * r, th, a.cos() * r)
                })
                .collect(),
            true,
        );
        balustrade(
            &mut m,
            &ring,
            &even_posts(&ring, 4.0),
            &BalustradeSpec {
                post: 0.7 * k,
                ..BalustradeSpec::new(1.3 * k, st)
            },
        );
    }
    // ---- nave ----
    let z1 = s.length - s.crossing * 0.5;
    let (aisle, nh, clere) = (s.nave * 0.5, 23.0 * k, s.nave * 0.245);
    let mut blocks = Blocks::default();
    let spec = AshlarSpec {
        thick: 1.4,
        course: 1.0 * k,
        length: 2.6,
        edge: 0.006,
        stuff: st,
    };
    let z0 = ap * 0.9;
    for (half, y0, y1) in [(aisle, 0.0, nh), (clere, nh, 41.0 * k)] {
        for e in [-1.0, 1.0] {
            let (f, h) = if e > 0.0 {
                face_of(v2(half, z1), v2(half, z0))
            } else {
                face_of(v2(-half, z0), v2(-half, z1))
            };
            let holes: Vec<Hole> = (0..4)
                .map(|i| {
                    let u = -h + 2.0 * h * (f64::from(i) + 0.5) / 4.0;
                    let w = if y0 > 0.0 { 2.6 } else { 1.1 } * k;
                    Hole {
                        u: [u - w, u + w],
                        y: if y0 > 0.0 {
                            [y0 + 7.0 * k, y0 + 12.2 * k]
                        } else {
                            [6.0 * k, 17.0 * k]
                        },
                    }
                })
                .collect();
            ashlar(&mut m, &mut blocks, &f, [-h, h], [y0, y1], &holes, &spec);
            let c = cell_on(&f, h);
            let shifted: Vec<Hole> = holes
                .iter()
                .map(|q| Hole {
                    u: q.u.map(|u| u + h),
                    y: q.y,
                })
                .collect();
            let foot = if y0 > 0.0 { 28.2 * k } else { 0.5 };
            coffers(
                &mut m,
                &c,
                [0.0, 2.0 * h],
                [foot, y1 - 3.0 * k],
                [20, if y0 > 0.0 { 1 } else { 3 }],
                &shifted,
                &CofferSpec::new(0.34 * k, st),
            );
            bracket_gallery(
                &mut m,
                &c,
                [0.0, 2.0 * h],
                y1 - 2.4 * k,
                1.8 * k,
                1.35 * k,
                1.5 * k,
                1.5 * k,
                st,
            );
            for i in 0..=4 {
                let p = c.at(2.0 * h * f64::from(i) / 4.0, 0.0, 0.0);
                gothic::buttress(
                    &mut m,
                    p,
                    f.at(0.0, 0.0, 0.0).1,
                    &[[
                        if y0 > 0.0 { foot } else { 0.0 },
                        y1 - 2.4 * k,
                        -0.3,
                        if y0 > 0.0 { 0.75 } else { 1.05 } * k,
                        1.9 * k,
                    ]],
                    1.5 * k,
                    st,
                );
            }
            for q in &shifted {
                let mid = (q.u[0] + q.u[1]) * 0.5;
                if y0 > 0.0 {
                    gothic::round_ring(
                        &mut m,
                        &c,
                        mid,
                        (q.y[0] + q.y[1]) * 0.5,
                        2.6 * k,
                        &gothic::order_section(0.5 * k, [-0.1, 0.6 * k]),
                        22,
                        st,
                    );
                } else {
                    gabled_frame(
                        &mut m,
                        &kit,
                        &c,
                        mid,
                        2.2 * k,
                        [q.y[0] - 0.4 * k, q.y[1] - 1.1 * k],
                    );
                }
            }
            for q in &holes {
                // the holes are square; stones fill them up to the round heads
                let c = (q.u[0] + q.u[1]) * 0.5;
                let rim = 0.40 * k;
                let (w, t) = (q.u[1] - q.u[0] - 2.0 * rim, q.y[1] - q.y[0]);
                let (g, y) = if y0 > 0.0 {
                    round_in_square(
                        &mut m,
                        &f,
                        c,
                        (q.y[0] + q.y[1]) * 0.5,
                        w * 0.5,
                        (q.u[1] - q.u[0]) * 0.5,
                        spec.thick,
                        st,
                    );
                    (
                        glazing(&mut m, w, w, Opening::Round),
                        (q.y[0] + q.y[1] - w) * 0.5,
                    )
                } else {
                    let spring = q.y[1] - w * 0.5 - rim;
                    for e in [-1.0, 1.0] {
                        let x = c + e * (w + rim) * 0.5;
                        ashlar(
                            &mut m,
                            &mut blocks,
                            &f,
                            [x - rim * 0.5, x + rim * 0.5],
                            [q.y[0], spring],
                            &[],
                            &spec,
                        );
                    }
                    arch_cell(&mut m, &f, q.u, [spring, q.y[1]], w * 0.5, 9, &spec);
                    let fr = m.shape(arch_frame(w, t - rim, rim * 0.8), st);
                    f.put(&mut m, fr, c, q.y[0], 0.0);
                    (glazing(&mut m, w, t - rim, Opening::Arched), q.y[0])
                };
                for g in g {
                    f.put(&mut m, g, c, y, -0.5);
                }
                let sh = m.shape(
                    plate(
                        &[
                            v2(-w * 0.5, 0.0),
                            v2(w * 0.5, 0.0),
                            v2(w * 0.5, t),
                            v2(-w * 0.5, t),
                        ],
                        -0.1,
                        0.0,
                        0.0,
                    ),
                    Stuff::Dark,
                );
                f.put(&mut m, sh, c, q.y[0], -1.1);
            }
        }
        let (f, h) = face_of(v2(-half, z1), v2(half, z1));
        ashlar(
            &mut m,
            &mut blocks,
            &shift_face(&f, 0.0),
            [-h + 1.4, h - 1.4],
            [y0, y1],
            &[],
            &spec,
        );
        let run = Run::new(
            [v2(half, z0), v2(half, z1), v2(-half, z1), v2(-half, z0)]
                .iter()
                .rev()
                .map(|p| v3(p.x, y1, p.y))
                .collect(),
            false,
        );
        for (a, b) in run.stones(2.6, &[]) {
            m.once(
                run_profile(
                    &ring_cornice(1.0 * k, 1.2 * k, 1.4),
                    &run.frames(a, b),
                    false,
                ),
                st,
            );
        }
    }
    ridge_roof(
        &mut m,
        clere + 0.6,
        z0,
        z1 + 0.6,
        42.2 * k,
        clere * 0.42,
        false,
        tile,
    );
    for e in [-1.0, 1.0] {
        // lean-to roofs over the aisles
        let n = ((z1 - z0) / 2.0).round();
        for i in 0..n as usize {
            let q = |i: usize| z0 + (z1 - z0) * i as f64 / n;
            let sec: Vec<DVec2> = [
                v2(clere, 24.0 * k),
                v2(aisle + 0.5, 24.0 * k),
                v2(aisle + 0.5, 24.3 * k),
                v2(clere, 28.0 * k),
            ]
            .iter()
            .map(|p| v2(p.x * e, p.y))
            .collect();
            let sec: Vec<DVec2> = if e < 0.0 {
                sec.into_iter().rev().collect()
            } else {
                sec
            };
            m.once(plate(&sec, q(i) + 0.002, q(i + 1) - 0.002, 0.02), tile);
        }
    }
    florence_front(&mut m, &kit, z1, [aisle, clere], k);
    bell_tower(
        &mut m,
        &kit,
        v3(aisle + 12.0 * k, 0.0, z1 - 9.0 * k),
        14.45 * k,
        84.7 * k,
    );
    Ok(m)
}

/// The straight wall under a flat face, `h` to each side of its middle.
fn cell_on(f: &Face, h: f64) -> Cell {
    Cell::flat(f.at(-h, 0.0, 0.0).0, f.at(h, 0.0, 0.0).0)
}

fn octagon_cells(foot: DVec3, r: f64, turn: f64) -> Vec<Cell> {
    let p = |i: u32| {
        let a = turn + TAU * f64::from(i) / 8.0;
        foot + v3(a.sin() * r, 0.0, a.cos() * r)
    };
    (0..8).map(|i| Cell::flat(p(i), p(i + 1))).collect()
}

/// Sunk panels on the eight sides with a strong strip on every corner. `holes` count from the
/// middle of a side.
#[allow(clippy::too_many_arguments)]
fn octagon_relief(
    m: &mut BuildingModel,
    foot: DVec3,
    r: f64,
    y: [f64; 2],
    n: [u32; 2],
    turn: f64,
    holes: &[Hole],
    depth: f64,
    st: Stuff,
) {
    for c in octagon_cells(foot, r, turn) {
        let w = c.width();
        let holes: Vec<Hole> = holes
            .iter()
            .map(|h| Hole {
                u: h.u.map(|u| u + w * 0.5),
                y: h.y,
            })
            .collect();
        let e = depth * 2.6;
        coffers(m, &c, [e, w - e], y, n, &holes, &CofferSpec::new(depth, st));
        let was = m.bears;
        m.bears = false;
        let o = (c.a - foot).normalize_or(DVec3::Z);
        gothic::buttress(
            m,
            c.a,
            o,
            &[[y[0], y[1], -depth * 1.5, depth * 1.7, depth * 4.6]],
            1.6,
            st,
        );
        m.bears = was;
    }
}

/// Little house round a window: columns at the sides, spirelets on them, a steep gable over the head.
fn gabled_frame(m: &mut BuildingModel, kit: &Kit, c: &Cell, u: f64, w: f64, y: [f64; 2]) {
    let was = m.bears;
    m.bears = false;
    let (turn, r) = (gothic::cell_turn(c), w * 0.085);
    let half = w * 0.5 + r * 2.0;
    for e in [-1.0, 1.0] {
        for (d, z) in [(half, 0.5), (half + r * 2.6, 0.28)] {
            kit.colonnette(m, c.at(u + e * d, y[0], z), r, y[1] - y[0], turn);
        }
        kit.block(
            m,
            c.at(u + e * (half + r * 1.3), y[0] - 0.55, 0.36),
            v3(r * 6.5, 0.55, 0.95),
            turn,
        );
        kit.block(
            m,
            c.at(u + e * (half + r * 1.3), y[1], 0.36),
            v3(r * 6.5, 0.35, 0.95),
            turn,
        );
        kit.pinnacle(
            m,
            c.at(u + e * (half + r * 1.3), y[1] + 0.35, 0.36),
            turn,
            r * 4.6,
            w * 1.15,
        );
    }
    steep_gable(m, kit, c, u, y[1] + 0.2, half + r, w * 1.35, 0.55);
    m.bears = was;
}

/// West front: three deep doorways with gables between buttresses, a row of figures over them,
/// round windows and a crowning gable. After the front of 1887, simplified.
fn florence_front(m: &mut BuildingModel, kit: &Kit, z: f64, [aisle, clere]: [f64; 2], k: f64) {
    let st = kit.stuff;
    let c = Cell::flat(v3(-aisle, 0.0, z), v3(aisle, 0.0, z));
    let u = |x: f64| x + aisle;
    let turn = gothic::cell_turn(&c);
    let (low, high) = (23.0 * k, 41.0 * k);
    let piers = [aisle - 1.1 * k, clere + 0.4 * k];
    let depth = 0.34 * k;
    let doors = [(0.0, 8.4 * k), (1.0, 5.2 * k), (-1.0, 5.2 * k)]
        .map(|(e, w)| (e * (piers[0] + piers[1]) * 0.5, w));
    let mut holes: Vec<Hole> = doors
        .iter()
        .map(|&(x, w)| Hole {
            u: [u(x) - w * 0.58, u(x) + w * 0.58],
            y: [-1.0, w * 1.95],
        })
        .collect();
    let (rose, small) = (3.9 * k, 2.1 * k);
    let side = 17.6 * k;
    for e in [-1.0, 1.0] {
        holes.push(Hole {
            u: [
                u(e * doors[1].0) - small * 1.3,
                u(e * doors[1].0) + small * 1.3,
            ],
            y: [side - small * 1.3, side + small * 1.3],
        });
    }
    let (row, eye) = ([19.4 * k, 24.2 * k], 32.4 * k);
    holes.push(Hole {
        u: [u(-clere), u(clere)],
        y: row,
    });
    let spec = CofferSpec::new(depth, st);
    for e in [-1.0, 1.0] {
        let (a, b) = (e * (piers[1] + 1.3 * k), e * (piers[0] - 1.3 * k));
        coffers(
            m,
            &c,
            [u(a.min(b)), u(a.max(b))],
            [0.6, low - 3.0 * k],
            [4, 4],
            &holes,
            &spec,
        );
        bracket_gallery(
            m,
            &c,
            [u((e * clere).min(e * aisle)), u((e * clere).max(e * aisle))],
            low - 2.4 * k,
            1.8 * k,
            1.35 * k,
            1.5 * k,
            1.5 * k,
            st,
        );
    }
    let inner = piers[1] - 1.3 * k;
    coffers(
        m,
        &c,
        [u(-inner), u(inner)],
        [0.6, row[0] - 1.2 * k],
        [8, 3],
        &holes,
        &spec,
    );
    let wheel = Hole {
        u: [u(-rose * 1.35), u(rose * 1.35)],
        y: [eye - rose * 1.35, eye + rose * 1.35],
    };
    coffers(
        m,
        &c,
        [u(-inner), u(inner)],
        [row[1] + 1.2 * k, high - 3.0 * k],
        [8, 3],
        &[wheel],
        &spec,
    );
    bracket_gallery(
        m,
        &c,
        [u(-clere), u(clere)],
        high - 2.4 * k,
        1.8 * k,
        1.35 * k,
        1.5 * k,
        1.5 * k,
        st,
    );
    for (i, p) in piers.into_iter().enumerate() {
        for e in [-1.0, 1.0] {
            let top = if i == 0 {
                low + 2.0 * k
            } else {
                high + 1.6 * k
            };
            let at = c.at(u(e * p), 0.0, 0.0);
            gothic::buttress(
                m,
                at,
                DVec3::Z,
                &[
                    [0.0, top * 0.55, -0.2, 2.3 * k, 2.5 * k],
                    [top * 0.55, top, -0.2, 1.8 * k, 2.3 * k],
                ],
                1.2 * k,
                st,
            );
            kit.pinnacle(m, at + v3(0.0, top, 0.85 * k), turn, 1.7 * k, 6.5 * k);
            for y in [0.12, 0.34, 0.66, 0.84] {
                m.bears = false;
                let z = if y < 0.5 { 2.3 } else { 1.8 } * k;
                kit.block(
                    m,
                    at + v3(0.0, top * y - 0.4, z + 0.25),
                    v3(0.95, 0.4, 0.75),
                    turn,
                );
                kit.figure(
                    m,
                    at + v3(0.0, top * y, z + 0.25),
                    turn,
                    2.3 * k,
                    i * 2 + usize::from(e > 0.0) + (y * 9.0) as usize,
                );
                m.place(
                    kit.canopy,
                    at + v3(0.0, top * y + 2.4 * k, z + 0.1),
                    turn,
                    DVec3::splat(0.62 * k),
                );
                m.bears = true;
            }
        }
    }
    for (x, w) in doors {
        let p = gothic::PortalSpec {
            door: w * 0.42,
            lintel: w * 0.66,
            wide: w,
            orders: 4,
            ratio: 0.9,
            z: [0.04, 1.7 * k],
            trumeau: false,
        };
        gothic::portal(m, kit, &c, u(x), &p);
        steep_gable(
            m,
            kit,
            &c,
            u(x),
            p.lintel + p.arch().rise(0.0) * 0.42,
            w * 0.5 + 0.5 * k,
            w * 1.05,
            1.95 * k,
        );
    }
    for (x, y, r, petals) in [
        (0.0, eye, rose, 12),
        (doors[1].0, side, small, 8),
        (doors[2].0, side, small, 8),
    ] {
        gothic::round_ring(
            m,
            &c,
            u(x),
            y,
            r,
            &gothic::order_section(0.16 * r, [-0.05, 0.95 * k]),
            32,
            st,
        );
        gothic::round_ring(
            m,
            &c,
            u(x),
            y,
            r * 1.16,
            &gothic::order_section(0.12 * r, [-0.05, 0.50 * k]),
            36,
            st,
        );
        gothic::rose(
            m,
            &c,
            u(x),
            y,
            &gothic::RoseSpec {
                radius: r,
                petals,
                rings: if r > 3.0 * k { 2 } else { 1 },
                z: [0.05, 0.32],
                bar: 0.16 * k,
                stuff: st,
            },
        );
    }
    bracket_gallery(
        m,
        &c,
        [u(-inner), u(inner)],
        row[0] - 1.3 * k,
        0.9 * k,
        1.5 * k,
        1.3 * k,
        0.0,
        st,
    );
    gothic::niche_gallery(m, kit, &c, [u(-inner), u(inner)], row, 1.15 * k, 13);
    gothic::string_course(
        m,
        &c,
        [u(-inner), u(inner)],
        row[1],
        0.0,
        &gothic::cornice(1.6 * k, 0.8 * k),
        2.4,
        st,
    );
    steep_gable(
        m,
        kit,
        &c,
        u(0.0),
        43.2 * k,
        clere + 0.7,
        clere * 0.42 + 1.4 * k,
        0.6,
    );
}

/// The bell tower: square with eight-sided corner turrets, five storeys that open up with height, a
/// gallery far out on brackets. `w` wide, `h` high.
fn bell_tower(m: &mut BuildingModel, kit: &Kit, at: DVec3, w: f64, h: f64) {
    let st = kit.stuff;
    let k = h / 84.7;
    let (wall, tr) = (w * 0.5 - 0.95 * k, 1.75 * k);
    let gallery = 78.4 * k;
    let floors = [0.0, 6.4, 12.8, 23.6, 37.4, 51.2, 78.4].map(|y| y * k);
    let octagon = |r: f64| -> Vec<DVec2> {
        (0..8)
            .map(|i| DVec2::from_angle(TAU * (f64::from(i) + 0.5) / 8.0) * r)
            .collect()
    };
    let dirs = [DVec3::Z, DVec3::X, -DVec3::Z, -DVec3::X];
    for (n, o) in dirs.into_iter().enumerate() {
        let along = DVec3::Y.cross(o);
        let c = Cell::flat(at + o * wall - along * wall, at + o * wall + along * wall);
        let cw = c.width();
        for (i, y) in floors.windows(2).enumerate() {
            let (y0, y1) = (y[0], y[1]);
            // span, middles and number of lights of the windows
            let (span, mids, lights): (f64, &[f64], u32) = match i {
                3 | 4 => (2.5 * k, &[0.31, 0.69], 2),
                5 => (6.0 * k, &[0.5], 4),
                _ => (0.0, &[], 1),
            };
            let arch = gothic::Pointed::equilateral(span.max(0.1));
            let (sill, spring) = (
                y0 + if i == 5 { 5.0 } else { 3.0 } * k,
                y1 - if i == 5 { 10.4 } else { 5.6 } * k,
            );
            let gaps: Vec<gothic::Gap> = mids
                .iter()
                .map(|t| gothic::Gap::Arch {
                    u: cw * t,
                    sill,
                    spring,
                    arch,
                    d: 0.35 * k,
                })
                .collect();
            let holes: Vec<Hole> = mids
                .iter()
                .map(|t| Hole {
                    u: [cw * t - span * 0.5 - 0.9 * k, cw * t + span * 0.5 + 0.9 * k],
                    y: [
                        sill - 0.7 * k,
                        spring + arch.rise(0.0) + if i == 5 { 4.6 } else { 2.9 } * k,
                    ],
                })
                .collect();
            gothic::wall_round(
                m,
                &c,
                [0.0, cw],
                [y0, y1],
                [-1.7 * k, 0.0],
                v2(2.2 * k, 1.05 * k),
                &gaps,
                0.006,
                st,
            );
            for t in mids {
                gothic::pointed_ring(
                    m,
                    &c,
                    cw * t,
                    spring,
                    &arch,
                    &gothic::order_section(0.40 * k, [-0.9 * k, 0.35 * k]),
                    7,
                    st,
                );
                gothic::window(
                    m,
                    &c,
                    cw * t,
                    &gothic::WindowSpec {
                        sill,
                        spring,
                        arch,
                        lights,
                        bar: 0.22 * k,
                        z: [-0.8 * k, -0.5 * k],
                        glazed: false,
                        stuff: st,
                    },
                );
                gabled_frame(m, kit, &c, cw * t, span + 0.5 * k, [sill, spring]);
            }
            let e = tr * 0.55;
            let (fields, foot, top) = match i {
                0 | 1 => ([7, 1], y0 + 0.9 * k, y1 - 0.4 * k),
                2 => ([6, 1], y0 + 6.6 * k, y1 - 0.4 * k),
                5 => ([6, 5], y0 + 0.9 * k, y1 - 2.8 * k),
                _ => ([7, 3], y0 + 0.9 * k, y1 - 0.4 * k),
            };
            coffers(
                m,
                &c,
                [e, cw - e],
                [foot, top],
                fields,
                &holes,
                &CofferSpec {
                    inlay: if i == 0 { [2.0, 1.0] } else { [1.0, 2.0] },
                    pointed: i == 2,
                    ..CofferSpec::new(0.26 * k, st)
                },
            );
            if i == 2 {
                gothic::niche_gallery(
                    m,
                    kit,
                    &c,
                    [e, cw - e],
                    [y0 + 1.0 * k, y0 + 5.8 * k],
                    0.75 * k,
                    4,
                );
            }
            gothic::string_course(
                m,
                &c,
                [0.0, cw],
                y0,
                0.0,
                &gothic::cornice(0.75 * k, 0.85 * k),
                2.4,
                st,
            );
        }
        bracket_gallery(
            m,
            &c,
            [0.0, cw],
            gallery - 0.6 * k,
            3.0 * k,
            2.5 * k,
            1.3 * k,
            0.0,
            st,
        );
        let ends = [-2.35 * k, cw + 2.35 * k];
        gothic::string_course(
            m,
            &c,
            ends,
            gallery + 2.4 * k,
            0.0,
            &gothic::cornice(2.8 * k, 1.0 * k),
            2.4,
            st,
        );
        gothic::parapet(m, &c, ends, gallery + 3.4 * k, 2.35 * k, 1.9 * k, 4, st);
        // corner turret between this side and the next
        let p = at + (o + dirs[(n + 1) % 4]) * wall;
        let n = (gallery / (2.1 * k)).round();
        let drum = m.shape(plan_solid(&octagon(tr), &worn(0.0, gallery / n, 0.02)), st);
        for i in 0..n as u32 {
            m.place(
                drum,
                p + DVec3::Y * gallery * f64::from(i) / n,
                bevy_math::DMat3::IDENTITY,
                DVec3::ONE,
            );
        }
        let out = p - at;
        let sides: Vec<Cell> = octagon_cells(p, tr, PI / 8.0)
            .into_iter()
            .filter(|q| q.out().dot(out) > 0.1)
            .collect();
        // the cornice of the gallery rests on the turret
        let head = m.shape(
            plan_solid(
                &octagon(tr),
                &[
                    v2(0.0, 0.0),
                    v2(0.1 * k, 0.6 * k),
                    v2(0.45 * k, 1.6 * k),
                    v2(1.0 * k, 2.6 * k),
                    v2(1.0 * k, 3.0 * k),
                ],
            ),
            st,
        );
        m.place(
            head,
            p + DVec3::Y * (gallery - 0.6 * k),
            bevy_math::DMat3::IDENTITY,
            DVec3::ONE,
        );
        let ring = m.shape(
            plan_solid(
                &octagon(tr),
                &[
                    v2(0.0, 0.0),
                    v2(0.30 * k, 0.25 * k),
                    v2(0.55 * k, 0.55 * k),
                    v2(0.55 * k, 0.80 * k),
                    v2(0.0, 0.95 * k),
                ],
            ),
            st,
        );
        for (i, y) in floors.windows(2).enumerate() {
            m.place(
                ring,
                p + DVec3::Y * y[0],
                bevy_math::DMat3::IDENTITY,
                DVec3::ONE,
            );
            let rows = ((y[1] - y[0]) / (3.2 * k)).round().max(1.0) as u32;
            for c in &sides {
                let spec = CofferSpec {
                    strips: false,
                    inlay: if i % 2 == 0 { [1.0, 2.0] } else { [2.0, 1.0] },
                    ..CofferSpec::new(0.13 * k, st)
                };
                coffers(
                    m,
                    c,
                    [0.0, c.width()],
                    [y[0] + 1.0 * k, y[1] - 0.1 * k],
                    [1, rows],
                    &[],
                    &spec,
                );
            }
        }
    }
    // low tiled roof behind the parapet
    let half = wall + 1.7 * k;
    m.block(
        at + v3(-half, gallery + 2.4 * k, -half),
        at + v3(half, gallery + 3.2 * k, half),
        0.02,
        st,
    );
    let sq = [
        v2(-half, -half),
        v2(half, -half),
        v2(half, half),
        v2(-half, half),
    ]
    .map(|p| p * 0.92);
    m.once(
        plan_solid(
            &sq,
            &[v2(0.0, 0.0), v2(0.0, 0.2 * k), v2(-half * 0.90, 2.6 * k)],
        ),
        Stuff::Terracotta,
    )
    .map(|id| {
        let p = &mut m.pieces[id as usize].m;
        for (r, d) in p.iter_mut().zip([at.x, at.y + gallery + 3.2 * k, at.z]) {
            r[3] += d as f32;
        }
    });
}

/// Eight stones that turn a square hole of the half side `half` into a round one of the radius `r`,
/// with a moulding round it.
#[allow(clippy::too_many_arguments)]
fn round_in_square(
    m: &mut BuildingModel,
    f: &Face,
    u: f64,
    y: f64,
    r: f64,
    half: f64,
    thick: f64,
    st: Stuff,
) {
    for i in 0..8 {
        let a0 = PI * 0.25 * f64::from(i);
        let sq = |a: f64| {
            let d = v2(a.cos(), a.sin());
            d * half / d.x.abs().max(d.y.abs())
        };
        let mut p = vec![sq(a0), sq(a0 + PI * 0.25)];
        p.extend((0..=4).rev().map(|j| {
            let a = a0 + PI * 0.0625 * f64::from(j);
            v2(a.cos(), a.sin()) * r
        }));
        let s = m.shape(plate(&p, -thick, 0.0, 0.006), st);
        f.put(m, s, u, y, 0.0);
    }
    let ring: Vec<DVec2> = (0..36)
        .map(|i| {
            let a = TAU * f64::from(i) / 36.0;
            v2(a.cos(), a.sin()) * r * 1.16
        })
        .collect();
    let s = m.shape(frame_ring(&ring, r * 0.16, -0.05, 0.16, 0.05), st);
    f.put(m, s, u, y, 0.0);
}
