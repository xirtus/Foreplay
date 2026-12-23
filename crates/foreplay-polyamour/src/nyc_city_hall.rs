// SPDX-License-Identifier: MPL-2.0
//! City Hall, New York (`foreplay-polyamour::nyc_city_hall`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Built 1803 to 1812 to the design of Joseph-François Mangin and John McComb Jr. Published size:
//! 216 by 105 ft (the 1803 description in the New-York Evening Post and later guide books), two
//! storeys and a basement, with an attic over the middle. The plan is a C: two wings three windows
//! wide come forward of the main front. Since 1956 the walls are Alabama limestone over a base of
//! reddish Missouri granite.
//!
//! All heights are read off a frontal photograph against the 216 ft. Below stands an Ionic order,
//! above a Corinthian one; the wings have pairs of pilasters at their corners, blind arches with
//! garlands over the upper windows and a balustrade. In the middle a porch of Ionic columns stands
//! before five arched doors, over it five large arched windows, the attic, and the cupola with its
//! clock, dome and the figure of Justice. The Justice is our own figure, not a copy of the real one.
//! What stands inside is in `nyc_city_rooms`. The back is drawn like the sides.
//! The front looks along +Z. Y = 0 is the ground.

use crate::building_model::{BuildingModel, Storey, Stuff};
use crate::building_trim::{lathe, soft_box, tube};
use crate::classical::{ClassicalError, Order, check_size, plan_solid};
use crate::classical_column::{ColumnShapes, ColumnSpec, column_shapes, pilaster_shapes};
use crate::classical_run::{BalustradeSpec, Run, balustrade};
use crate::classical_wall::{AshlarSpec, Face, flight, railing};
use crate::nyc_city_rooms::{BRICK, Levels, STONE, cupola_place, rooms};
use crate::nyc_facade::{Fill, Head, Opening, Works, cap_profile, festoon, keystone};
use crate::nyc_liberty_figure::{FigureSpec, robed_figure};
use crate::nyc_masonry::{FT, flagstaff, v2, v3};
use crate::nyc_structure::{Wall, Way, room};
use crate::roman_arch::vault_panel;
use crate::take_apart::close;
use bevy_math::{DVec2, DVec3};
use foreplay_people::{PoseSpec, Side, motion::curl_hand};
use std::f64::consts::{FRAC_PI_4, PI, TAU};

/// Sizes in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CityHallSpec {
    /// Across the front and from front to back.
    pub width: f64,
    pub depth: f64,
    /// Front of a wing, and how far the wings stand forward of the main front.
    pub wing: f64,
    pub forward: f64,
    /// Width of the middle part, and how far it stands forward.
    pub middle: f64,
    pub step: f64,
    /// Top of the granite base, of the lower cornice, the upper cornice and the attic.
    pub base: f64,
    pub first: f64,
    pub second: f64,
    pub attic: f64,
    /// Height of the figure of Justice.
    pub justice: f64,
    /// Builds what is inside; without it there are dark blocks, for views from far away.
    pub rooms: bool,
}

impl Default for CityHallSpec {
    fn default() -> Self {
        Self {
            width: 216.0 * FT,
            depth: 105.0 * FT,
            wing: 11.05,
            forward: 8.0,
            middle: 19.4,
            step: 1.1,
            base: 2.2,
            first: 7.9,
            second: 14.6,
            attic: 18.4,
            justice: 2.75,
            rooms: true,
        }
    }
}

/// How the bays of a wall are dressed.
#[derive(Clone, Copy, PartialEq)]
enum Dress {
    /// Pilasters between the bays, pairs at the corners.
    Wing,
    /// Windows only.
    Plain,
    /// The middle: doors below, tall arched windows above.
    Middle,
}

struct Kit {
    k: f64,
    ionic: ColumnShapes,
    corinthian: ColumnShapes,
    swag: u32,
    small_swag: u32,
    key: u32,
}

fn ionic(k: f64) -> ColumnSpec {
    ColumnSpec {
        height: Some(4.42 * k),
        fluted: false,
        ..ColumnSpec::new(Order::Ionic, 0.49 * k, Stuff::Limestone)
    }
}
fn corinthian(k: f64) -> ColumnSpec {
    ColumnSpec {
        height: Some(4.55 * k),
        fluted: false,
        ..ColumnSpec::new(Order::Corinthian, 0.46 * k, Stuff::Limestone)
    }
}

/// Lays the edge `a` to `b` of the outline. `trim` shortens the wall at its two ends.
#[allow(clippy::too_many_arguments)]
fn front(
    w: &mut Works,
    s: &CityHallSpec,
    kit: &Kit,
    a: DVec3,
    b: DVec3,
    trim: [f64; 2],
    bays: u32,
    dress: Dress,
    corners: [bool; 2],
) {
    let k = kit.k;
    let len = a.distance(b);
    let out = ((b - a) / len).cross(DVec3::Y);
    let f = Face::Flat {
        origin: (a + b) * 0.5,
        out,
    };
    let u = [-len * 0.5 + trim[0], len * 0.5 - trim[1]];
    let stone = |thick: f64, edge: f64, tint: Stuff| AshlarSpec {
        thick: thick * k,
        course: 0.44 * k,
        length: 1.15 * k,
        edge: edge * k,
        stuff: tint,
    };
    let corner = if dress == Dress::Wing { 1.25 * k } else { 0.0 };
    let edge = if dress == Dress::Middle {
        1.30 * k
    } else {
        corner
    };
    let pitch = (len - 2.0 * edge) / f64::from(bays.max(1));
    let at = |i: u32| -len * 0.5 + edge + pitch * (f64::from(i) + 0.5);

    // granite base with its windows
    w.m.tint = 5.0;
    let low: Vec<Opening> = if dress == Dress::Middle {
        vec![]
    } else {
        (0..bays)
            .map(|i| {
                Opening::flat(at(i), 0.18 * k, 1.35 * k, 1.45 * k, Fill::Sash(4, 2)).back(0.3 * k)
            })
            .collect()
    };
    let g = AshlarSpec {
        course: 0.42 * k,
        ..stone(0.62, 0.012, Stuff::Granite)
    };
    let base = Face::Flat {
        origin: (a + b) * 0.5 + out * 0.10 * k,
        out,
    };
    let over = |t: f64| {
        if t > 0.0 {
            t - 0.10 * k
        } else if len > 3.0 * k {
            -0.10 * k
        } else {
            0.0
        }
    };
    w.wall(
        &base,
        [-len * 0.5 + over(trim[0]), len * 0.5 - over(trim[1])],
        [-1.0, s.base - 0.16 * k],
        &low,
        0.0,
        &g,
    );
    w.m.tint = 0.0;

    // walls; the limestone of 1954 is a skin on the brick, which carries the building
    w.m.bears = !s.rooms;
    let wall = stone(0.52, 0.018, Stuff::Limestone);
    let patch = stone(0.30, 0.006, Stuff::Limestone);
    let inner = Face::Flat {
        origin: (a + b) * 0.5 - out * 0.17 * k,
        out,
    };
    let (mut lower, mut upper) = (Vec::new(), Vec::new());
    for i in 0..bays {
        let c = at(i);
        match dress {
            Dress::Middle => {
                lower.push(
                    Opening::round(c, s.base + 0.004, 1.95 * k, 4.0 * k, Fill::Door).back(0.30 * k),
                );
                upper.push(
                    Opening::round(
                        c,
                        s.first + 0.62 * k,
                        2.02 * k,
                        4.15 * k,
                        Fill::Metal(6, 10, 3),
                    )
                    .back(0.28 * k),
                );
            }
            Dress::Wing | Dress::Plain => {
                // a shallow arch, and the window in the wall behind it
                let (sill, top) = (s.base + 1.02 * k, s.base + 4.25 * k);
                lower.push(Opening {
                    u: c,
                    sill,
                    w: 1.92 * k,
                    h: top - sill,
                    head: Head::Round,
                    fill: Fill::Open,
                    back: 0.0,
                });
                w.wall(
                    &inner,
                    [c - 0.957 * k, c + 0.957 * k],
                    [sill, top - 0.004],
                    &[
                        Opening::round(c, sill + 0.10 * k, 1.42 * k, 2.82 * k, Fill::Sash(4, 3))
                            .back(0.12 * k),
                    ],
                    0.22 * k,
                    &patch,
                );
                let (sill, top) = (s.first + 0.95 * k, s.first + 5.30 * k);
                if dress == Dress::Wing {
                    upper.push(Opening {
                        u: c,
                        sill,
                        w: 1.92 * k,
                        h: top - sill,
                        head: Head::Round,
                        fill: Fill::Open,
                        back: 0.0,
                    });
                    w.wall(
                        &inner,
                        [c - 0.957 * k, c + 0.957 * k],
                        [sill, top - 0.004],
                        &[
                            Opening::flat(c, sill + 0.05 * k, 1.36 * k, 3.05 * k, Fill::Sash(4, 3))
                                .back(0.12 * k),
                        ],
                        0.0,
                        &patch,
                    );
                    w.light(|w| inner.put(&mut w.m, kit.swag, c, sill + 3.86 * k, 0.0));
                } else {
                    upper.push(
                        Opening::flat(c, sill + 0.05 * k, 1.36 * k, 3.05 * k, Fill::Sash(4, 3))
                            .back(0.26 * k),
                    );
                    // sunk panel with a garland
                    let y = sill + 3.32 * k;
                    upper.push(Opening::flat(c, y, 1.50 * k, 0.86 * k, Fill::Blank).back(0.06 * k));
                    w.light(|w| inner.put(&mut w.m, kit.small_swag, c, y + 0.62 * k, 0.11 * k));
                }
            }
        }
    }
    if s.rooms {
        w.m.bears = true;
        // brick behind the stone, from the footing to the roof, plastered on the inside
        let v = Levels::of(s);
        let along_x = out.z.abs() > 0.5;
        // past an inner corner the walls along X go on through the brick of the others
        let end = |convex: bool| match (along_x, convex) {
            (true, true) => STONE,
            (true, false) => -BRICK,
            (false, true) => BRICK,
            (false, false) => -STONE,
        } * k;
        let (e0, e1) = (end(corners[0]), end(corners[1]));
        let dir = (b - a) / len;
        let plan = |u: f64, t: f64| {
            let p = a + dir * (u + e0) - out * t;
            v2(p.x, p.z)
        };
        let ways: Vec<Way> = low
            .iter()
            .chain(&lower)
            .chain(upper.iter().filter(|o| o.fill != Fill::Blank))
            .map(|o| {
                // the window stands in the thin wall behind a blind arch
                let (up, high) = match (dress, o.fill, o.head) {
                    (Dress::Wing | Dress::Plain, Fill::Open, _) => (0.05 * k, o.h - 0.35 * k),
                    _ => (0.0, o.h),
                };
                let m = len * 0.5 - e0 + o.u;
                [m - o.w * 0.5, m + o.w * 0.5, o.sill + up, o.sill + high]
            })
            .collect();
        let top = if dress == Dress::Middle {
            s.second
        } else {
            v.eaves
        };
        Wall {
            plan: &plan,
            long: len - e0 - e1,
            t: [STONE * k, BRICK * k],
            y0: v.deep,
            top: &|_| top,
            ways: &ways,
            bend: 1,
            stuff: Stuff::Brick,
            coat: [false, true],
            ends: [false; 2],
            size: 1.3 * k,
        }
        .lay(w);
        w.m.bears = false;
    }
    let (s0, s1) = (s.first - 1.10 * k, s.second - 1.15 * k);
    w.wall(&f, u, [s.base, s0], &lower, 0.26 * k, &wall);
    w.wall(&f, u, [s0, s.first], &[], 0.0, &patch);
    w.wall(&f, u, [s.first, s1], &upper, 0.22 * k, &wall);
    w.wall(&f, u, [s1, s.second], &[], 0.0, &patch);
    w.light(|w| {
        for o in lower
            .iter()
            .chain(upper.iter().filter(|o| o.head == Head::Round))
        {
            f.put(&mut w.m, kit.key, o.u, o.sill + o.h - 0.02 * k, 0.0);
        }
        // sills
        for o in &upper {
            if o.fill != Fill::Blank && dress != Dress::Middle {
                let (p, _) = f.at(o.u, o.sill - 0.12 * k, 0.06 * k);
                w.cube(
                    p,
                    v3(o.w + 0.24 * k, 0.12 * k, 0.24 * k),
                    out.x.atan2(out.z),
                    0.012,
                    Stuff::Limestone,
                );
            }
        }
    });

    // pilasters on pedestals
    if dress != Dress::Plain {
        let mut places = Vec::new();
        for i in 1..bays {
            places.push(-len * 0.5 + edge + pitch * f64::from(i));
        }
        for e in [-1.0, 1.0] {
            places.extend([e * (len * 0.5 - 0.32 * k), e * (len * 0.5 - 0.98 * k)]);
        }
        for p in places {
            if dress == Dress::Wing {
                let (q, _) = f.at(p, 0.0, 0.07 * k);
                w.cube(
                    q + DVec3::Y * s.base,
                    v3(0.62 * k, 0.16 * k, 0.24 * k),
                    out.x.atan2(out.z),
                    0.01,
                    Stuff::Limestone,
                );
                for &(id, y) in &kit.ionic.parts {
                    f.put(&mut w.m, id, p, s0 - kit.ionic.height + y, 0.0);
                }
            }
            let (q, _) = f.at(p, 0.0, 0.07 * k);
            w.cube(
                q + DVec3::Y * s.first,
                v3(0.60 * k, s1 - kit.corinthian.height - s.first, 0.24 * k),
                out.x.atan2(out.z),
                0.01,
                Stuff::Limestone,
            );
            for &(id, y) in &kit.corinthian.parts {
                f.put(&mut w.m, id, p, s1 - kit.corinthian.height + y, 0.0);
            }
        }
    }
    w.m.bears = true;
}

/// Octagon with four long and four short sides, anticlockwise as `(x, -z)`.
fn octagon(half: f64, cut: f64) -> Vec<DVec2> {
    let (h, c) = (half, half - cut);
    vec![
        v2(-c, -h),
        v2(c, -h),
        v2(h, -c),
        v2(h, c),
        v2(c, h),
        v2(-c, h),
        v2(-h, c),
        v2(-h, -c),
    ]
}

/// Justice with her scales held out and the sword down.
fn justice(w: &mut Works, at: DVec3, height: f64) -> Result<(), String> {
    let mut p = PoseSpec::rest();
    let (x, y, z) = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]);
    p.rotate_side("humerus", Side::Left, z, 8.0);
    p.rotate_side("humerus", Side::Left, y, -20.0);
    p.rotate_side("humerus", Side::Right, z, 62.0);
    p.rotate_side("humerus", Side::Right, x, -8.0);
    for b in ["ulna", "radius"] {
        p.rotate_side(b, Side::Left, y, -18.0);
        p.rotate_side(b, Side::Right, y, 35.0);
    }
    curl_hand(&mut p, Side::Left, 1.0);
    curl_hand(&mut p, Side::Right, 1.0);
    let fig = robed_figure(
        &FigureSpec {
            height,
            seed: 1812,
            plate: height,
            folds: 1.0,
        },
        &p,
    )?;
    let mv = |mut m: crate::building_pieces::PieceMesh| {
        for v in &mut m.vertices {
            for (c, d) in v.pos.iter_mut().zip(at.to_array()) {
                *c += d as f32;
            }
        }
        m
    };
    // the hand that is furthest to the left of her in the pose
    let far = |sign: f32| {
        let m = &fig.body;
        let i = (0..m.vertices.len()).max_by(|a, b| {
            (m.vertices[*a].pos[0] * sign).total_cmp(&(m.vertices[*b].pos[0] * sign))
        });
        i.map_or(DVec3::ZERO, |i| {
            DVec3::from(m.vertices[i].pos.map(f64::from))
        }) - v3(f64::from(sign) * height * 0.028, 0.0, 0.0)
    };
    let (l, r) = (far(1.0) + at, far(-1.0) + at);
    w.m.once(close(mv(crate::nyc_figures::hair(&fig))), Stuff::Stucco);
    w.m.once(close(mv(fig.robe)), Stuff::Stucco);
    w.m.once(close(mv(fig.body)), Stuff::Stucco);
    let h = height;
    // scales
    let top = l + DVec3::Y * 0.05 * h;
    w.m.once(
        tube(&[l - DVec3::Y * 0.03 * h, top], 0.006 * h, 8),
        Stuff::Gilt,
    );
    w.m.once(
        tube(
            &[
                top - DVec3::Z * 0.13 * h,
                top + DVec3::Y * 0.012 * h,
                top + DVec3::Z * 0.13 * h,
            ],
            0.005 * h,
            8,
        ),
        Stuff::Gilt,
    );
    for e in [-1.0, 1.0] {
        let c = top + DVec3::Z * e * 0.13 * h;
        let pan = c - DVec3::Y * 0.17 * h;
        for i in 0..3 {
            let a = TAU * f64::from(i) / 3.0;
            w.m.once(
                tube(
                    &[c, pan + v3(a.cos(), 0.0, a.sin()) * 0.05 * h],
                    0.0016 * h,
                    5,
                ),
                Stuff::Gilt,
            );
        }
        w.m.once(
            lathe(
                &[
                    v2(0.0, -0.016 * h),
                    v2(0.03 * h, -0.012 * h),
                    v2(0.052 * h, 0.0),
                    v2(0.048 * h, 0.0),
                    v2(0.028 * h, -0.008 * h),
                    v2(0.0, -0.011 * h),
                ],
                pan,
                20,
            ),
            Stuff::Gilt,
        );
    }
    // sword, point down
    w.m.once(
        soft_box(
            r + v3(-0.009, -0.42, -0.003) * h,
            r + v3(0.009, 0.03, 0.003) * h,
            0.002 * h,
        ),
        Stuff::Gilt,
    );
    w.m.once(
        soft_box(
            r + v3(-0.045, 0.028, -0.006) * h,
            r + v3(0.045, 0.042, 0.006) * h,
            0.003 * h,
        ),
        Stuff::Gilt,
    );
    Ok(())
}

/// Clock face with its numerals as bars, on a wall that looks along +Z.
fn clock(r: f64) -> [crate::building_pieces::PieceMesh; 2] {
    use crate::building_trim::{join, plate};
    let ring = |r: f64, z0: f64, z1: f64| {
        plate(
            &(0..48)
                .map(|i| v2(r, 0.0).rotate(DVec2::from_angle(TAU * f64::from(i) / 48.0)))
                .collect::<Vec<_>>(),
            z0,
            z1,
            0.0,
        )
    };
    let mut marks = crate::building_pieces::PieceMesh::default();
    let bar = |a: f64, r0: f64, r1: f64, w: f64, z: f64| {
        let d = DVec2::from_angle(a);
        let n = d.perp() * w;
        plate(
            &[d * r0 - n, d * r1 - n, d * r1 + n, d * r0 + n],
            z,
            z + 0.006,
            0.0,
        )
    };
    for i in 0..60 {
        let a = TAU * f64::from(i) / 60.0;
        let hour = i % 5 == 0;
        join(
            &mut marks,
            &bar(
                a,
                r * if hour { 0.70 } else { 0.90 },
                r * 0.95,
                r * if hour { 0.030 } else { 0.008 },
                0.021,
            ),
        );
    }
    // ten past ten
    join(
        &mut marks,
        &bar(
            PI * 0.5 + TAU * (1.0 - 10.17 / 12.0),
            -r * 0.12,
            r * 0.52,
            r * 0.035,
            0.03,
        ),
    );
    join(
        &mut marks,
        &bar(
            PI * 0.5 - TAU * 10.0 / 60.0,
            -r * 0.15,
            r * 0.80,
            r * 0.022,
            0.04,
        ),
    );
    [ring(r, 0.0, 0.02), marks]
}

fn cupola(w: &mut Works, at: DVec3, k: f64, figure: f64) -> Result<(), String> {
    let paint = Stuff::Stucco;
    // eight mitred lengths round a hollow, with a deck of boards on top
    let solid = |w: &mut Works, half: f64, cut: f64, y: f64, p: Vec<DVec2>| {
        let ring: Vec<DVec3> = octagon(half * k, cut * k)
            .iter()
            .map(|q| at + v3(q.x, y * k, -q.y))
            .collect();
        let (lo, hi) = (p[0].y * k, p[p.len() - 1].y * k);
        let mut o: Vec<DVec2> = p.iter().map(|q| *q * k).collect();
        o[0].x = -0.22 * k;
        let last = o.len() - 1;
        o[last].x = o[last].x.max(-0.10 * k);
        o.insert(1, v2(p[0].x * k, lo));
        o.push(v2(-0.22 * k, hi));
        w.moulding(&Run::new(ring, true), &o, 2.0 * k, paint);
        let deck = plan_solid(
            &octagon((half - 0.20) * k, (cut - 0.08) * k),
            &[v2(0.0, 0.0), v2(0.0, 0.05 * k)],
        );
        let id = w.m.shape(deck, Stuff::Timber);
        w.m.stand(id, at + DVec3::Y * (y * k + hi - 0.05 * k), 0.0);
    };
    // four posts from the steel beams up into the dome
    for x in [-0.92, 0.92] {
        for z in [-0.92, 0.92] {
            for (a, b) in [(-0.33, 1.7), (1.7, 6.05), (6.05, 8.0)] {
                w.m.block(
                    at + v3(x - 0.10, a, z - 0.10) * k,
                    at + v3(x + 0.10, b, z + 0.10) * k,
                    0.0,
                    Stuff::Timber,
                );
            }
        }
    }
    // pedestal in two steps
    solid(
        w,
        2.62,
        1.0,
        -0.3,
        vec![v2(0.0, 0.0), v2(0.0, 0.95), v2(-0.05, 1.0)],
    );
    solid(
        w,
        2.45,
        1.0,
        0.7,
        vec![
            v2(0.0, 0.0),
            v2(0.0, 0.72),
            v2(0.03, 0.76),
            v2(0.12, 0.84),
            v2(0.12, 0.95),
            v2(0.06, 1.0),
        ],
    );
    // body: four walls with arched openings, four plain ones behind the columns
    let (y0, h) = (1.7, 4.35);
    let (half, cut) = (1.78, 0.72);
    let col = ColumnSpec {
        height: Some(3.95 * k),
        fluted: false,
        ..ColumnSpec::new(Order::Composite, 0.38 * k, paint)
    };
    let shapes = column_shapes(&mut w.m, &col);
    let spec = AshlarSpec {
        thick: 0.24 * k,
        course: h * k / 6.0,
        length: 2.4 * k,
        edge: 0.004,
        stuff: paint,
    };
    let marks = clock(0.56 * k);
    let face = w.m.shape(marks[0].clone(), Stuff::Marble);
    let hands = w.m.shape(marks[1].clone(), Stuff::Dark);
    for i in 0..8 {
        let a = FRAC_PI_4 * f64::from(i);
        let o = v3(a.sin(), 0.0, a.cos());
        if i % 2 == 0 {
            let f = Face::Flat {
                origin: v3(at.x, 0.0, at.z) + o * half * k,
                out: o,
            };
            let e = (half - cut) * k;
            let hole = Opening::round(
                0.0,
                at.y + (y0 + 0.45) * k,
                1.28 * k,
                3.05 * k,
                Fill::Sash(4, 4),
            )
            .back(0.12 * k);
            w.wall(
                &f,
                [-e, e],
                [at.y + y0 * k, at.y + (y0 + h) * k],
                &[hole],
                0.2 * k,
                &spec,
            );
            w.light(|w| {
                for id in [face, hands] {
                    f.put(&mut w.m, id, 0.0, at.y + (y0 + 2.86) * k, -0.10 * k);
                }
            });
        } else {
            let d = (half * 2.0 - cut) * std::f64::consts::FRAC_1_SQRT_2;
            let f = Face::Flat {
                origin: v3(at.x, 0.0, at.z) + o * d * k,
                out: o,
            };
            let e = cut * std::f64::consts::FRAC_1_SQRT_2 * k;
            w.wall(
                &f,
                [-e, e],
                [at.y + y0 * k, at.y + (y0 + h) * k],
                &[],
                0.0,
                &spec,
            );
            let side = v3(o.z, 0.0, -o.x);
            for q in [-1.0, 1.0] {
                w.column(
                    &shapes,
                    at + (o * (d + 0.42) + side * q * 0.44) * k + DVec3::Y * (y0 + 0.02) * k,
                    a,
                );
            }
        }
    }
    // cornice, attic with urns, dome
    let c: Vec<DVec2> = [
        [0.0, 0.0],
        [0.05, 0.0],
        [0.05, 0.22],
        [0.09, 0.26],
        [0.09, 0.46],
        [0.16, 0.52],
        [0.40, 0.56],
        [0.40, 0.72],
        [0.50, 0.84],
        [0.50, 0.90],
        [0.0, 1.0],
    ]
    .map(|p| v2(p[0], p[1]))
    .to_vec();
    solid(w, 2.28, 0.98, y0 + 3.98, c);
    solid(
        w,
        2.02,
        0.92,
        y0 + 4.98,
        vec![
            v2(0.0, 0.0),
            v2(0.0, 0.62),
            v2(-0.06, 0.70),
            v2(-0.10, 1.05),
            v2(0.02, 1.12),
            v2(0.02, 1.24),
            v2(-0.10, 1.28),
        ],
    );
    let urn = lathe(
        &[
            v2(0.0, 0.0),
            v2(0.15, 0.0),
            v2(0.15, 0.10),
            v2(0.07, 0.16),
            v2(0.17, 0.34),
            v2(0.21, 0.50),
            v2(0.12, 0.60),
            v2(0.14, 0.64),
            v2(0.0, 0.82),
        ]
        .map(|p| p * k),
        DVec3::ZERO,
        18,
    );
    let urn = w.m.shape(urn, paint);
    for i in 0..4 {
        let a = FRAC_PI_4 + PI * 0.5 * f64::from(i);
        w.m.stand(
            urn,
            at + v3(a.sin(), 0.0, a.cos()) * 2.30 * k + DVec3::Y * (y0 + 4.96) * k,
            0.0,
        );
    }
    let y1 = y0 + 6.26;
    let foot = at + DVec3::Y * y1 * k;
    let turned = |p: &[[f64; 2]]| {
        lathe(
            &p.iter().map(|q| v2(q[0], q[1]) * k).collect::<Vec<_>>(),
            foot,
            64,
        )
    };
    w.m.once(
        turned(&[
            [1.55, 0.0],
            [1.86, 0.0],
            [1.86, 0.30],
            [1.95, 0.36],
            [1.95, 0.46],
            [1.80, 0.50],
            [1.55, 0.50],
            [1.55, 0.0],
        ]),
        paint,
    );
    // sheets of the dome on a round of ribs
    let rib = |u: f64, v: f64, d: f64| {
        let (a, e) = (u * TAU, PI * 0.5 * v * 0.86);
        let r = (1.71 + d / k) * e.cos();
        foot + v3(
            a.sin() * r,
            0.50 + 1.72 * e.sin() * (1.71 + d / k) / 1.76,
            a.cos() * r,
        ) * k
    };
    for i in 0..12 {
        for j in 0..3 {
            let share =
                |i: u32, n: u32| [f64::from(i) / f64::from(n), f64::from(i + 1) / f64::from(n)];
            w.m.once(
                vault_panel(&rib, share(i, 12), share(j, 3), 0.05 * k, None, 6, 0.0005),
                paint,
            );
        }
    }
    w.m.once(
        turned(&[
            [0.0, 2.12],
            [0.42, 2.12],
            [0.42, 2.36],
            [0.52, 2.40],
            [0.52, 2.50],
            [0.36, 2.54],
            [0.36, 2.86],
            [0.46, 2.92],
            [0.46, 3.0],
            [0.0, 3.0],
        ]),
        paint,
    );
    w.light(|w| justice(w, at + DVec3::Y * (y1 + 2.995) * k, figure))
}

/// Builds City Hall.
pub fn city_hall(s: &CityHallSpec) -> Result<BuildingModel, String> {
    let k = s.second / 14.6;
    let check = |what, v: f64, lo: f64, hi: f64| {
        check_size(what, v, lo * k, hi * k).map_err(|e: ClassicalError| e.to_string())
    };
    check_size("second", s.second, 5.0, 40.0).map_err(|e| e.to_string())?;
    check("width", s.width, 48.0, 90.0)?;
    check("depth", s.depth, 22.0, 60.0)?;
    check("wing", s.wing, 8.5, 14.0)?;
    check("forward", s.forward, 3.0, 14.0)?;
    check("middle", s.middle, 15.0, 26.0)?;
    check("step", s.step, 0.5, 4.0)?;
    check("base", s.base, 1.9, 2.8)?;
    check("first", s.first - s.base, 5.4, 6.6)?;
    check("second storey", s.second - s.first, 6.45, 7.5)?;
    check("attic", s.attic - s.second, 3.2, 5.0)?;
    check("justice", s.justice, 1.0, 6.0)?;
    let mut w = Works::new();
    w.bars = Some(Stuff::PaintedWood);
    let li = Stuff::Limestone;
    let (hw, hd) = (s.width * 0.5, s.depth * 0.5);
    let (zf, xi, xm) = (hd - s.forward, hw - s.wing, s.middle * 0.5);
    let zm = zf + s.step;
    let kit = Kit {
        k,
        ionic: pilaster_shapes(&mut w.m, &ionic(k), 0.46 * k, 0.11 * k),
        corinthian: pilaster_shapes(&mut w.m, &corinthian(k), 0.43 * k, 0.11 * k),
        swag: w.m.shape(festoon(1.05 * k, 0.32 * k), li),
        small_swag: w.m.shape(festoon(0.95 * k, 0.26 * k), li),
        key: w.m.shape(keystone(0.26 * k, 0.40 * k, 0.13 * k), li),
    };

    // ---- walls round the C ----
    let pts = [
        v3(-hw, 0.0, hd),
        v3(-xi, 0.0, hd),
        v3(-xi, 0.0, zf),
        v3(-xm, 0.0, zf),
        v3(-xm, 0.0, zm),
        v3(xm, 0.0, zm),
        v3(xm, 0.0, zf),
        v3(xi, 0.0, zf),
        v3(xi, 0.0, hd),
        v3(hw, 0.0, hd),
        v3(hw, 0.0, -hd),
        v3(-hw, 0.0, -hd),
    ];
    let n = pts.len();
    let convex = |i: usize| {
        let (a, p, b) = (pts[(i + n - 1) % n], pts[i % n], pts[(i + 1) % n]);
        (p - a).cross(b - p).y > 0.0
    };
    for i in 0..n {
        let (a, b) = (pts[i], pts[(i + 1) % n]);
        let len = a.distance(b);
        let along_z = (a.x - b.x).abs() < 1e-9;
        let t = |c: bool| if along_z && c { 0.62 * k } else { 0.0 };
        let trim = [t(convex(i)), t(convex(i + 1))];
        let (bays, dress) = match i {
            0 | 8 => (3, Dress::Wing),
            4 => (5, Dress::Middle),
            3 | 5 => (0, Dress::Plain),
            _ => ((len / (3.05 * k)).round() as u32, Dress::Plain),
        };
        let trim = if bays == 0 { [0.0, 0.0] } else { trim };
        front(
            &mut w,
            s,
            &kit,
            a,
            b,
            trim,
            bays,
            dress,
            [convex(i), convex(i + 1)],
        );
    }
    let up = |y: f64| Run::new(pts.iter().map(|p| *p + DVec3::Y * y).collect(), true);
    w.moulding(
        &up(s.base - 0.16 * k),
        &cap_profile(0.16 * k, 0.16 * k, 0.4 * k),
        1.6 * k,
        li,
    );
    // the two entablatures and the parapet
    for (y, col) in [
        (s.first - 1.10 * k, ionic(k)),
        (s.second - 1.15 * k, corinthian(k)),
    ] {
        w.entablature(&up(y), &col, &[], 1.0, 0.05 * k, true);
    }
    // the parapet runs round everything but the middle, which carries the attic
    let mut left: Vec<DVec3> = (6..n)
        .chain(0..4)
        .map(|i| pts[i] + DVec3::Y * (s.second - 0.01))
        .collect();
    let l = left.len();
    left[0].x += 0.05 * k;
    left[l - 1].x -= 0.05 * k;
    let open = Run::new(left, false);
    let mut stations = vec![0.0];
    for i in 0..l - 1 {
        let (a, b) = (
            open.station(i),
            if i + 2 == l {
                open.length()
            } else {
                open.station(i + 1)
            },
        );
        let c = ((b - a) / (3.05 * k)).round().max(1.0);
        stations.extend((1..=c as usize).map(|j| a + (b - a) * j as f64 / c));
    }
    balustrade(
        &mut w.m,
        &open,
        &stations,
        &BalustradeSpec {
            post: 0.72 * k,
            ..BalustradeSpec::new(1.0 * k, li)
        },
    );

    // ---- attic over the middle ----
    let back = zf - 11.0 * k;
    let (ya, yt) = (s.second, s.attic);
    let spec = AshlarSpec {
        thick: 0.45 * k,
        course: 0.40 * k,
        length: 1.1 * k,
        edge: 0.024 * k,
        stuff: li,
    };
    let small = pilaster_shapes(
        &mut w.m,
        &ColumnSpec {
            height: Some(1.85 * k),
            fluted: false,
            ..ColumnSpec::new(Order::Tuscan, 0.30 * k, li)
        },
        0.30 * k,
        0.07 * k,
    );
    let (cx, cz) = (0.0, (zm + back) * 0.5);
    let hz = (zm - back) * 0.5 - 0.35 * k;
    let hx = xm - 0.35 * k;
    for (i, (f, e)) in crate::us_stone::rect_faces(hx, hz).into_iter().enumerate() {
        let Face::Flat { origin, out } = f else {
            continue;
        };
        let f = Face::Flat {
            origin: origin + v3(cx, 0.0, cz),
            out,
        };
        let t = if i % 2 == 0 { e } else { e - spec.thick };
        let bays = if i % 2 == 0 { 5 } else { 3 };
        let pitch = if i % 2 == 0 {
            (s.middle - 2.6 * k) / 5.0
        } else {
            2.0 * e / 3.0
        };
        let c = |j: u32| pitch * (f64::from(j) - f64::from(bays - 1) * 0.5);
        let open: Vec<Opening> = (0..bays)
            .map(|j| {
                Opening::flat(c(j), ya + 1.05 * k, 1.28 * k, 1.62 * k, Fill::Sash(3, 2))
                    .back(0.2 * k)
            })
            .collect();
        w.wall(&f, [-t, t], [ya, yt - 0.55 * k], &open, 0.0, &spec);
        for j in 0..=bays {
            let u = pitch * (f64::from(j) - f64::from(bays) * 0.5);
            for q in [-0.21, 0.21] {
                let u = (u + q * k).clamp(-e + 0.18 * k, e - 0.18 * k);
                let (p, _) = f.at(u, ya + 0.32 * k, 0.05 * k);
                w.cube(
                    p,
                    v3(0.40 * k, 0.62 * k, 0.16 * k),
                    out.x.atan2(out.z),
                    0.008,
                    li,
                );
                for &(id, y) in &small.parts {
                    f.put(&mut w.m, id, u, ya + 0.95 * k + y, 0.0);
                }
            }
        }
        // brackets of the window heads
        for o in &open {
            let (p, _) = f.at(o.u, o.sill + o.h + 0.05 * k, 0.05 * k);
            w.cube(
                p,
                v3(o.w + 0.36 * k, 0.12 * k, 0.24 * k),
                out.x.atan2(out.z),
                0.01,
                li,
            );
        }
    }
    let ring = |y: f64| {
        Run::new(
            crate::us_stone::rect_run(hx, hz, y)
                .iter()
                .map(|p| *p + v3(cx, 0.0, cz))
                .collect(),
            true,
        )
    };
    w.moulding(
        &ring(ya),
        &crate::nyc_facade::base_profile(0.16 * k, 0.32 * k, 0.1 * k),
        1.8 * k,
        li,
    );
    w.moulding(
        &ring(yt - 0.86 * k),
        &cap_profile(0.10 * k, 0.14 * k, 0.05 * k),
        1.8 * k,
        li,
    );
    w.moulding(
        &ring(yt - 0.55 * k),
        &crate::nyc_facade::cornice_profile(0.42 * k, 0.55 * k, 0.45 * k),
        1.8 * k,
        li,
    );

    // ---- roofs, floors, the dark inside ----
    if s.rooms {
        rooms(&mut w, s);
    } else {
        w.slabs(
            v2(-hx + 0.1, back + 0.45 * k),
            v2(hx - 0.1, zm - 0.45 * k),
            [yt - 0.30 * k, yt - 0.02 * k],
            2.4 * k,
            Stuff::Lead,
        );
        let deep = 0.55 * k;
        for (lo, hi) in [
            (v2(-hw, -hd), v2(-xi, hd)),
            (v2(xi, -hd), v2(hw, hd)),
            (
                v2(-xi + deep * 2.0 + 0.004, -hd),
                v2(xi - deep * 2.0 - 0.004, zf),
            ),
        ] {
            let (a, b) = (lo + deep, hi - deep);
            let inner_wing = lo.x < -hw + 0.1 || hi.x > hw - 0.1;
            let (ax, bx) = if inner_wing {
                (lo.x + deep, hi.x - deep)
            } else {
                (lo.x - deep * 3.0 - 0.004, hi.x + deep * 3.0 + 0.004)
            };
            w.slabs(
                v2(ax, a.y),
                v2(bx, b.y),
                [s.second - 0.34 * k, s.second - 0.06 * k],
                2.4 * k,
                Stuff::Lead,
            );
            w.light(|w| {
                w.m.block(
                    v3(ax + 0.03, 0.0, a.y + 0.03),
                    v3(bx - 0.03, s.second - 0.36 * k, b.y - 0.03),
                    0.0,
                    Stuff::Dark,
                )
            });
        }
        w.light(|w| {
            w.m.block(
                v3(-hx + 0.5 * k, ya + 0.01, back + 0.9 * k),
                v3(hx - 0.5 * k, yt - 0.32 * k, zm - 0.9 * k),
                0.0,
                Stuff::Dark,
            )
        });
    }
    let outline: Vec<DVec2> = pts.iter().map(|p| v2(p.x, -p.z)).collect();
    for (a, b) in [
        (0.0, s.base),
        (s.base, s.first),
        (s.first, s.second),
        (s.second, s.attic),
    ] {
        w.m.storeys.push(Storey {
            outline: outline.clone(),
            holes: vec![],
            elevation: a,
            height: b - a,
        });
    }

    // ---- porch ----
    let column = ColumnSpec {
        height: Some(s.first - 1.24 * k - s.base),
        fluted: false,
        ..ColumnSpec::new(Order::Ionic, 0.56 * k, li)
    };
    let shapes = column_shapes(&mut w.m, &column);
    let pitch = (s.middle - 2.6 * k) / 5.0;
    let (px, pz) = (pitch * 2.5 + 0.55 * k, zm + 4.0 * k);
    let floor = s.base;
    for e in [-1.0, 1.0] {
        for i in 1..3 {
            w.column(
                &shapes,
                v3(e * pitch * (f64::from(i) - 0.5), floor, pz),
                0.0,
            );
        }
        w.column(&shapes, v3(e * px, floor, pz), 0.0);
        w.column(&shapes, v3(e * (px - 0.86 * k), floor, pz), 0.0);
        w.column(&shapes, v3(e * px, floor, zm + 0.62 * k), 0.0);
    }
    let head = floor + shapes.height;
    let beam = vec![
        v3(-px, head, zm + 0.30 * k),
        v3(-px, head, pz),
        v3(px, head, pz),
        v3(px, head, zm + 0.30 * k),
    ];
    let top = w.entablature(
        &Run::new(beam.clone(), false),
        &column,
        &[],
        1.0,
        0.24 * k,
        true,
    );
    w.slabs(
        v2(-px + 0.25 * k, zm + 0.45 * k),
        v2(px - 0.25 * k, pz - 0.25 * k),
        [top - 0.50 * k, top],
        1.7 * k,
        li,
    );
    let rail: Vec<DVec3> = beam
        .iter()
        .map(|p| v3(p.x, top, if p.z < pz { zm + 0.55 * k } else { p.z }))
        .collect();
    let rail = Run::new(rail, false);
    let mut posts = vec![0.0, rail.station(1)];
    posts.extend((0..4).map(|i| rail.station(1) + px + pitch * (f64::from(i) - 1.5)));
    posts.extend([rail.station(2), rail.length()]);
    balustrade(
        &mut w.m,
        &rail,
        &posts,
        &BalustradeSpec {
            post: 0.55 * k,
            ..BalustradeSpec::new(0.98 * k, li)
        },
    );
    // floor and the broad steps
    let (sx, fz) = (px + 2.6 * k, pz + 0.75 * k);
    w.m.tint = 1.0;
    let stone = AshlarSpec {
        thick: 0.6 * k,
        course: 0.44 * k,
        length: 1.4 * k,
        edge: 0.01,
        stuff: Stuff::Granite,
    };
    let f = |x: f64, z: f64, out: DVec3| Face::Flat {
        origin: v3(x, 0.0, z),
        out,
    };
    let deep = (fz - zm - 0.105 * k) * 0.5;
    for e in [-1.0, 1.0] {
        w.wall(
            &f(e * sx, zm + 0.105 * k + deep, DVec3::X * e),
            [-deep, deep],
            [-0.8, floor - 0.14 * k],
            &[],
            0.0,
            &stone,
        );
    }
    w.slabs(
        v2(-sx - 0.05, zm + 0.11 * k),
        v2(sx + 0.05, fz),
        [floor - 0.14 * k, floor],
        1.5 * k,
        Stuff::Granite,
    );
    if s.rooms {
        // a wall under the columns, and a brick vault from it to the building
        let (inner, wall) = (sx - 0.6 * k, fz - 1.15 * k);
        let plan = |s: f64, t: f64| v2(s - inner, wall + t);
        Wall {
            plan: &plan,
            long: 2.0 * inner,
            t: [0.0, fz - wall - 0.005],
            y0: -1.6 * k,
            top: &|_| floor - 0.14 * k,
            ways: &[],
            bend: 1,
            stuff: Stuff::Granite,
            coat: [false; 2],
            ends: [false; 2],
            size: 1.4 * k,
        }
        .lay(&mut w);
        room(
            &mut w,
            v2(-inner, zm + 0.12 * k),
            v2(inner, wall),
            floor - 0.14 * k,
            k,
            Stuff::Granite,
        );
    } else {
        w.m.block(
            v3(-sx + 0.61 * k, -0.8, zm + 0.2 * k),
            v3(sx - 0.61 * k, floor - 0.15 * k, fz - 0.01),
            0.0,
            Stuff::Granite,
        );
    }
    let steps = (s.base / 0.169).round() as u32;
    let tread = 0.36 * k;
    flight(
        &mut w.m,
        v3(0.0, floor, fz + 0.004),
        2.0 * sx - 1.3 * k,
        s.base,
        steps,
        tread,
        Stuff::Granite,
    );
    let long = tread * f64::from(steps - 1);
    for e in [-1.0, 1.0] {
        // the cheeks go down with the steps in three blocks
        for i in 0..3 {
            let z = |i: i32| fz + 0.004 + long * f64::from(i) / 3.0;
            let y = floor - s.base * f64::from(i) / 3.0;
            let x = e * (sx - 0.31 * k);
            w.m.block(
                v3(x - 0.33 * k, -0.8, z(i) + 0.001),
                v3(x + 0.33 * k, y, z(i + 1)),
                0.015,
                Stuff::Granite,
            );
        }
    }
    w.m.tint = 3.0;
    w.light(|w| {
        for e in [-1.0, 1.0] {
            let line: Vec<DVec3> = (0..=4)
                .map(|i| {
                    v3(
                        e * (sx - 3.0 * k),
                        floor - s.base * (f64::from(i) * 0.25 * 0.94 + 0.04),
                        fz + long * f64::from(i) * 0.25 + 0.1,
                    )
                })
                .collect();
            railing(&mut w.m, &line, 0.9, Stuff::WroughtIron);
        }
    });
    w.m.tint = 0.0;

    // ---- cupola and flagstaffs ----
    cupola(&mut w, v3(0.0, yt - 0.02, cupola_place(s)), k, s.justice)?;
    let flag = v2(2.9, 1.7) * k;
    for e in [-1.0, 1.0] {
        flagstaff(
            &mut w.m,
            v3(e * (hw - s.wing * 0.06), s.second, hd - 1.4 * k),
            10.5 * k,
            flag,
            0.0,
        );
        flagstaff(
            &mut w.m,
            v3(e * (hx - 0.7 * k), yt - 0.02 * k, zm - 1.6 * k),
            10.5 * k,
            flag,
            0.0,
        );
    }
    // every piece belongs to the storey its middle lies in
    let ys: Vec<f64> = w.m.boxes().iter().map(|b| b.center.y).collect();
    for (p, y) in w.m.pieces.iter_mut().zip(ys) {
        p.storey = [s.base, s.first, s.second]
            .iter()
            .filter(|l| y >= **l)
            .count() as u16;
    }
    // capitals and mouldings of the pilasters are drawn without their hidden backs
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
        for rooms in [true, false] {
            let m = city_hall(&CityHallSpec {
                rooms,
                ..Default::default()
            })
            .unwrap();
            assert!(
                m.pieces
                    .iter()
                    .all(|p| (p.storey as usize) < m.storeys.len())
            );
            if rooms {
                crate::demolish::demolishable(&m).unwrap();
            }
        }
    }

    #[test]
    fn matches_the_published_plan() {
        let m = city_hall(&CityHallSpec::default()).unwrap();
        // the walls at the first floor, without cornices and steps
        let (mut lo, mut hi) = (DVec3::MAX, DVec3::MIN);
        for (b, p) in m.boxes().iter().zip(&m.pieces) {
            let stuff = m.shapes[p.shape as usize].stuff;
            if stuff == Stuff::Limestone && b.center.y > 3.0 && b.center.y < 6.0 {
                lo = lo.min(b.center);
                hi = hi.max(b.center);
            }
        }
        let (w, d) = (hi.x - lo.x + 0.52, hi.z - lo.z + 0.52);
        assert!((w / (216.0 * FT) - 1.0).abs() < 0.02, "width {w}");
        assert!((d / (105.0 * FT) - 1.0).abs() < 0.02, "depth {d}");
        assert!(m.pieces.len() <= 60_000, "{}", m.pieces.len());
    }

    #[test]
    fn other_sizes_build() {
        let d = CityHallSpec::default();
        for k in [0.6, 1.4] {
            city_hall(&CityHallSpec {
                width: d.width * k,
                depth: d.depth * k,
                wing: d.wing * k,
                forward: d.forward * k,
                middle: d.middle * k,
                step: d.step * k,
                base: d.base * k,
                first: d.first * k,
                second: d.second * k,
                attic: d.attic * k,
                justice: d.justice * k,
                ..d
            })
            .unwrap();
        }
        let wide = city_hall(&CityHallSpec { width: 80.0, ..d }).unwrap();
        assert!(wide.pieces.len() > city_hall(&d).unwrap().pieces.len());
        assert!(city_hall(&CityHallSpec { wing: 40.0, ..d }).is_err());
    }
}
