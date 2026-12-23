// SPDX-License-Identifier: MPL-2.0
//! What stands inside Federal Hall (`foreplay-polyamour::nyc_federal_rooms`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Everything that carries [`crate::nyc_federal_hall`] behind its marble: granite footings 8 ft
//! deep, a cellar of brick vaults on granite piers, brick walls and segmental brick vaults with
//! rubble fill under every floor, the rotunda with its saucer dome of brick, and the roof.
//!
//! Published (Landmarks Preservation Commission LP-0887, National Register 75001206): the rotunda
//! is 60 ft across; four recessed bays with four Corinthian columns each stand to the north,
//! south, east and west, with narrow walls between pilasters 25 ft high on the diagonals; barrel
//! vaults over the iron balconies; a saucer dome of masonry with tapering panels, a ring and a
//! skylight that stands out above the roof; a floor of gray and cream marble in rings; walls,
//! floors and roof that cannot burn.
//!
//! Our own guesses, as no section of the building was at hand: the sizes of the rooms north and
//! south of the rotunda, the thickness of walls and vaults, the round stairs in two corners, and
//! what carries the marble tiles (iron rafters on iron beams, on brick walls and posts). Left out:
//! the sub-basement, the groins where windows cut into the balcony vaults, and the figures on the
//! balcony railings, which are plain bars here.

use crate::building_model::Stuff;
use crate::building_pieces::PieceMesh;
use crate::building_trim::{join, lathe, plate, tube};
use crate::classical::Order;
use crate::classical_column::{ColumnSpec, column_shapes, pilaster_shapes};
use crate::classical_run::{EntablatureSpec, Run, entablature};
use crate::classical_wall::railing;
use crate::iron_glass::{Rolled, bar};
use crate::nyc_facade::Works;
use crate::nyc_masonry::{FT, v2, v3};
use crate::nyc_structure::{FLAG, Wall, Way, panel, room, solid, vault};
use crate::roman_arch::{Coffer, DomeSpec, dome, vault_panel};
use bevy_math::{DVec2, DVec3};
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, TAU};

/// The shell the rooms are fitted into. All heights over Wall Street.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Shell {
    /// Scale of the whole building, 1 for the real one.
    pub k: f64,
    /// Inside of the marble walls, half sizes along X and Z, and their thickness.
    pub inside: DVec2,
    pub wall: f64,
    /// Outer foot of the platform, half sizes.
    pub foot: DVec2,
    /// Main floor, top of the walls at the sides, top of the porch ceiling, eaves.
    pub floor: f64,
    pub head: f64,
    pub ceiling: f64,
    pub eaves: f64,
    /// Inner side of the outer beam at the sides.
    pub beam: f64,
    /// Half width of the roof at the eaves and its slope.
    pub half: f64,
    pub pitch: f64,
    /// Where the roof beams end behind the pediments, and where the tiles do.
    pub gable: f64,
    pub tiles: f64,
    pub tile: f64,
}

/// Fills the shell with everything that holds the building up.
pub(crate) fn rooms(w: &mut Works, s: &Shell) {
    let k = s.k;
    let (ix, iz) = (s.inside.x, s.inside.y);
    let y0 = s.floor;
    // floors: cellar, main, upper, attic
    let cellar = y0 - 3.7 * k;
    let deep = cellar - 8.0 * FT * k;
    let upper = y0 + 4.9 * k;
    let attic = s.head + 0.1 * k;
    let level = |y: f64| move |_: DVec2| y;
    let roof = |q: DVec2| s.eaves + (s.half - q.x.abs()) * s.pitch;
    let (rafter, purlin) = (0.17 * k, 0.32 * k);

    // the rotunda: 60 ft between the pilasters, columns 25 ft high
    let col = 25.0 * FT * k;
    let dia = col / 10.0;
    let axis = (30.0 * FT + 0.42) * k;
    let (front, back) = (30.0 * FT * k + 0.10 * k, axis + 0.62 * k);
    let edge = 33f64.to_radians();
    let polar = |a: f64, r: f64| v2(a.sin() * r, a.cos() * r);
    // walls beside the balconies, and between the rotunda and the rooms
    let side = [back * edge.sin(), back * edge.sin() + 0.65 * k];
    let cross = [ix, ix + 0.85 * k];
    let mid = (cross[1] + iz) * 0.5;
    let hall = 2.65 * k;
    let thin = 0.48 * k;

    // ---- footings and cellar ----
    w.m.tint = 0.0;
    w.m.storey = 0;
    let base = level(y0 - 0.30 * k);
    let under = |w: &mut Works, a: DVec2, b: DVec2, t: [f64; 2], y: [f64; 2]| {
        let (d, long) = ((b - a).normalize(), a.distance(b));
        let plan = move |s: f64, t: f64| a + d * s + v2(-d.y, d.x) * t;
        Wall {
            plan: &plan,
            long,
            t,
            y0: y[0],
            top: &level(y[1]),
            ways: &[],
            bend: 1,
            stuff: Stuff::Granite,
            coat: [false; 2],
            ends: [false; 2],
            size: 1.5 * k,
        }
        .lay(w);
    };
    let fx = s.foot.x - 0.9;
    let fz = s.foot.y - 0.9;
    for e in [-1.0, 1.0] {
        // under the marble walls and the piers, then under the walls to the porches and the columns
        under(
            w,
            v2(e * ix, -fz),
            v2(e * ix, fz),
            if e > 0.0 {
                [ix - fx, 0.0]
            } else {
                [0.0, fx - ix]
            },
            [deep, base(DVec2::ZERO)],
        );
        under(
            w,
            v2(-ix, e * iz),
            v2(ix, e * iz),
            if e > 0.0 {
                [0.0, s.wall + 0.25 * k]
            } else {
                [-s.wall - 0.25 * k, 0.0]
            },
            [deep, base(DVec2::ZERO)],
        );
        under(
            w,
            v2(-ix, e * fz),
            v2(ix, e * fz),
            if e > 0.0 {
                [-2.0 * k, 0.0]
            } else {
                [0.0, 2.0 * k]
            },
            [deep, base(DVec2::ZERO)],
        );
    }

    // ring wall under columns and piers, with a way through on each side
    let ring = [front - 0.45 * k, back + 0.2 * k];
    let turn = |a0: f64| move |s: f64, t: f64| polar(a0 + s / axis, t);
    let whole = turn(0.0);
    let quarter = axis * FRAC_PI_2;
    let ways: Vec<Way> = (0..5)
        .map(|i| f64::from(i) * quarter)
        .flat_map(|c| {
            [
                [c - 1.0 * k, c, cellar, cellar + 2.2 * k],
                [c, c + 1.0 * k, cellar, cellar + 2.2 * k],
            ]
        })
        .map(|w| [w[0].max(0.0), w[1].min(4.0 * quarter), w[2], w[3]])
        .filter(|w| w[1] > w[0])
        .collect();
    Wall {
        plan: &whole,
        long: 4.0 * quarter,
        t: ring,
        y0: deep,
        top: &base,
        ways: &ways,
        bend: 3,
        stuff: Stuff::Granite,
        coat: [false; 2],
        ends: [false; 2],
        size: 1.5 * k,
    }
    .lay(w);
    w.m.tint = 4.0;
    for i in 0..24 {
        let a = TAU / 24.0 * axis;
        panel(
            w,
            &whole,
            [a * (f64::from(i) - 0.5), a * (f64::from(i) + 0.5)],
            ring,
            y0 - 0.30 * k,
            &level(y0),
            5,
            Stuff::Marble,
        );
    }
    w.m.tint = 0.0;
    // piers under the middle
    let (post, r1) = (0.8 * k, [4.4 * k, 5.2 * k]);
    let (rise, thick) = (0.55 * k, 0.24 * k);
    let under_floor = y0 - 0.10 * k;
    let spring = under_floor - 0.08 * k - thick - rise;
    let drum = |y0: f64, y1: f64, r: f64| {
        lathe(
            &[v2(0.0, y0), v2(r, y0), v2(r, y1), v2(0.0, y1)],
            DVec3::ZERO,
            24,
        )
    };
    let n = ((under_floor - deep) / (1.2 * k)).round().max(1.0);
    for i in 0..n as usize {
        let y = |i: usize| deep + (under_floor - deep) * i as f64 / n;
        w.m.once(drum(y(i), y(i + 1), post), Stuff::Granite);
    }
    let mr = (r1[0] + r1[1]) * 0.5;
    let inner = |s: f64, t: f64| polar(s / mr, t);
    let lintel = 0.45 * k;
    for i in 0..12 {
        let c = mr * TAU * f64::from(i) / 12.0;
        for (a, b) in [
            (deep, cellar),
            (cellar, cellar + 0.85 * k),
            (cellar + 0.85 * k, spring - lintel),
        ] {
            panel(
                w,
                &inner,
                [c - 0.42 * k, c + 0.42 * k],
                r1,
                a,
                &level(b),
                2,
                Stuff::Granite,
            );
        }
        let step = mr * TAU / 12.0;
        panel(
            w,
            &inner,
            [c, c + step],
            r1,
            spring - lintel,
            &level(spring),
            4,
            Stuff::Granite,
        );
        for h in 0..2 {
            let s = [
                c + step * 0.5 * f64::from(h),
                c + step * 0.5 * f64::from(h + 1),
            ];
            panel(
                w,
                &inner,
                s,
                r1,
                spring,
                &level(under_floor),
                3,
                Stuff::Brick,
            );
        }
    }
    for (lo, hi, n) in [(r1[1], ring[0], [36, 5]), (post, r1[0], [20, 5])] {
        let span = hi - lo;
        let r = (span * span * 0.25 + rise * rise) / (2.0 * rise);
        let half = (span * 0.5 / r).asin();
        let at = |u: f64, v: f64, d: f64| {
            let b = half * (2.0 * v - 1.0);
            let q = polar(
                u * TAU,
                ((r + d) * b.sin()).clamp(-span * 0.5, span * 0.5) + (lo + hi) * 0.5,
            );
            v3(q.x, spring + rise - r + (r + d) * b.cos(), q.y)
        };
        vault(w, &at, n, thick, under_floor, true);
    }
    // cellar floor on the earth
    w.light(|w| {
        w.slabs(
            v2(-ix, -iz),
            v2(ix, iz),
            [cellar - 0.12, cellar],
            1.6 * k,
            Stuff::Paving,
        )
    });

    // floor of the rotunda: rings of marble round one stone
    w.light(|w| {
        w.m.once(drum(under_floor, y0, 0.9 * k), Stuff::Marble);
        let r = |i: usize| 0.9 * k + (ring[0] - 0.9 * k) * i as f64 / 8.0;
        for i in 0..8 {
            let rm = (r(i) + r(i + 1)) * 0.5;
            let plan = |s: f64, t: f64| polar(s / rm, t);
            let n = ((TAU * rm / (1.25 * k)).round() as usize).max(8);
            let step = TAU * rm / n as f64;
            w.m.tint = if i % 2 == 0 { 5.0 } else { 4.0 };
            for j in 0..n {
                let s = [step * j as f64 + 0.001, step * (j + 1) as f64 - 0.001];
                panel(
                    w,
                    &plan,
                    s,
                    [r(i) + 0.001, r(i + 1) - 0.001],
                    under_floor,
                    &level(y0),
                    3,
                    Stuff::Marble,
                );
            }
        }
        w.m.tint = 0.0;
    });

    // ---- walls ----
    let mains = [cellar, y0, upper];
    let storey = |w: &mut Works, i: usize| w.m.storey = i as u16;
    for e in [-1.0, 1.0] {
        // between the rotunda and the rooms, with the ways to the hall and the side rooms
        let line = |c: f64| move |s: f64, t: f64| v2(s - ix, e * (c + t));
        let doors = |ways: &mut Vec<Way>, at: f64, half: f64, high: f64, ys: &[f64]| {
            for y in ys {
                ways.push([ix + at - half * k, ix + at + half * k, *y, *y + high * k]);
            }
        };
        let mut ways = Vec::new();
        doors(&mut ways, 0.0, 0.95, 2.9, &mains[..2]);
        doors(&mut ways, 0.0, 0.8, 2.5, &mains[2..]);
        doors(&mut ways, -4.4 * k, 0.55, 2.2, &[attic]);
        doors(&mut ways, 4.4 * k, 0.55, 2.2, &[attic]);
        let low = |q: DVec2| roof(q) - rafter - purlin;
        Wall {
            plan: &line(cross[0]),
            long: 2.0 * ix,
            t: [0.0, cross[1] - cross[0]],
            y0: deep,
            top: &low,
            ways: &ways,
            bend: 1,
            stuff: Stuff::Brick,
            coat: [true; 2],
            ends: [false; 2],
            size: 1.25 * k,
        }
        .lay(w);
        // half way through the side rooms; over the hall only in the attic
        let mut ways = vec![[ix - hall, ix + hall, deep, attic]];
        doors(&mut ways, -6.9 * k, 0.55, 2.3, &mains);
        doors(&mut ways, 6.9 * k, 0.55, 2.3, &mains);
        doors(&mut ways, -4.4 * k, 0.55, 2.2, &[attic]);
        doors(&mut ways, 4.4 * k, 0.55, 2.2, &[attic]);
        Wall {
            plan: &line(mid),
            long: 2.0 * ix,
            t: [-thin * 0.5, thin * 0.5],
            y0: deep,
            top: &low,
            ways: &ways,
            bend: 1,
            stuff: Stuff::Brick,
            coat: [true; 2],
            ends: [false; 2],
            size: 1.25 * k,
        }
        .lay(w);
        // behind the porch, over its ceiling
        Wall {
            plan: &line(iz),
            long: 2.0 * ix,
            t: [0.0, s.wall * 0.8],
            y0: s.ceiling,
            top: &low,
            ways: &[],
            bend: 1,
            stuff: Stuff::Brick,
            coat: [false; 2],
            ends: [false; 2],
            size: 1.25 * k,
        }
        .lay(w);
        for f in [-1.0, 1.0] {
            // both sides of the hall
            let long = iz - cross[1];
            let quarter = [(mid - cross[1]) * 0.5, long - (iz - mid) * 0.5];
            let plan = |s: f64, t: f64| v2(f * (hall + t), e * (cross[1] + s));
            let ways: Vec<Way> = quarter
                .iter()
                .flat_map(|c| mains.map(|y| [c - 0.55 * k, c + 0.55 * k, y, y + 2.4 * k]))
                .collect();
            Wall {
                plan: &plan,
                long,
                t: [0.0, thin],
                y0: deep,
                top: &level(attic - FLAG),
                ways: &ways,
                bend: 1,
                stuff: Stuff::Brick,
                coat: [true; 2],
                ends: [false; 2],
                size: 1.25 * k,
            }
            .lay(w);
            // rooms on three floors
            for (i, y) in [y0, upper, attic].into_iter().enumerate() {
                storey(w, i);
                let finish = if i == 2 { Stuff::Paving } else { Stuff::Marble };
                for z in [[cross[1], mid - thin * 0.5], [mid + thin * 0.5, iz]] {
                    let (a, b) = (v2(f * (hall + thin), e * z[0]), v2(f * ix, e * z[1]));
                    room(w, a.min(b), a.max(b), y, k, finish);
                }
                if f > 0.0 {
                    let (a, b) = (v2(-hall, e * cross[1]), v2(hall, e * iz));
                    room(w, a.min(b), a.max(b), y, k, finish);
                }
            }
            storey(w, 0);
        }
        // attic wall behind the frieze of the long sides
        let plan = |s: f64, t: f64| v2(e * (ix + t), s - iz);
        Wall {
            plan: &plan,
            long: 2.0 * iz,
            t: [0.0, s.beam - ix],
            y0: s.head,
            top: &|q| roof(q) - rafter,
            ways: &[],
            bend: 1,
            stuff: Stuff::Brick,
            coat: [true, false],
            ends: [false; 2],
            size: 1.25 * k,
        }
        .lay(w);
    }

    // ---- rotunda ----
    storey(w, 1);
    let order = Order::Corinthian;
    let spec = ColumnSpec {
        height: Some(col),
        ..ColumnSpec::new(order, dia, Stuff::Marble)
    };
    let neck = dia * 0.5 * order.canon().top;
    let shafts = column_shapes(&mut w.m, &spec);
    let flats = pilaster_shapes(&mut w.m, &spec, dia * 0.92, 0.12 * k);
    let top = y0 + col;
    let step = 14f64.to_radians();
    let at = |a: f64, r: f64, y: f64| {
        let q = polar(a, r);
        v3(q.x, y, q.y)
    };
    let mut axes = Vec::new();
    for q in 0..4 {
        let a = FRAC_PI_2 * f64::from(q);
        for i in 0..4 {
            let a = a + step * (f64::from(i) - 1.5);
            axes.push(a);
            w.m.tint = 4.0;
            w.column(&shafts, at(a, axis, y0), a);
        }
        for e in [-1.0, 1.0] {
            let a = a + e * (edge + dia * 0.52 / front);
            w.light(|w| {
                crate::classical_column::stand_column(
                    &mut w.m,
                    &flats,
                    at(a, front, y0),
                    a + std::f64::consts::PI,
                    DVec3::ONE,
                );
            });
        }
        w.m.tint = 0.0;
        // the wall on the diagonal: a door below, a grille above
        let wide = (FRAC_PI_2 - 2.0 * edge) * axis;
        let c = wide * 0.5;
        let plan = turn(a + edge);
        let ways = [
            [c - 0.5 * k, c + 0.5 * k, y0, y0 + 2.3 * k],
            [c - 0.5 * k, c + 0.5 * k, upper + 0.2 * k, upper + 2.4 * k],
        ];
        Wall {
            plan: &plan,
            long: wide,
            t: [front, back],
            y0,
            top: &level(top),
            ways: &ways,
            bend: 3,
            stuff: Stuff::Brick,
            coat: [true; 2],
            ends: [true; 2],
            size: 1.1 * k,
        }
        .lay(w);
        w.light(|w| {
            let door =
                |x0: f64, x1: f64, y0: f64, y1: f64, z: [f64; 2], stuff: Stuff, w: &mut Works| {
                    panel(
                        w,
                        &plan,
                        [c + x0 * k, c + x1 * k],
                        [front + z[0] * k, front + z[1] * k],
                        y0,
                        &level(y1),
                        1,
                        stuff,
                    );
                };
            door(
                -0.5,
                0.0,
                y0,
                y0 + 2.3 * k,
                [0.10, 0.16],
                Stuff::PaintedWood,
                w,
            );
            door(
                0.0,
                0.5,
                y0,
                y0 + 2.3 * k,
                [0.10, 0.16],
                Stuff::PaintedWood,
                w,
            );
            // frames
            for (y, h) in [(y0, 2.3 * k), (upper + 0.2 * k, 2.2 * k)] {
                door(-0.66, -0.5, y, y + h, [-0.06, 0.05], Stuff::Marble, w);
                door(0.5, 0.66, y, y + h, [-0.06, 0.05], Stuff::Marble, w);
                door(
                    -0.70,
                    0.70,
                    y + h,
                    y + h + 0.2 * k,
                    [-0.08, 0.05],
                    Stuff::Marble,
                    w,
                );
            }
            for i in 0..=8 {
                let x = -0.48 + 0.12 * f64::from(i);
                door(
                    x - 0.012,
                    x + 0.012,
                    upper + 0.2 * k,
                    upper + 2.4 * k,
                    [0.12, 0.145],
                    Stuff::Bronze,
                    w,
                );
            }
            for y in [0.35, 0.9, 1.5, 2.1] {
                door(
                    -0.5,
                    0.5,
                    upper + (0.2 + y - 0.02) * k,
                    upper + (0.2 + y + 0.02) * k,
                    [0.125, 0.14],
                    Stuff::Bronze,
                    w,
                );
            }
        });
    }
    // entablature all round, its outside looking into the room
    let pts = 180;
    let run = Run::new(
        (0..pts)
            .map(|i| at(-TAU * f64::from(i) / f64::from(pts), axis, top))
            .collect(),
        true,
    );
    let mut bearings: Vec<f64> = axes
        .iter()
        .map(|a| (-a / TAU).rem_euclid(1.0) * run.length())
        .collect();
    bearings.sort_by(f64::total_cmp);
    let e = EntablatureSpec {
        order,
        diameter: dia,
        tall: 1.0,
        face: neck,
        back: back - axis,
        stone: step * axis,
        bearings,
        triglyphs: Vec::new(),
        crown: false,
        stuff: Stuff::Marble,
    };
    w.m.tint = 4.0;
    entablature(&mut w.m, &run, &e);
    w.m.tint = 0.0;
    let ring_top = top + e.height();

    // balconies and the vaults over them
    for q in 0..4 {
        let (sa, ca) = (FRAC_PI_2 * f64::from(q)).sin_cos();
        let world = |x: f64, z: f64| v2(x * ca + z * sa, z * ca - x * sa);
        let arc = |x: f64, r: f64| (r * r - x * x).max(0.0).sqrt();
        let hb = side[0];
        let deep_at = |x: f64, v: f64, r: f64| {
            let z = arc(x, r);
            world(x, z + (ix - z) * v)
        };
        // floor of the recess on the main floor, over the cellar
        for i in 0..8 {
            let x = |i: i32| -hb + 2.0 * hb * f64::from(i) / 8.0;
            let low = |s: f64, t: f64| deep_at(s, t, ring[1]);
            panel(
                w,
                &low,
                [x(i), x(i + 1)],
                [0.0, 1.0],
                y0 - 0.25 * k,
                &level(y0),
                3,
                Stuff::Marble,
            );
            // balcony floor, from behind the columns
            let r = axis + dia * 0.5;
            let bal = |s: f64, t: f64| deep_at(s, t, r);
            panel(
                w,
                &bal,
                [x(i), x(i + 1)],
                [0.0, 1.0],
                upper - 0.14 * k,
                &level(upper),
                3,
                Stuff::Marble,
            );
        }
        // iron beams from column to column under its edge
        let r = axis + dia * 0.5 - 0.02 * k;
        let a0 = FRAC_PI_2 * f64::from(q);
        for i in -2..3 {
            let a = [
                a0 + step * (f64::from(i) - 0.5),
                a0 + step * (f64::from(i) + 0.5),
            ];
            let a = a.map(|a| a.clamp(a0 - edge, a0 + edge));
            w.m.once(
                bar(
                    Rolled::Joist(0.10 * k, 0.24 * k, 0.018 * k),
                    at(a[0], r, upper - 0.26 * k),
                    at(a[1], r, upper - 0.26 * k),
                    DVec3::Y,
                ),
                Stuff::CastIron,
            );
        }
        let line: Vec<DVec3> = (0..=24)
            .map(|i| {
                at(
                    a0 + (edge - 0.01) * (f64::from(i) / 12.0 - 1.0),
                    axis + dia * 0.5 + 0.06 * k,
                    upper,
                )
            })
            .collect();
        for part in 0..4 {
            railing(
                &mut w.m,
                &line[part * 6..=part * 6 + 6],
                1.0 * k,
                Stuff::Gilt,
            );
        }
        // barrel along the balcony, from the back of the entablature to the outer wall
        let foot = top + 0.1 * k;
        let (rise, thick) = (0.75 * k, 0.24 * k);
        let soffit = |u: f64, v: f64, d: f64| {
            let x = -hb + 2.0 * hb * v;
            let z = arc(x, back);
            let half = (ix - z) * 0.5;
            let b = FRAC_PI_2 * (2.0 * u - 1.0);
            // the back is flat enough to stay between beam and wall
            let p = world(x, z + half + half * b.sin());
            v3(p.x, foot + rise * b.cos() + d, p.y)
        };
        vault(w, &soffit, [3, 8], thick, attic - FLAG, false);
        w.light(|w| {
            for i in 0..8 {
                let x = |i: i32| -hb + 2.0 * hb * f64::from(i) / 8.0;
                let up = |s: f64, t: f64| deep_at(s, t, back);
                panel(
                    w,
                    &up,
                    [x(i), x(i + 1)],
                    [0.0, 1.0],
                    attic - FLAG,
                    &level(attic),
                    3,
                    Stuff::Paving,
                );
            }
        });
        // walls at both ends of the recess, from the ring to the corner of the building
        for e in [-1.0, 1.0] {
            let plan = |s: f64, t: f64| {
                let x = side[0] + t;
                let z = arc(x, back);
                world(e * x, z + (ix - z) * s / 3.0)
            };
            let low = |s: f64, t: f64| {
                let x = side[0] + t;
                let z = arc(x, ring[1]);
                world(e * x, z + (ix - z) * s / 3.0)
            };
            let t = [0.0, side[1] - side[0]];
            Wall {
                plan: &low,
                long: 3.0,
                t,
                y0: deep,
                top: &level(y0),
                ways: &[],
                bend: 1,
                stuff: Stuff::Brick,
                coat: [true; 2],
                ends: [false; 2],
                size: 1.0,
            }
            .lay(w);
            // from the balcony to the stairs
            Wall {
                plan: &plan,
                long: 3.0,
                t,
                y0,
                top: &level(attic),
                ways: &[[1.0, 2.0, upper, upper + 2.1 * k]],
                bend: 1,
                stuff: Stuff::Brick,
                coat: [true; 2],
                ends: [false; 2],
                size: 1.0,
            }
            .lay(w);
        }
    }

    // corners behind the diagonal walls: two hold round stairs, two are closets
    let c = (ix + side[1]) * 0.5 * v2(1.0, 1.0);
    let c = c.max(v2(1.0, 1.0) * ((back + 2.25 * k) * FRAC_PI_4.cos()));
    for (q, e) in [v2(1.0, 1.0), v2(1.0, -1.0), v2(-1.0, -1.0), v2(-1.0, 1.0)]
        .into_iter()
        .enumerate()
    {
        let mid = c * e;
        if q % 2 == 0 {
            let r = (ix - c.x - 0.03).min(2.2 * k);
            let rise = (upper - y0) / 29.0;
            let per = 13.966f64.to_radians();
            // the step level with the main floor lies before the door of the rotunda
            let door = (-mid.x).atan2(-mid.y);
            let first = -((y0 - cellar) / rise).floor() as i32;
            let last = ((attic - y0) / rise).ceil() as i32;
            for i in first..=last {
                let y = (y0 + rise * f64::from(i)).min(attic);
                let a = door + per * f64::from(i);
                let mut p = vec![v2(0.0, 0.0)];
                p.extend((0..=5).map(|j| polar(a + per * (f64::from(j) / 5.0 * 1.3 - 0.65), r)));
                let low: Vec<DVec3> = p
                    .iter()
                    .map(|q| v3(mid.x + q.x, y - rise, mid.y + q.y))
                    .collect();
                let high: Vec<DVec3> = low.iter().map(|q| v3(q.x, y, q.z)).collect();
                w.m.storey = if y < y0 {
                    0
                } else if y < upper {
                    1
                } else {
                    2
                };
                w.m.once(solid(&low, &high), Stuff::Granite);
            }
            // the post it turns round stands on its own footing
            let n = 13;
            let (lo, hi) = (deep, attic + 1.0 * k);
            for i in 0..n {
                let y = |i: usize| lo + (hi - lo) * i as f64 / n as f64;
                let m = lathe(
                    &[
                        v2(0.0, y(i)),
                        v2(0.16 * k, y(i)),
                        v2(0.16 * k, y(i + 1)),
                        v2(0.0, y(i + 1)),
                    ],
                    v3(mid.x, 0.0, mid.y),
                    16,
                );
                w.m.once(m, Stuff::Granite);
            }
        } else {
            for (i, y) in [y0, upper, attic].into_iter().enumerate() {
                w.m.storey = i as u16;
                let r = if i == 0 { ring[1] } else { back };
                let d = r * FRAC_PI_4.cos();
                let z = (r * r - side[1] * side[1]).sqrt();
                for swap in [false, true] {
                    let q = [v2(side[1], z), v2(side[1], ix), v2(d, d), v2(ix, ix)]
                        .map(|q| if swap { v2(q.y, q.x) } else { q } * e);
                    let plan = |s: f64, t: f64| q[0].lerp(q[1], s).lerp(q[2].lerp(q[3], s), t);
                    for a in 0..2 {
                        let s = [0.5 * f64::from(a), 0.5 * f64::from(a + 1)];
                        panel(
                            w,
                            &plan,
                            s,
                            [0.0, 1.0],
                            y - 0.2 * k,
                            &level(y),
                            1,
                            Stuff::Granite,
                        );
                    }
                }
            }
        }
    }

    // ---- dome and skylight ----
    storey(w, 2);
    let (eye, foot) = (2.0 * k, front - 0.05 * k);
    let crown = (roof(v2(eye + 0.6 * k, 0.0)) - rafter - purlin - 0.55 * k).min(ring_top + 5.0 * k);
    let rise = (crown - ring_top).max(1.5 * k);
    // sphere through the foot and the edge of the eye
    let r = {
        // foot² + (r - h)² = r², eye² + (r - h + rise)² = r²
        let low = (foot * foot - eye * eye - rise * rise) / (2.0 * rise);
        (foot * foot + low * low).sqrt()
    };
    let low = (r * r - foot * foot).max(0.0).sqrt();
    let centre = v3(0.0, ring_top - low, 0.0);
    let (a0, a1) = ((foot / r).acos(), (eye / r).acos());
    let shell = 0.12 * k;
    let thick = [0.48 * k, 0.36 * k];
    let rings = 6;
    dome(
        &mut w.m,
        centre,
        &DomeSpec {
            radius: r + shell,
            rings: (0..=rings)
                .map(|i| a0 + (a1 - a0) * f64::from(i) / f64::from(rings))
                .collect(),
            around: 40,
            coffers: vec![],
            thick,
            stuff: Stuff::Brick,
        },
    );
    w.light(|w| {
        // plaster with long panels that taper to the ring
        let n = 32;
        let coffer = Coffer {
            steps: 2,
            rib: 0.14,
            deep: 0.07 * k,
            lean: 0.0,
        };
        for (v, c) in [
            ([0.0, 0.10], None),
            ([0.10, 0.80], Some(coffer)),
            ([0.80, 1.0], None),
        ] {
            for i in 0..n {
                let at = |u: f64, v: f64, d: f64| {
                    let e = a0 + (a1 - a0) * v;
                    let q = polar(u * TAU, e.cos() * (r + d));
                    centre + v3(q.x, e.sin() * (r + d), q.y)
                };
                let u = [f64::from(i) / f64::from(n), f64::from(i + 1) / f64::from(n)];
                w.m.once(
                    vault_panel(&at, u, v, shell - 0.002, c, 5, 0.002),
                    Stuff::Plaster,
                );
            }
        }
        // roses round the ring
        for i in 0..n {
            let e = a0 + (a1 - a0) * 0.90;
            let a = TAU * (f64::from(i) + 0.5) / f64::from(n);
            let q = polar(a, e.cos() * r);
            let p = centre + v3(q.x, e.sin() * r, q.y);
            let rose = rose(0.17 * k);
            let s = w.m.shape(rose, Stuff::Gilt);
            let look = (centre - p).normalize();
            w.m.place(
                s,
                p,
                bevy_math::DMat3::from_quat(bevy_math::DQuat::from_rotation_arc(DVec3::Z, look)),
                DVec3::ONE,
            );
        }
    });
    // curb of the skylight up through the roof
    let curb = [eye, eye + 0.38 * k];
    let ridge = roof(DVec2::ZERO) + 0.55 * k;
    let plan = |s: f64, t: f64| polar(s / eye, t);
    let foot_y = crown + 0.10 * k;
    Wall {
        plan: &plan,
        long: TAU * eye,
        t: curb,
        y0: foot_y,
        top: &level(ridge),
        ways: &[],
        bend: 3,
        stuff: Stuff::Brick,
        coat: [true, false],
        ends: [false; 2],
        size: 1.0 * k,
    }
    .lay(w);
    let glass = 16;
    let apex = ridge + 1.0 * k;
    w.light(|w| {
        w.m.once(
            lathe(
                &[
                    v2(0.0, apex - 0.05 * k),
                    v2(0.30 * k, apex - 0.05 * k),
                    v2(0.26 * k, apex + 0.10 * k),
                    v2(0.0, apex + 0.28 * k),
                ],
                DVec3::ZERO,
                24,
            ),
            Stuff::CastIron,
        );
        for i in 0..glass {
            let a = TAU / f64::from(glass) * f64::from(i);
            let b = a + TAU / f64::from(glass);
            let r = eye + 0.2 * k;
            w.m.once(
                bar(
                    Rolled::Tee(0.05 * k, 0.07 * k, 0.012 * k),
                    at(a, r, ridge + 0.07 * k),
                    at(a, 0.24 * k, apex),
                    DVec3::Y,
                ),
                Stuff::CastIron,
            );
            let q = [
                at(a, r, ridge + 0.075 * k),
                at(b, r, ridge + 0.075 * k),
                at(b, 0.24 * k, apex + 0.005),
                at(a, 0.24 * k, apex + 0.005),
            ];
            w.m.once(solid(&q, &q.map(|q| q + DVec3::Y * 0.008)), Stuff::Glass);
        }
        // lead over the joint between curb and tiles
        let around = |s: f64, t: f64| polar(s / eye, t);
        for i in 0..12 {
            let l = TAU * eye / 12.0;
            let s = [l * f64::from(i), l * f64::from(i + 1)];
            let p = |t: f64, j: usize| around(s[0] + l * j as f64 / 4.0, t);
            let mut o: Vec<DVec2> = (0..=4).map(|j| p(curb[1], j)).collect();
            o.extend((0..=4).rev().map(|j| p(curb[1] + 0.95 * k, j)));
            let low: Vec<DVec3> = o
                .iter()
                .map(|q| v3(q.x, roof(*q) + 0.16 * k, q.y))
                .collect();
            let high: Vec<DVec3> = low.iter().map(|q| *q + DVec3::Y * 0.004).collect();
            w.m.once(solid(&low, &high), Stuff::Lead);
        }
    });

    // ---- roof ----
    let line = ix * 0.5;
    let joist = Rolled::Joist(0.16 * k, purlin, 0.028 * k);
    let on_dome = |r0: f64| centre.y + ((r + shell + thick[1]).powi(2) - r0 * r0).max(0.0).sqrt();
    let stand = |w: &mut Works, x: f64, z: f64, from: f64, stuff: Stuff| {
        let to = roof(v2(x, z)) - rafter - purlin;
        let h = if stuff == Stuff::Brick {
            0.29 * k
        } else {
            0.07 * k
        };
        let n = ((to - from) / (1.4 * k)).round().max(1.0);
        for i in 0..n as usize {
            let y = |i: usize| from + (to - from) * i as f64 / n;
            if stuff == Stuff::Brick {
                w.m.block(
                    v3(x - h, y(i), z - h),
                    v3(x + h, y(i + 1), z + h),
                    0.0,
                    stuff,
                );
            } else {
                w.m.once(
                    lathe(
                        &[
                            v2(0.0, y(i)),
                            v2(h, y(i)),
                            v2(h, y(i + 1)),
                            v2(0.0, y(i + 1)),
                        ],
                        v3(x, 0.0, z),
                        12,
                    ),
                    stuff,
                );
            }
        }
    };
    let over = (back - 0.33 * k).min(back);
    let reach = (over * over - line * line).sqrt();
    let (cm, end) = ((cross[0] + cross[1]) * 0.5, iz + s.wall * 0.4);
    for e in [-1.0, 1.0] {
        for f in [-1.0, 1.0] {
            stand(w, f * line, e * reach, ring_top, Stuff::Brick);
        }
        stand(w, 0.0, e * over, ring_top, Stuff::Brick);
        stand(w, e * line, 0.0, on_dome(line) - 0.12 * k, Stuff::CastIron);
        stand(w, 0.0, e * line, on_dome(line) - 0.12 * k, Stuff::CastIron);
    }
    let mut beam = |x: f64, nodes: &[f64]| {
        for n in nodes.windows(2) {
            let y = roof(v2(x.abs() + if x == 0.0 { 0.04 * k } else { 0.0 }, 0.0))
                - rafter
                - purlin * 0.5;
            w.m.once(
                bar(joist, v3(x, y, n[0]), v3(x, y, n[1]), DVec3::Y),
                Stuff::CastIron,
            );
        }
    };
    for x in [-line, line] {
        beam(
            x,
            &[
                -s.gable, -end, -mid, -cm, -reach, 0.0, reach, cm, mid, end, s.gable,
            ],
        );
    }
    beam(
        0.0,
        &[-s.gable, -end, -mid, -cm, -over, -line, -curb[0] - 0.15 * k],
    );
    beam(
        0.0,
        &[curb[0] + 0.15 * k, line, over, cm, mid, end, s.gable],
    );
    // one rafter under every joint between the marble tiles
    let n = (2.0 * s.tiles / s.tile).round().max(1.0);
    let tee = Rolled::Tee(0.10 * k, rafter, 0.016 * k);
    for i in 0..=n as usize {
        let z = (-s.tiles + 2.0 * s.tiles * i as f64 / n).clamp(-s.tiles + 0.06, s.tiles - 0.06);
        let stop = (curb[1] * curb[1] - z * z).max(0.0).sqrt();
        for e in [-1.0, 1.0] {
            let p = |x: f64| v3(e * x, roof(v2(x, 0.0)), z);
            // over the porches the outer beam carries the end, elsewhere the attic wall
            for q in [[s.half - 0.25 * k, line], [line, stop.max(0.0)]] {
                w.m.once(
                    bar(tee, p(q[0]), p(q[1]), v3(e * s.pitch, 1.0, 0.0).normalize()),
                    Stuff::CastIron,
                );
            }
        }
    }
    w.m.storey = 0;
}

/// Flower of eight petals about +Z, `r` wide each way.
fn rose(r: f64) -> PieceMesh {
    let o: Vec<DVec2> = (0..48)
        .map(|i| {
            let a = TAU * f64::from(i) / 48.0;
            DVec2::from_angle(a) * r * (0.84 + 0.16 * (a * 8.0).cos())
        })
        .collect();
    let mut m = plate(&o, 0.0, r * 0.22, r * 0.08);
    let ring: Vec<DVec3> = (0..=24)
        .map(|i| (DVec2::from_angle(TAU * f64::from(i) / 24.0) * r * 0.42).extend(r * 0.24))
        .collect();
    join(&mut m, &tube(&ring, r * 0.10, 8));
    m
}
