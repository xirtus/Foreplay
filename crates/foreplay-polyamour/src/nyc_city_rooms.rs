// SPDX-License-Identifier: MPL-2.0
//! What stands inside New York's City Hall (`foreplay-polyamour::nyc_city_rooms`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Everything that carries [`crate::nyc_city_hall`] behind its limestone: footings and a basement
//! under brick vaults, brick walls behind the stone, a corridor along the building with rooms on
//! both sides, the rotunda with its curved stairs, floors on timber beams, roof trusses, and the
//! steel and timber that hold the cupola.
//!
//! Published (NYC Public Design Commission, Landmarks Preservation Commission): a marble stair
//! cantilevered from the wall circles the rotunda from the lobby to the second floor, where ten
//! Corinthian columns carry a coffered dome with an oculus (1912, Atterbury); the Governor's Room
//! lies behind the middle windows of the second floor; trusses hold up the roof.
//!
//! Our own guesses, as no plan with sizes was at hand: the width of the rotunda, where the walls
//! between the rooms stand, the spans and sizes of beams, vaults and trusses, and the frame under
//! the cupola. Left out: the high Council Chamber in the east wing, which has ordinary rooms here,
//! and all furnishing.

use crate::building_model::Stuff;
use crate::building_trim::lathe;
use crate::classical::Order;
use crate::classical_column::{ColumnSpec, column_shapes};
use crate::classical_run::{EntablatureSpec, Run, entablature};
use crate::classical_wall::railing;
use crate::iron_glass::{Rolled, bar};
use crate::nyc_city_hall::CityHallSpec;
use crate::nyc_facade::Works;
use crate::nyc_masonry::{v2, v3};
use crate::nyc_structure::{Wall, Way, beam, panel, room, solid, timber_floor, truss_roof, vault};
use crate::roman_arch::{Coffer, DomeSpec, dome, vault_panel};
use bevy_math::{DVec2, DVec3};
use std::f64::consts::TAU;

/// Depth of the limestone, and of the brick behind it, from the wall face.
pub(crate) const STONE: f64 = 0.522;
pub(crate) const BRICK: f64 = 0.95;

/// Levels of the building.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Levels {
    pub deep: f64,
    pub cellar: f64,
    pub first: f64,
    pub second: f64,
    /// Where the roof trusses stand.
    pub eaves: f64,
    pub rise: f64,
}

impl Levels {
    pub fn of(s: &CityHallSpec) -> Self {
        let k = s.second / 14.6;
        Self {
            deep: -2.4 * k,
            cellar: -0.9 * k,
            first: s.base,
            second: s.first,
            eaves: s.second - 0.45 * k,
            rise: 0.75 * k,
        }
    }
}

/// Fills City Hall with what holds it up. The brick behind the outer walls is laid with them.
pub(crate) fn rooms(w: &mut Works, s: &CityHallSpec) {
    let k = s.second / 14.6;
    let l = Levels::of(s);
    let (hw, hd) = (s.width * 0.5, s.depth * 0.5);
    let (zf, xi, xm) = (hd - s.forward, hw - s.wing, s.middle * 0.5);
    let zm = zf + s.step;
    let (stone, brick) = (STONE * k, BRICK * k);
    let floors = [l.cellar, l.first, l.second];
    let level = |y: f64| move |_: DVec2| y;
    // the wall that goes on from the inner side of a wing through the building
    let xw = xi + (stone + brick) * 0.5;
    let half = (brick - stone) * 0.5;
    // corridor along the building, middle partitions, middle of a wing
    let (north, south) = (zf - 10.5 * k, zf - 7.65 * k);
    let (thick, thin) = (0.30 * k, 0.20 * k);
    let attic_x = xm - 0.80 * k;
    let xl = xi + brick + 4.4 * k;
    let xr = 6.6 * k;
    let xc = (xr + xi) * 0.5;

    // ---- walls ----
    // ways are given by their middle and half width, for all floors or the upper ones
    let run = |w: &mut Works, a: DVec2, b: DVec2, half: f64, top: f64, doors: &[(f64, f64)]| {
        let (d, long) = ((b - a).normalize(), a.distance(b));
        let plan = move |s: f64, t: f64| a + d * s + v2(-d.y, d.x) * t;
        let mut ways: Vec<Way> = Vec::new();
        for &(at, wide) in doors {
            let at = at - if d.x.abs() > 0.5 { a.x } else { a.y };
            if at > wide + 0.2 && at < long - wide - 0.2 {
                for (i, y) in floors.into_iter().enumerate() {
                    let high = if wide > 1.0 * k { 3.0 } else { 2.35 } * k;
                    ways.push([
                        at - wide,
                        at + wide,
                        y,
                        y + if i == 0 { high.min(2.3 * k) } else { high },
                    ]);
                }
            }
        }
        Wall {
            plan: &plan,
            long,
            t: [-half, half],
            y0: l.deep,
            top: &level(top),
            ways: &ways,
            bend: 1,
            stuff: Stuff::Brick,
            coat: [true; 2],
            ends: [false; 2],
            size: 1.25 * k,
        }
        .lay(w);
    };
    let door = 0.55 * k;
    let mid = (north + south) * 0.5;
    let (z0, z1) = (-hd + brick, hd - brick);
    let zr = (z0 + north) * 0.5;
    for e in [-1.0, 1.0] {
        run(
            w,
            v2(e * xw, z0),
            v2(e * xw, zf - stone),
            half,
            l.eaves,
            &[(mid, 0.8 * k), (z0 + 3.0 * k, door)],
        );
        // wings: a wall along the middle, two across
        run(
            w,
            v2(e * xl, z0),
            v2(e * xl, z1),
            thin,
            l.eaves,
            &[(-11.0 * k, door), (mid, 0.8 * k), (10.5 * k, door)],
        );
        for z in [-6.0 * k, 4.0 * k] {
            for x in [[xi + brick, xl - thin], [xl + thin, hw - brick]] {
                let (a, b) = ((e * x[0]).min(e * x[1]), (e * x[0]).max(e * x[1]));
                run(
                    w,
                    v2(a, z),
                    v2(b, z),
                    thin,
                    l.eaves,
                    &[((a + b) * 0.5, door)],
                );
            }
        }
        // between corridor and front, and between the front rooms
        run(
            w,
            v2(e * (attic_x + 0.275 * k), south + thick),
            v2(e * (attic_x + 0.275 * k), zm - brick),
            0.275 * k,
            s.second,
            &[(south + 2.2 * k, door)],
        );
        run(
            w,
            v2(e * 4.6 * k, south + thick),
            v2(e * 4.6 * k, zm - brick),
            thin,
            s.attic - 0.55 * k,
            &[(south + 2.2 * k, door)],
        );
        run(
            w,
            v2(e * 15.6 * k, south + thick),
            v2(e * 15.6 * k, zf - brick),
            thin,
            l.eaves,
            &[(south + 2.2 * k, door)],
        );
        // rooms at the back
        run(
            w,
            v2(e * xr, z0),
            v2(e * xr, north - thick),
            thick,
            l.eaves + 0.3 * k,
            &[(zr + 2.0 * k, door)],
        );
        run(
            w,
            v2(e * xc, z0),
            v2(e * xc, north - thick),
            thin,
            l.eaves,
            &[(north - 2.2 * k, door), (z0 + 2.2 * k, door)],
        );
        for x in [[xr + thick, xc - thin], [xc + thin, xw - half]] {
            let (a, b) = ((e * x[0]).min(e * x[1]), (e * x[0]).max(e * x[1]));
            run(
                w,
                v2(a, zr),
                v2(b, zr),
                thin,
                l.eaves,
                &[((a + b) * 0.5, door)],
            );
        }
    }
    let ways = [
        (0.0, 1.2 * k),
        (-10.5 * k, door),
        (10.5 * k, door),
        (-17.5 * k, door),
        (17.5 * k, door),
    ];
    let ends = xw - half;
    run(
        w,
        v2(-ends, north),
        v2(ends, north),
        thick,
        l.eaves + 0.3 * k,
        &ways,
    );
    let ways = [
        (0.0, 1.2 * k),
        (-6.8 * k, door),
        (6.8 * k, door),
        (-12.4 * k, door),
        (12.4 * k, door),
        (-18.4 * k, door),
        (18.4 * k, door),
    ];
    run(w, v2(-ends, south), v2(ends, south), thick, l.eaves, &ways);

    // ---- floors ----
    w.light(|w| {
        w.slabs(
            v2(-hw + brick, z0),
            v2(hw - brick, zf - brick),
            [l.cellar - 0.12, l.cellar],
            1.6 * k,
            Stuff::Paving,
        )
    });
    // a room on both sides of the middle: brick vault below, timber above, plaster under the roof
    let both = |w: &mut Works, x: [f64; 2], z: [f64; 2], roof: Option<f64>, hard: bool| {
        for e in [-1.0, 1.0] {
            let (lo, hi) = (
                v2((e * x[0]).min(e * x[1]), z[0]),
                v2((e * x[0]).max(e * x[1]), z[1]),
            );
            room(
                w,
                lo,
                hi,
                l.first,
                k,
                if hard { Stuff::Marble } else { Stuff::Timber },
            );
            timber_floor(w, lo, hi, l.second, k, true);
            match roof {
                Some(y) => timber_floor(w, lo, hi, y, k, true),
                None => timber_floor(w, lo, hi, l.eaves - 0.01, k, false),
            }
        }
    };
    for x in [[xi + brick, xl - thin], [xl + thin, hw - brick]] {
        for z in [
            [z0, -6.0 * k - thin],
            [-6.0 * k + thin, 4.0 * k - thin],
            [4.0 * k + thin, z1],
        ] {
            both(w, x, z, None, false);
        }
    }
    for x in [[xr + thick, xc - thin], [xc + thin, ends]] {
        both(w, x, [z0, zr - thin], None, false);
        both(w, x, [zr + thin, north - thick], None, false);
    }
    let front = [south + thick, zf - brick];
    both(w, [attic_x + 0.55 * k, 15.6 * k - thin], front, None, false);
    both(w, [15.6 * k + thin, ends], front, None, false);
    let deep = [south + thick, zm - brick];
    both(w, [4.6 * k + thin, attic_x], deep, Some(s.second), true);
    // one room in the middle of each floor, and the corridor in lengths
    let whole = |w: &mut Works, x: [f64; 2], z: [f64; 2], y: [f64; 3], boards: bool| {
        let (lo, hi) = (v2(x[0], z[0]), v2(x[1], z[1]));
        room(w, lo, hi, y[0], k, Stuff::Marble);
        timber_floor(w, lo, hi, y[1], k, true);
        timber_floor(w, lo, hi, y[2], k, boards);
    };
    whole(
        w,
        [-4.6 * k + thin, 4.6 * k - thin],
        deep,
        [l.first, l.second, s.second],
        true,
    );
    let z = [north + thick, south - thick];
    whole(
        w,
        [-attic_x, attic_x],
        z,
        [l.first, l.second, s.second],
        true,
    );
    for e in [-1.0, 1.0] {
        let x = [(e * attic_x).min(e * ends), (e * attic_x).max(e * ends)];
        whole(w, x, z, [l.first, l.second, l.eaves - 0.01], false);
    }

    rotunda(
        w,
        s,
        &l,
        v3(0.0, 0.0, (z0 + north - thick) * 0.5),
        v2(xr - thick, (north - thick - z0) * 0.5),
        k,
    );

    // ---- roofs ----
    let foot = |x: f64, z: f64| v3(x, l.eaves, z);
    let gable = |w: &mut Works, a: DVec2, b: DVec2| {
        let (d, long) = ((b - a).normalize(), a.distance(b));
        let plan = move |s: f64, t: f64| a + d * s + v2(-d.y, d.x) * t;
        let top = move |q: DVec2| {
            let t = (q - a).dot(d) / long;
            l.eaves + (0.30 * k + l.rise * (1.0 - (2.0 * t - 1.0).abs())) * 0.98
        };
        Wall {
            plan: &plan,
            long,
            t: [-half * 0.7, half * 0.7],
            y0: l.eaves,
            top: &top,
            ways: &[],
            bend: 1,
            stuff: Stuff::Brick,
            coat: [false; 2],
            ends: [false; 2],
            size: 0.98 * k,
        }
        .lay(w);
    };
    let zb = -hd + (stone + brick) * 0.5;
    let xo = hw - (stone + brick) * 0.5;
    for e in [-1.0, 1.0] {
        // the rafters of a wing go from its outer wall to the wall through the building
        truss_roof(
            w,
            foot(e * xw, z0),
            foot(e * xo, z0),
            DVec3::Z * (z1 - z0),
            l.rise,
            k,
        );
        gable(w, v2(e * xw, zb), v2(e * xo, zb));
        gable(w, v2(e * xw, -zb), v2(e * xo, -zb));
        let from = e * (xr + thick);
        truss_roof(
            w,
            foot(from, zb),
            foot(from, north),
            DVec3::X * (e * xw - from),
            l.rise,
            k,
        );
        gable(w, v2(e * xw, zb), v2(e * xw, north));
        let from = e * xm;
        let zf = zf - (stone + brick) * 0.5;
        truss_roof(
            w,
            foot(from, north),
            foot(from, zf),
            DVec3::X * (e * xw - from),
            l.rise,
            k,
        );
        gable(w, v2(e * xw, north), v2(e * xw, zf));
        // stones under the flagstaffs of the wings
        w.m.block(
            v3(e * xo - 0.22, l.eaves, hd - 1.62 * k),
            v3(e * xo + 0.22, s.second, hd - 1.18 * k),
            0.01,
            Stuff::Granite,
        );
    }

    // ---- roof of the attic and the frame under the cupola ----
    let y = s.attic - 0.02 * k;
    let zc = cupola_place(s);
    let (g0, g1) = (zc - 2.0 * k, zc + 2.0 * k);
    let (back, face) = (zf - 11.0 * k + 0.80 * k, zm - 0.80 * k);
    let joist = Rolled::Joist(0.22 * k, 0.46 * k, 0.026 * k);
    for z in [g0, g1] {
        for x in [[-4.6, 0.0], [0.0, 4.6]] {
            w.m.once(
                bar(
                    joist,
                    v3(x[0] * k, y - 0.33 * k, z),
                    v3(x[1] * k, y - 0.33 * k, z),
                    DVec3::Y,
                ),
                Stuff::Steel,
            );
        }
    }
    for z in [[back, g0], [g0, g1], [g1, face]] {
        timber_floor(
            w,
            v2(-4.6 * k + thin, z[0] + 0.03),
            v2(4.6 * k - thin, z[1] - 0.03),
            y,
            k,
            true,
        );
    }
    for e in [-1.0, 1.0] {
        let x = [e * (4.6 * k + thin), e * attic_x];
        let (lo, hi) = (x[0].min(x[1]), x[0].max(x[1]));
        timber_floor(w, v2(lo, back), v2(hi, face), y, k, true);
        // the partitions go on behind the corridor
        let plan = |s: f64, t: f64| v2(e * 4.6 * k + t, back + s);
        Wall {
            plan: &plan,
            long: south + thick - back,
            t: [-thin, thin],
            y0: s.second,
            top: &level(s.attic - 0.55 * k),
            ways: &[[0.9 * k, 2.0 * k, s.second, s.second + 2.2 * k]],
            bend: 1,
            stuff: Stuff::Brick,
            coat: [true; 2],
            ends: [false; 2],
            size: 1.25 * k,
        }
        .lay(w);
    }
    // lead over the boards
    w.light(|w| {
        w.slabs(
            v2(-attic_x, back),
            v2(attic_x, face),
            [y + 0.001, y + 0.004],
            1.8 * k,
            Stuff::Lead,
        )
    });
}

/// Middle of the cupola from front to back.
pub(crate) fn cupola_place(s: &CityHallSpec) -> f64 {
    let k = s.second / 14.6;
    let zf = s.depth * 0.5 - s.forward;
    (zf + s.step + zf - 11.0 * k) * 0.5 + 1.0 * k
}

/// The round hall about `at` in a block of the half size `block`.
fn rotunda(w: &mut Works, s: &CityHallSpec, l: &Levels, at: DVec3, block: DVec2, k: f64) {
    let c = v2(at.x, at.z);
    let polar = |a: f64, r: f64| c + v2(a.sin(), a.cos()) * r;
    let up = |a: f64, r: f64, y: f64| {
        let q = polar(a, r);
        v3(q.x, y, q.y)
    };
    let level = |y: f64| move |_: DVec2| y;
    let (inner, outer) = (4.6 * k, 5.2 * k);
    let axis = (inner + outer) * 0.5;
    let whole = |s: f64, t: f64| polar(s / axis, t);
    let around = TAU * axis;
    // round wall up to the second floor; the way in is on the side of the corridor
    let mut ways: Vec<Way> = Vec::new();
    for (y, half, high) in [(l.cellar, 0.55, 2.2), (l.first, 1.2, 3.0)] {
        ways.push([0.0, half * k, y, y + high * k]);
        ways.push([around - half * k, around, y, y + high * k]);
    }
    Wall {
        plan: &whole,
        long: around,
        t: [inner, outer],
        y0: l.deep,
        top: &level(l.second - 0.20 * k),
        ways: &ways,
        bend: 3,
        stuff: Stuff::Brick,
        coat: [true; 2],
        ends: [false; 2],
        size: 1.2 * k,
    }
    .lay(w);
    // basement: a pier and a ring of vault
    let under = l.first - 0.08 * k;
    let post = 0.55 * k;
    for i in 0..3 {
        let y = |i: usize| l.deep + (under - l.deep) * i as f64 / 3.0;
        w.m.once(
            lathe(
                &[
                    v2(0.0, y(i)),
                    v2(post, y(i)),
                    v2(post, y(i + 1)),
                    v2(0.0, y(i + 1)),
                ],
                at,
                20,
            ),
            Stuff::Granite,
        );
    }
    let (rise, thick) = (0.55 * k, 0.24 * k);
    let span = inner - post;
    let r = (span * span * 0.25 + rise * rise) / (2.0 * rise);
    let half = (span * 0.5 / r).asin();
    let soffit = |u: f64, v: f64, d: f64| {
        let b = half * (2.0 * v - 1.0);
        let t = ((r + d) * b.sin()).clamp(-span * 0.5, span * 0.5) + (inner + post) * 0.5;
        up(u * TAU, t, under - 0.08 * k - thick - r + (r + d) * b.cos())
    };
    vault(w, &soffit, [20, 5], thick, under, true);
    w.m.tint = 4.0;
    w.light(|w| {
        w.m.once(
            lathe(
                &[
                    v2(0.0, under),
                    v2(0.8 * k, under),
                    v2(0.8 * k, l.first),
                    v2(0.0, l.first),
                ],
                at,
                32,
            ),
            Stuff::Marble,
        );
        for i in 0..4 {
            let r = |i: usize| 0.8 * k + (inner - 0.8 * k) * i as f64 / 4.0;
            let n = (TAU * r(i + 1) / (1.2 * k)).round();
            let plan = |s: f64, t: f64| polar(s * TAU / n, t);
            w.m.tint = if i % 2 == 0 { 5.0 } else { 4.0 };
            for j in 0..n as usize {
                panel(
                    w,
                    &plan,
                    [j as f64 + 0.001, j as f64 + 0.999],
                    [r(i) + 0.001, r(i + 1) - 0.001],
                    under,
                    &level(l.first),
                    3,
                    Stuff::Marble,
                );
            }
        }
        w.m.tint = 4.0;
    });
    // the floors round it, out to the square walls
    let square = |a: f64| {
        let d = v2(a.sin(), a.cos());
        (block.x / d.x.abs().max(1e-9)).min(block.y / d.y.abs().max(1e-9))
    };
    let corner = block.x.atan2(block.y);
    let mut turns = vec![0.0, TAU * 0.5];
    turns.extend([
        corner,
        TAU * 0.5 - corner,
        TAU * 0.5 + corner,
        TAU - corner,
        TAU * 0.25,
        TAU * 0.75,
        TAU,
    ]);
    turns.sort_by(f64::total_cmp);
    let ring = |w: &mut Works, inside: f64, y: [f64; 2], stuff: Stuff| {
        for t in turns.windows(2) {
            for i in 0..3 {
                let a = |s: f64| t[0] + (t[1] - t[0]) * s;
                let plan = |s: f64, v: f64| polar(a(s), inside + (square(a(s)) - inside) * v);
                panel(
                    w,
                    &plan,
                    [f64::from(i) / 3.0, f64::from(i + 1) / 3.0],
                    [0.0, 1.0],
                    y[0],
                    &level(y[1]),
                    4,
                    stuff,
                );
            }
        }
    };
    ring(w, outer, [l.first - 0.22 * k, l.first], Stuff::Granite);
    // the marble of the gallery covers the wall and stands out a little over the hall
    ring(
        w,
        inner - 0.05 * k,
        [l.second - 0.20 * k, l.second],
        Stuff::Marble,
    );

    // ---- stairs ----
    let steps = ((l.second - l.first) / (0.163 * k)).round().max(12.0) as usize;
    let rise = (l.second - l.first) / steps as f64;
    let low = steps * 13 / 35;
    let (tread, wide) = (0.30 * k, 1.0 * k);
    let first = at.z + 2.1 * k;
    let landing = l.first + rise * low as f64;
    for i in 0..low - 1 {
        let z = first - tread * i as f64;
        let y = l.first + rise * i as f64;
        w.m.block(
            v3(at.x - wide, y, z - tread - 0.05 * k),
            v3(at.x + wide, y + rise, z + 0.02 * k),
            0.012,
            Stuff::Marble,
        );
    }
    let end = first - tread * (low - 1) as f64;
    // walls that carry the straight flight and the landing
    for e in [-1.0, 1.0] {
        let plan = |s: f64, t: f64| v2(at.x + e * (wide - 0.2 * k) + t, first - 0.5 * k - s);
        let slope =
            |q: DVec2| (l.first + (first - q.y) / tread * rise - rise).min(landing - 0.18 * k);
        let long = first - 0.5 * k - (at.z - inner + 0.12 * k);
        Wall {
            plan: &plan,
            long,
            t: [-0.12 * k, 0.12 * k],
            y0: l.first,
            top: &slope,
            ways: &[],
            bend: 1,
            stuff: Stuff::Brick,
            coat: [true; 2],
            ends: [true, false],
            size: 1.0 * k,
        }
        .lay(w);
    }
    let open = 0.42;
    let half_turn = TAU * 0.5;
    for i in 0..4 {
        let a = |i: f64| half_turn - open + 2.0 * open * i / 4.0;
        let edge = |a: f64, t: f64| {
            // from the last step to the round wall
            let r0 = (at.z - end) / -a.cos();
            polar(a, r0 + (inner - r0) * t)
        };
        let plan = |s: f64, t: f64| edge(a(s), t);
        panel(
            w,
            &plan,
            [f64::from(i), f64::from(i) + 1.0],
            [0.0, 1.0],
            landing - 0.18 * k,
            &level(landing),
            4,
            Stuff::Marble,
        );
    }
    let arms = steps - low;
    let turn = (half_turn - open - 0.62) / arms as f64;
    let well = 2.95 * k;
    for e in [-1.0, 1.0] {
        for i in 0..arms {
            let a = half_turn - open - turn * i as f64;
            let y = landing + rise * i as f64;
            let plan = |s: f64, t: f64| polar(e * (a - turn * s), t);
            let foot = if i == 0 { y - 0.10 * k } else { y - rise * 0.6 };
            panel(
                w,
                &plan,
                [-0.12, 1.0],
                [well, inner],
                foot,
                &level(y + rise),
                2,
                Stuff::Marble,
            );
        }
        let line: Vec<DVec3> = (0..=arms)
            .map(|i| {
                up(
                    e * (half_turn - open - turn * (i as f64 + 0.5).min(arms as f64)),
                    well + 0.08 * k,
                    landing + rise * (i as f64 + 1.0).min(arms as f64),
                )
            })
            .collect();
        for part in line.windows(6).step_by(5) {
            railing(&mut w.m, part, 0.95 * k, Stuff::WroughtIron);
        }
        let line: Vec<DVec3> = [0.0, 0.5, 1.0]
            .iter()
            .map(|t| {
                v3(
                    at.x + e * (wide - 0.08 * k),
                    l.first + rise + (landing - l.first - rise) * t,
                    first + (end - first) * t,
                )
            })
            .collect();
        railing(&mut w.m, &line, 0.95 * k, Stuff::WroughtIron);
        // round the upper floor, open where the stairs arrive
        for (a, b) in [(0.0, 0.52), (0.98, 1.70), (1.70, 2.42), (2.42, half_turn)] {
            let line: Vec<DVec3> = (0..=6)
                .map(|i| {
                    up(
                        e * (a + (b - a) * f64::from(i) / 6.0),
                        inner + 0.06 * k,
                        l.second,
                    )
                })
                .collect();
            railing(&mut w.m, &line, 0.95 * k, Stuff::WroughtIron);
        }
    }

    // ---- columns, dome, skylight ----
    let spec = ColumnSpec {
        height: Some(3.7 * k),
        ..ColumnSpec::new(Order::Corinthian, 0.38 * k, Stuff::Marble)
    };
    let shapes = column_shapes(&mut w.m, &spec);
    let mut bearings = Vec::new();
    let n = 160;
    let top = l.second + shapes.height;
    let run = Run::new(
        (0..n)
            .map(|i| up(-TAU * f64::from(i) / f64::from(n), axis, top))
            .collect(),
        true,
    );
    for i in 0..10 {
        let a = TAU * (f64::from(i) + 0.5) / 10.0;
        w.column(&shapes, up(a, axis, l.second), a);
        bearings.push(run.length() * (f64::from(i) + 0.5) / 10.0);
    }
    let neck = shapes.neck;
    let e = EntablatureSpec {
        order: Order::Corinthian,
        diameter: spec.diameter,
        tall: 0.92,
        face: neck,
        back: 0.30 * k,
        stone: TAU * axis / 10.0,
        bearings,
        triglyphs: Vec::new(),
        crown: false,
        stuff: Stuff::Marble,
    };
    entablature(&mut w.m, &run, &e);
    w.m.tint = 0.0;
    let foot = top + e.height();
    // ceiling of the walk behind the columns
    ring(w, axis + 0.30 * k, [foot - 0.18 * k, foot], Stuff::Concrete);
    let eye = 1.15 * k;
    let base = axis - neck + 0.02 * k;
    let crown = (l.eaves - 0.02 * k).max(foot + 0.8 * k);
    let h = crown - foot;
    let low = (base * base - eye * eye - h * h) / (2.0 * h);
    let r = base.hypot(low);
    let centre = v3(at.x, foot - low, at.z);
    let (a0, a1) = ((base / r).acos(), (eye / r).acos());
    let shell = 0.10 * k;
    dome(
        &mut w.m,
        centre,
        &DomeSpec {
            radius: r + shell,
            rings: (0..=4)
                .map(|i| a0 + (a1 - a0) * f64::from(i) / 4.0)
                .collect(),
            around: 24,
            coffers: vec![],
            thick: [0.24 * k, 0.20 * k],
            stuff: Stuff::Brick,
        },
    );
    w.light(|w| {
        let coffer = Coffer {
            steps: 2,
            rib: 0.13,
            deep: 0.06 * k,
            lean: 0.0,
        };
        for (v, c) in [
            ([0.0, 0.08], None),
            ([0.08, 0.36], Some(coffer)),
            ([0.36, 0.62], Some(coffer)),
            ([0.62, 0.86], Some(coffer)),
            ([0.86, 1.0], None),
        ] {
            for i in 0..20 {
                let soffit = |u: f64, v: f64, d: f64| {
                    let e = a0 + (a1 - a0) * v;
                    let q = v2((u * TAU).sin(), (u * TAU).cos()) * e.cos() * (r + d);
                    centre + v3(q.x, e.sin() * (r + d), q.y)
                };
                w.m.once(
                    vault_panel(
                        &soffit,
                        [f64::from(i) / 20.0, f64::from(i + 1) / 20.0],
                        v,
                        shell - 0.002,
                        c,
                        5,
                        0.002,
                    ),
                    Stuff::Plaster,
                );
            }
        }
    });
    // steel beams on both sides of the eye carry a flat roof over the dome
    let deck = l.eaves + 0.82 * k;
    let (gx, bz) = (1.75 * k, block.y + 0.15 * k);
    for e in [-1.0, 1.0] {
        for z in [[-bz, 0.0], [0.0, bz]] {
            w.m.once(
                bar(
                    Rolled::Joist(0.24 * k, 0.50 * k, 0.028 * k),
                    at + v3(e * gx, deck - 0.30 * k, z[0]),
                    at + v3(e * gx, deck - 0.30 * k, z[1]),
                    DVec3::Y,
                ),
                Stuff::Steel,
            );
        }
    }
    let mut decks = vec![
        ([gx, block.x], [-block.y, block.y]),
        ([-block.x, -gx], [-block.y, block.y]),
    ];
    decks.extend([
        ([-gx, gx], [-block.y, -eye - 0.32 * k]),
        ([-gx, gx], [eye + 0.32 * k, block.y]),
    ]);
    for (x, z) in decks {
        let n = ((x[1] - x[0]).max(z[1] - z[0]) / (0.6 * k)).round();
        let across = z[1] - z[0] > x[1] - x[0] || x[1] - x[0] < 3.6 * k;
        for i in 0..n as usize {
            let t = (i as f64 + 0.5) / n;
            // joists from beam to wall; over the eye from beam to beam
            let z = z[0] + (z[1] - z[0]) * t;
            if across {
                beam(
                    w,
                    at + v3(x[0] - 0.05, deck, z),
                    at + v3(x[1] + 0.05, deck, z),
                    v2(0.10 * k, 0.26 * k),
                    Stuff::Timber,
                );
            }
        }
        w.light(|w| {
            let (lo, hi) = (v2(at.x + x[0], at.z + z[0]), v2(at.x + x[1], at.z + z[1]));
            w.slabs(lo, hi, [deck, deck + 0.03], 1.5 * k, Stuff::Timber);
            w.slabs(lo, hi, [deck + 0.031, deck + 0.034], 1.5 * k, Stuff::Lead);
        });
    }
    // walls of the block up to that deck
    for (long, plan) in [
        (
            2.0 * block.x + 0.4 * k,
            &(|e: f64, s: f64, t: f64| c + v2(s - block.x - 0.2 * k, e * (block.y + 0.02 * k + t)))
                as &dyn Fn(f64, f64, f64) -> DVec2,
        ),
        (2.0 * block.y, &|e: f64, s: f64, t: f64| {
            c + v2(e * (block.x + 0.02 * k + t), s - block.y)
        }),
    ] {
        for e in [-1.0, 1.0] {
            let plan = |s: f64, t: f64| plan(e, s, t);
            Wall {
                plan: &plan,
                long,
                t: [0.0, 0.25 * k],
                y0: l.eaves,
                top: &level(deck),
                ways: &[],
                bend: 1,
                stuff: Stuff::Brick,
                coat: [false; 2],
                ends: [false; 2],
                size: 1.2 * k,
            }
            .lay(w);
        }
    }
    let rim = deck + 0.35 * k;
    let curb = |s: f64, t: f64| polar(s / eye, t);
    Wall {
        plan: &curb,
        long: TAU * eye,
        t: [eye, eye + 0.16 * k],
        y0: crown + 0.05 * k,
        top: &level(rim),
        ways: &[],
        bend: 4,
        stuff: Stuff::Brick,
        coat: [true, false],
        ends: [false; 2],
        size: 0.9 * k,
    }
    .lay(w);
    let apex = rim + 0.45 * k;
    w.light(|w| {
        for i in 0..12 {
            let a = [TAU * f64::from(i) / 12.0, TAU * f64::from(i + 1) / 12.0];
            let r = eye + 0.10 * k;
            w.m.once(
                bar(
                    Rolled::Tee(0.05 * k, 0.06 * k, 0.012 * k),
                    up(a[0], r, rim + 0.06 * k),
                    up(a[0], 0.10 * k, apex),
                    DVec3::Y,
                ),
                Stuff::CastIron,
            );
            let q = [
                up(a[0], r, rim + 0.065 * k),
                up(a[1], r, rim + 0.065 * k),
                up(a[1], 0.10 * k, apex + 0.005),
                up(a[0], 0.10 * k, apex + 0.005),
            ];
            w.m.once(solid(&q, &q.map(|q| q + DVec3::Y * 0.008)), Stuff::Glass);
        }
    });
    let _ = s;
}
