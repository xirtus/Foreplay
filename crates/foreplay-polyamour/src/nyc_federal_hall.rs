// SPDX-License-Identifier: MPL-2.0
//! Federal Hall on Wall Street, New York (`foreplay-polyamour::nyc_federal_hall`).
//!
//! Licensed under `MPL-2.0`.
//!
//! The custom house of 1842 by Town and Davis, a Doric temple of Tuckahoe marble. Published sizes
//! (National Register nomination 75001206 and the Landmarks Preservation Commission): a lot of 90
//! ft on Wall Street and about 197 ft on Nassau Street, eight fluted Doric columns 32 ft high and
//! 5 ft 8 in thick at each end, eighteen granite steps up from Wall Street, and fewer at the back
//! because the ground rises towards Pine Street. The frieze carries triglyphs with one between each
//! pair of columns; along the sides stand square piers with windows between them.
//!
//! Pier spacing, window sizes and mouldings are read off photographs. What stands inside, from the
//! footings to the roof beams, is in `nyc_federal_rooms`. Not built: the bronze statue of George
//! Washington on the pedestal in front of the steps.
//! The front looks along +Z (Wall Street). Y = 0 is the pavement of Wall Street.

use crate::building_model::{BuildingModel, Storey, Stuff};
use crate::classical::{ClassicalError, Order, check_count, check_size, rect};
use crate::classical_column::{ColumnSpec, column_shapes};
use crate::classical_run::{
    EntablatureSpec, GableSpec, PedimentSpec, Run, entablature, gable_roof, gable_tiles, pediment,
    triglyph_places,
};
use crate::classical_wall::{
    AshlarSpec, Face, Hood, WindowSpec, flight, merge, railing, window_shapes,
};
use crate::nyc_facade::{Fill, Opening, Works};
use crate::nyc_federal_rooms::{Shell, rooms};
use crate::nyc_masonry::{FT, v2, v3};
use crate::nyc_structure::COAT;
use crate::us_stone::{rect_axes, rect_faces, rect_run};
use bevy_math::{DVec2, DVec3};
use std::f64::consts::PI;

/// Sizes in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FederalHallSpec {
    /// Over the edge of the platform the columns stand on.
    pub width: f64,
    /// Length of that platform; the steps come on top.
    pub length: f64,
    pub columns: u32,
    pub column_height: f64,
    pub diameter: f64,
    /// Bays along the side, from corner column to corner column.
    pub bays: u32,
    /// Floor over Wall Street, and the ground at Pine Street over Wall Street.
    pub floor: f64,
    pub pine_street: f64,
    pub steps: u32,
    pub pitch: f64,
    /// Builds what is inside; without it there is one dark block, for views from far away.
    pub rooms: bool,
}

impl Default for FederalHallSpec {
    fn default() -> Self {
        Self {
            width: 90.0 * FT,
            length: 170.0 * FT,
            columns: 8,
            column_height: 32.0 * FT,
            diameter: 5.0 * FT + 8.0 * FT / 12.0,
            bays: 14,
            floor: 18.0 * 0.165,
            pine_street: 1.95,
            steps: 18,
            pitch: 0.262,
            rooms: true,
        }
    }
}

/// Doric all round, `tall` a little over the Greek canon as the photographs show.
const TALL: f64 = 1.12;

/// Builds Federal Hall.
pub fn federal_hall(s: &FederalHallSpec) -> Result<BuildingModel, ClassicalError> {
    let d = s.diameter;
    check_count("columns", s.columns, 4, 16)?;
    check_count("bays", s.bays, 5, 40)?;
    check_count("steps", s.steps, 3, 60)?;
    check_size("diameter", d, 0.4, 4.0)?;
    check_size("column_height", s.column_height, 4.0 * d, 9.0 * d)?;
    check_size(
        "width",
        s.width,
        1.8 * d * f64::from(s.columns),
        4.0 * d * f64::from(s.columns),
    )?;
    check_size(
        "length",
        s.length,
        1.5 * d * f64::from(s.bays),
        4.0 * d * f64::from(s.bays),
    )?;
    check_size("floor", s.floor, 0.5, 12.0)?;
    check_size("pine_street", s.pine_street, 0.0, s.floor - 0.3)?;
    check_size("pitch", s.pitch, 0.12, 0.6)?;

    let st = Stuff::Marble;
    let order = Order::GreekDoric;
    let canon = order.canon();
    let neck = d * 0.5 * canon.top;
    let (hw, hl, y0) = (s.width * 0.5, s.length * 0.5, s.floor);
    let (ax, az) = (hw - 0.53 * d, hl - 0.53 * d);
    let bay = 2.0 * az / f64::from(s.bays);
    let gap = 2.0 * ax / f64::from(s.columns - 1);
    let k = s.column_height / (32.0 * FT);
    let head = y0 + s.column_height;
    let mut w = Works::new();

    // ---- platform and steps ----
    w.m.tint = 2.0;
    let plinth = AshlarSpec {
        thick: 0.9,
        course: 0.55 * k,
        length: 1.7 * k,
        edge: 0.012,
        stuff: st,
    };
    let lid = 0.30 * k;
    for (i, (f, e)) in rect_faces(hw - 0.06, hl - 0.06).into_iter().enumerate() {
        let e = if i % 2 == 0 { e } else { e - plinth.thick };
        w.wall(&f, [-e, e], [-1.2, y0 - lid], &[], 0.0, &plinth);
    }
    let over = Run::new(rect_run(hw - 0.06, hl - 0.06, y0 - lid), true);
    w.moulding(
        &over,
        &[
            v2(-1.0, 0.0),
            v2(0.05, 0.0),
            v2(0.06, 0.012),
            v2(0.06, lid - 0.012),
            v2(0.05, lid),
            v2(-1.0, lid),
        ],
        1.9 * k,
        st,
    );

    w.m.tint = 0.0;
    let cheek = 1.35 * k;
    let tread = 0.335 * k;
    let end = |rise: f64, n: u32, statue: bool| {
        let mut p = Works::new();
        let inner = 2.0 * (hw - cheek);
        flight(
            &mut p.m,
            v3(0.0, y0, hl + 0.004),
            inner,
            rise,
            n,
            tread,
            Stuff::Granite,
        );
        let run = tread * f64::from(n - 1);
        let g = y0 - rise;
        for e in [-1.0, 1.0] {
            // the walls beside the steps end in a block with a bronze panel
            let x = e * (hw - cheek * 0.5);
            let long = run + 0.35 * k;
            let mid = long * 0.55;
            p.m.block(
                v3(x - cheek * 0.5, g - 1.0, hl + 0.004),
                v3(x + cheek * 0.5, y0 - 0.25 * k, hl + mid),
                0.015,
                Stuff::Granite,
            );
            p.m.block(
                v3(x - cheek * 0.5 - 0.06, y0 - 0.25 * k, hl + 0.004),
                v3(x + cheek * 0.5 + 0.06, y0, hl + mid),
                0.02,
                Stuff::Granite,
            );
            p.m.block(
                v3(x - cheek * 0.5, g - 1.0, hl + mid + 0.003),
                v3(x + cheek * 0.5, g + (rise * 0.72).min(2.3 * k), hl + long),
                0.015,
                Stuff::Granite,
            );
            p.m.block(
                v3(
                    x - cheek * 0.5 - 0.07,
                    g + (rise * 0.72).min(2.3 * k),
                    hl + mid + 0.003,
                ),
                v3(
                    x + cheek * 0.5 + 0.07,
                    g + (rise * 0.72).min(2.3 * k) + 0.22 * k,
                    hl + long + 0.07,
                ),
                0.02,
                Stuff::Granite,
            );
            if statue {
                p.light(|p| {
                    p.m.block(
                        v3(x - 0.42 * k, g + 0.75 * k, hl + long - 0.004),
                        v3(x + 0.42 * k, g + 1.75 * k, hl + long + 0.035),
                        0.012,
                        Stuff::Bronze,
                    );
                    p.m.tint = 3.0;
                    for r in [0.36, 0.70] {
                        let x = e * (hw - cheek) * r;
                        let mut line = Vec::new();
                        for i in 0..=(n / 3) {
                            let i = (i * 3).min(n - 1);
                            line.push(v3(
                                x,
                                y0 - rise / f64::from(n) * f64::from(i + 1).min(f64::from(n)),
                                hl + tread * (f64::from(i) + 0.5),
                            ));
                        }
                        railing(&mut p.m, &line, 0.92, Stuff::WroughtIron);
                    }
                    p.m.tint = 0.0;
                });
            }
        }
        if statue {
            // pedestal of the statue in the middle of the steps
            let z = hl + run;
            p.m.block(
                v3(-2.75 * k, g - 0.6, z - 2.6 * k),
                v3(2.75 * k, g + rise * 0.55, z + 0.55 * k),
                0.02,
                Stuff::Granite,
            );
            p.m.block(
                v3(-2.85 * k, g + rise * 0.55, z - 2.6 * k),
                v3(2.85 * k, g + rise * 0.62, z + 0.65 * k),
                0.02,
                Stuff::Granite,
            );
            let t = g + rise * 0.62;
            for (e, a, b) in [
                (1.25, 0.0, 0.30),
                (1.10, 0.30, 0.42),
                (0.95, 0.42, 1.55),
                (1.08, 1.55, 1.66),
                (1.20, 1.66, 1.86),
            ] {
                p.m.block(
                    v3(-e * k, t + a * k, z - 1.0 * k - e * k),
                    v3(e * k, t + b * k, z - 1.0 * k + e * k),
                    0.018,
                    Stuff::Granite,
                );
            }
        }
        p.m
    };
    let front = end(s.floor, s.steps, true);
    merge(&mut w.m, &front, DVec3::ZERO, 0.0, 0);
    let rise = s.floor - s.pine_street;
    let back = end(
        rise,
        ((rise / (s.floor / f64::from(s.steps))).round() as u32).max(2),
        false,
    );
    merge(&mut w.m, &back, DVec3::ZERO, PI, 0);

    // ---- columns ----
    w.m.tint = 2.0;
    let spec = ColumnSpec {
        height: Some(s.column_height),
        ..ColumnSpec::new(order, d, st)
    };
    let shapes = column_shapes(&mut w.m, &spec);
    for side in [1.0, -1.0] {
        for i in 0..s.columns {
            w.column(
                &shapes,
                v3(-ax + gap * f64::from(i), y0, side * az),
                if side > 0.0 { 0.0 } else { PI },
            );
        }
    }

    // ---- entablature ----
    let axes = rect_axes(ax, az, s.columns, s.bays + 1, 0.0);
    let run = Run::new(rect_run(ax, az, head), true);
    let stretches = run.stretches();
    let on = |a: &f64| {
        stretches
            .iter()
            .any(|q| (q.from - a).abs() < 0.01 || (q.to - a).abs() < 0.01)
    };
    let mut e = EntablatureSpec {
        order,
        diameter: d,
        tall: TALL,
        face: neck,
        back: neck,
        stone: gap,
        bearings: axes.iter().copied().filter(|a| !on(a)).collect(),
        triglyphs: Vec::new(),
        crown: false,
        stuff: st,
    };
    for q in &stretches {
        let mut a: Vec<f64> = axes
            .iter()
            .copied()
            .filter(|a| *a > q.from - 0.01 && *a < q.to + 0.01)
            .collect();
        if (q.to - run.length()).abs() < 0.01 {
            a.push(run.length());
        }
        e.triglyphs
            .extend(triglyph_places(&a, neck, e.triglyph_width(), 1, true));
    }
    entablature(&mut w.m, &run, &e);
    let top = head + e.height();
    let ceil = head + canon.architrave * d * TALL;

    // small windows in the frieze over every bay of the sides
    let (fy, fh) = (
        ceil + 0.24 * canon.frieze * d * TALL,
        0.56 * canon.frieze * d * TALL,
    );
    w.light(|w| {
        for side in [1.0, -1.0] {
            let f = Face::Flat {
                origin: v3(side * (ax + neck), 0.0, 0.0),
                out: DVec3::X * side,
            };
            for i in 1..s.bays - 1 {
                let u = -az + bay * (f64::from(i) + 0.25);
                let m = &mut w.m;
                let fw = (bay * 0.5 - e.triglyph_width()) * 0.72;
                let (p, _) = f.at(u, fy, 0.0);
                m.block(
                    p - v3(0.02, 0.0, fw * 0.5),
                    p + v3(0.02, fh, fw * 0.5),
                    0.0,
                    Stuff::Glass,
                );
                for (a, b, c, g) in [(-0.5, 0.5, -0.05, 0.0), (-0.5, 0.5, 1.0, 0.05)] {
                    m.block(
                        p + v3(-0.045, fh * c, fw * a),
                        p + v3(0.045, fh * (c + 0.05 - g * 0.0), fw * b),
                        0.006,
                        Stuff::PaintedWood,
                    );
                }
                for a in [-0.52, 0.0, 0.49] {
                    m.block(
                        p + v3(-0.045, 0.0, fw * a),
                        p + v3(0.045, fh, fw * (a + 0.035)),
                        0.006,
                        Stuff::PaintedWood,
                    );
                }
            }
        }
    });

    // ---- walls ----
    let pier = (1.36 * k, 1.05 * k);
    let (wx, wz) = (ax + neck - pier.1, az - bay + neck * 0.4);
    let wall = AshlarSpec {
        thick: 1.2 * k,
        course: 0.70 * k,
        length: 1.9 * k,
        edge: 0.008,
        stuff: st,
    };
    let inside = v2(wx - wall.thick, wz - wall.thick);
    let win = window_shapes(
        &mut w.m,
        &WindowSpec {
            width: 1.45 * k,
            height: 2.75 * k,
            panes: [3, 2],
            surround: 0.24 * k,
            hood: Hood::Flat,
            back: 0.30,
            stuff: st,
        },
    );
    for (i, (f, e)) in rect_faces(wx, wz).into_iter().enumerate() {
        let e = if i % 2 == 0 { e } else { e - wall.thick };
        let mut open = Vec::new();
        if i % 2 == 0 {
            let door = Opening::flat(0.0, y0, 2.35 * k, 5.6 * k, Fill::Door).back(0.45 * k);
            let side = if s.columns >= 8 { gap * 2.0 } else { gap };
            open.push(door);
            for u in [-side, side] {
                open.push(Opening::flat(
                    u,
                    y0 + 0.45 * k,
                    1.45 * k,
                    2.75 * k,
                    Fill::Open,
                ));
                win.put(&mut w.m, &f, u, y0 + 0.45 * k);
            }
            // moulded frame round the door
            let frame = crate::classical_wall::surround(door.w, door.h, 0.34 * k);
            let id = w.m.shape(frame, st);
            f.put(&mut w.m, id, 0.0, y0, 0.0);
        } else {
            for b in 1..s.bays - 1 {
                let u = -az + bay * (f64::from(b) + 0.5);
                open.push(Opening::flat(
                    u,
                    y0 + 0.75 * k,
                    1.35 * k,
                    3.1 * k,
                    Fill::Sash(3, 3),
                ));
                open.push(Opening::flat(
                    u,
                    y0 + 5.0 * k,
                    1.35 * k,
                    2.6 * k,
                    Fill::Sash(3, 2),
                ));
            }
        }
        open.retain(|o| o.u.abs() + o.w * 0.5 < e - 0.3);
        w.wall(&f, [-e, e], [y0, head], &open, 0.0, &wall);
        if s.rooms {
            // plaster on the inside, round the same openings
            let (f, e) = rect_faces(inside.x, inside.y)[i];
            let through: Vec<Opening> = open
                .iter()
                .map(|o| Opening {
                    fill: Fill::Open,
                    ..*o
                })
                .collect();
            let coat = AshlarSpec {
                thick: COAT,
                course: 1.6 * k,
                length: 1.9 * k,
                edge: 0.0,
                stuff: Stuff::Plaster,
            };
            w.light(|w| w.wall(&f, [-e, e], [y0, head], &through, 0.0, &coat));
        }
        // what the outer beam does not cover, up to the ceiling
        let inner = AshlarSpec {
            thick: wall.thick * 0.9,
            ..wall
        };
        if i % 2 == 0 {
            w.wall(
                &f,
                [-e + neck * 2.4, e - neck * 2.4],
                [head, ceil],
                &[],
                0.0,
                &inner,
            );
        }
    }
    // piers along the sides, a broad one at each corner of the walls
    for side in [1.0, -1.0] {
        for b in 1..s.bays {
            let mut z = -az + bay * f64::from(b);
            let mut wide = pier.0;
            if b == 1 || b == s.bays - 1 {
                wide *= 1.35;
                z += (if b == 1 { 1.0 } else { -1.0 }) * (wide * 0.5 - neck * 0.4);
            }
            let x = side * (wx + pier.1 * 0.5 + 0.0015);
            let cap = 0.62 * k;
            let n = 5;
            let h = (s.column_height - cap) / f64::from(n);
            for i in 0..n {
                w.cube(
                    v3(x, y0 + h * f64::from(i), z),
                    v3(pier.1 - 0.003, h - 0.002, wide),
                    0.0,
                    0.012,
                    st,
                );
            }
            for (a, b, o) in [
                (0.0, 0.16, 0.035),
                (0.16, 0.30, 0.0),
                (0.30, 0.42, 0.075),
                (0.42, 0.62, 0.13),
            ] {
                w.cube(
                    v3(x + side * o * k * 0.5, head - cap + a * k, z),
                    v3(
                        pier.1 - 0.003 + o * k,
                        (b - a) * k - 0.002,
                        wide + 2.0 * o * k,
                    ),
                    0.0,
                    0.012,
                    st,
                );
            }
        }
    }
    // paving of the platform round the walls
    let (px, pz, qx, qz) = (hw - 1.06, hl - 1.06, inside.x, inside.y);
    let joints = |n: f64, l: f64, i: usize| [i, i + 1].map(|i| -l + 2.0 * l * i as f64 / n);
    for e in [-1.0, 1.0] {
        let (n, m) = (
            (2.0 * px / (1.6 * k)).round(),
            (2.0 * qz / (1.6 * k)).round(),
        );
        for i in 0..n as usize {
            let x = joints(n, px, i);
            let mid = (qz + pz) * 0.5;
            for z in [[qz, mid], [mid, pz]] {
                w.m.block(
                    v3(x[0] + 0.001, y0 - lid, (e * z[0]).min(e * z[1])),
                    v3(x[1] - 0.001, y0, (e * z[0]).max(e * z[1]) - 0.002),
                    0.006,
                    st,
                );
            }
        }
        for i in 0..m as usize {
            let z = joints(m, qz, i);
            w.m.block(
                v3((e * qx).min(e * px), y0 - lid, z[0] + 0.001),
                v3((e * qx).max(e * px), y0, z[1] - 0.001),
                0.006,
                st,
            );
        }
    }
    let story = |elevation: f64, height: f64| Storey {
        outline: rect(inside.x, inside.y).to_vec(),
        holes: vec![],
        elevation,
        height,
    };
    let attic = s.column_height + 0.1 * k;
    w.m.storeys = vec![
        story(y0, 4.9 * k),
        story(y0 + 4.9 * k, attic - 4.9 * k),
        story(y0 + attic, top + s.pitch * hw - y0 - attic),
    ];
    // ceilings of the porches, in slabs from the wall to the beam
    let (ex, ez) = (ax - neck - 0.003, az - neck - 0.003);
    let from = wz - 0.2 * k;
    let n = (2.0 * ex / (2.1 * k)).round();
    for e in [-1.0, 1.0] {
        for i in 0..n as usize {
            let x = joints(n, ex, i);
            w.m.block(
                v3(x[0] + 0.001, ceil + 0.003, (e * from).min(e * ez)),
                v3(x[1] - 0.001, ceil + 0.32, (e * from).max(e * ez)),
                0.006,
                st,
            );
        }
    }
    if !s.rooms {
        w.light(|w| {
            w.m.block(
                v3(-inside.x + 0.05, y0 + 0.01, -inside.y + 0.05),
                v3(inside.x - 0.05, ceil - 0.01, inside.y - 0.05),
                0.0,
                Stuff::Dark,
            );
        });
    }

    // ---- pediments and roof ----
    let out = (canon.projection + 0.05) * d;
    let ped = PedimentSpec {
        order,
        diameter: d,
        half: ax + neck,
        pitch: s.pitch,
        front: az + neck - 0.10 * k,
        foot: top,
        back: 0.7 * k,
        stone: 1.9 * k,
        stuff: st,
    };
    let mut p = BuildingModel {
        bears: true,
        tint: 2.0,
        ..Default::default()
    };
    pediment(&mut p, &ped);
    merge(&mut w.m, &p, DVec3::ZERO, 0.0, 1);
    merge(&mut w.m, &p, DVec3::ZERO, PI, 1);
    let half = ped.half + out - 0.02;
    let tiles = ped.front - 0.15;
    let first = w.m.pieces.len();
    let roof = if s.rooms { gable_tiles } else { gable_roof };
    roof(
        &mut w.m,
        &GableSpec {
            half,
            eaves: top,
            pitch: s.pitch,
            from: -ped.front + 0.15,
            to: ped.front - 0.15,
            tile: DVec2::new(1.05, 1.25) * k,
            thick: 0.05,
            antefixes: true,
            stuff: st,
        },
    );
    if s.rooms {
        // the skylight stands in a gap between the tiles
        let gap = 2.75 * k;
        let mut i = 0;
        w.m.pieces.retain(|p| {
            i += 1;
            i <= first || f64::from(p.m[0][3]).hypot(f64::from(p.m[2][3])) > gap
        });
        w.m.tint = 0.0;
        rooms(
            &mut w,
            &Shell {
                k,
                inside,
                wall: wall.thick,
                foot: v2(hw - 0.06, hl - 0.06),
                floor: y0,
                head,
                ceiling: ceil + 0.32,
                eaves: top,
                beam: ax - neck,
                half,
                pitch: s.pitch,
                gable: ped.front - ped.back,
                tiles,
                tile: 1.05 * k,
            },
        );
    }
    w.m.tint = 0.0;
    Ok(w.m)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(what: &str, got: f64, want: f64) {
        assert!(
            (got / want - 1.0).abs() < 0.02,
            "{what}: built {got:.3}, published {want:.3}"
        );
    }

    /// Platform and steps, without the hand rails and lamps that stand past them.
    fn stone_length(m: &BuildingModel) -> f64 {
        let z = m
            .boxes()
            .iter()
            .zip(&m.pieces)
            .filter(|(b, p)| m.shapes[p.shape as usize].stuff == Stuff::Granite && b.center.y < 3.0)
            .map(|(b, _)| [b.center.z - b.half.z, b.center.z + b.half.z])
            .fold([f64::MAX, f64::MIN], |a, b| {
                [a[0].min(b[0]), a[1].max(b[1])]
            });
        z[1] - z[0]
    }

    #[test]
    fn matches_the_park_service() {
        let s = FederalHallSpec::default();
        let m = federal_hall(&s).unwrap();
        let (lo, hi) = m.bounds().unwrap();
        // the lot: 90 ft on Wall Street and 197 ft 6 in on Nassau Street, steps included
        near("length with the steps", stone_length(&m), 197.5 * FT);
        near("column", s.column_height, 9.754);
        near("column thickness", s.diameter, 1.727);
        // eighteen steps to the floor
        near("floor", s.floor, 2.97);
        assert!(
            hi.x - lo.x > 90.0 * FT && hi.x - lo.x < 96.0 * FT,
            "{}",
            hi.x - lo.x
        );
        assert!(m.pieces.len() <= 40_000, "{}", m.pieces.len());
    }

    #[test]
    fn it_can_be_demolished() {
        let m = federal_hall(&FederalHallSpec::default()).unwrap();
        let f = crate::demolish::Findings::of(&m);
        assert_eq!(
            (f.floating.len(), f.adrift.len(), f.no_storey, f.lumps.len()),
            (0, 0, 0, 0)
        );
        assert!(f.bearing < crate::demolish::MOST_BEARING, "{}", f.bearing);
        // no dark block and no solid timber stand in for anything
        assert!(m.pieces.iter().all(|p| !matches!(
            m.shapes[p.shape as usize].stuff,
            Stuff::Dark | Stuff::Timber
        )));
        // capitals, pilasters and triglyphs come from the shared orders, all else is closed here
        assert!(f.open_shapes.len() <= 14, "{:?}", f.open_shapes);
        let open: Vec<_> = f
            .open_shapes
            .iter()
            .filter(|&&s| m.shapes[s as usize].stuff != Stuff::Marble)
            .collect();
        assert!(open.is_empty(), "{open:?}");
        // the light version has the same floors
        let far = federal_hall(&FederalHallSpec {
            rooms: false,
            ..FederalHallSpec::default()
        })
        .unwrap();
        assert_eq!(far.storeys, m.storeys);
        assert!(far.pieces.len() * 2 < m.pieces.len());
    }

    #[test]
    fn the_rotunda_is_sixty_feet_across() {
        let m = federal_hall(&FederalHallSpec::default()).unwrap();
        // nearest marble to the axis between floor and capitals: the pilasters' faces
        let near = m
            .boxes()
            .iter()
            .filter(|b| {
                b.stuff == Stuff::Marble && b.center.y > 6.0 && b.center.y < 7.5 && b.half.x < 0.6
            })
            .map(|b| b.center.x.hypot(b.center.z) - b.half.x.min(b.half.z))
            .fold(f64::MAX, f64::min);
        near_to(2.0 * near, 60.0 * FT, 0.5);
        // the dome stays under the roof, its skylight stands out above the ridge
        let top = |s: Stuff| {
            m.boxes()
                .iter()
                .filter(|b| b.stuff == s && b.center.x.hypot(b.center.z) < 3.0)
                .map(|b| b.center.y)
                .fold(0.0, f64::max)
        };
        assert!(top(Stuff::Glass) > 20.0, "{}", top(Stuff::Glass));
    }

    fn near_to(got: f64, want: f64, by: f64) {
        assert!(
            (got - want).abs() < by,
            "built {got:.3}, published {want:.3}"
        );
    }

    #[test]
    fn other_sizes_build() {
        for k in [0.6, 1.4] {
            let d = FederalHallSpec::default();
            let s = FederalHallSpec {
                width: d.width * k,
                length: d.length * k,
                column_height: d.column_height * k,
                diameter: d.diameter * k,
                floor: d.floor * k,
                pine_street: d.pine_street * k,
                ..d
            };
            federal_hall(&s).unwrap();
        }
        let longer = federal_hall(&FederalHallSpec {
            bays: 18,
            length: 68.0,
            ..FederalHallSpec::default()
        })
        .unwrap();
        assert!(
            longer.pieces.len()
                > federal_hall(&FederalHallSpec::default())
                    .unwrap()
                    .pieces
                    .len()
        );
        assert!(
            federal_hall(&FederalHallSpec {
                diameter: 9.0,
                ..FederalHallSpec::default()
            })
            .is_err()
        );
    }
}
