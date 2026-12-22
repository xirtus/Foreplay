// SPDX-License-Identifier: MPL-2.0
//! The White House, residence, as seen from outside (`foreplay-polyamour::white_house`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Published sizes: 168 ft long, 85 ft 6 in wide and 152 ft with the porticoes; 60 ft from the
//! south lawn and 50 ft 4 in from the north lawn to the top of the parapet; 70 ft from the south
//! lawn to the top of the roof (White House Historical Association,
//! <https://whitehousehistory.org/press-room-old/white-house-dimensions>). Everything else is
//! estimated from the canon of the Ionic order and from public photographs.
//! South is +Z, the south lawn is Y = 0. Inside there are only plain floors.

use crate::building_model::{BuildingModel, Storey, Stuff};
use crate::building_openings::OpeningHead;
use crate::building_pieces::{RoofCoverKind, RoofCoverSpec, cover_roof};
use crate::building_roof::sweep_roof;
use crate::building_trim::{TrimPart, panel_door, sweep};
use crate::classical::*;
use crate::classical_column::*;
use crate::classical_run::*;
use crate::classical_wall::*;
use bevy_math::{DVec2, DVec3};
use std::f64::consts::PI;

/// Sizes in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WhiteHouseSpec {
    pub length: f64,
    pub width: f64,
    /// Over both porticoes.
    pub width_with_porticoes: f64,
    /// South lawn to the top of the parapet.
    pub parapet_south: f64,
    /// North lawn to the top of the parapet.
    pub parapet_north: f64,
    /// South lawn to the top of the roof.
    pub roof_south: f64,
    /// Width of one bay; the number of bays follows from the length.
    pub bay: f64,
    pub fluted: bool,
    pub stuff: Stuff,
}

impl Default for WhiteHouseSpec {
    fn default() -> Self {
        Self {
            length: 51.206,
            width: 26.060,
            width_with_porticoes: 46.330,
            parapet_south: 18.288,
            parapet_north: 15.342,
            roof_south: 21.336,
            bay: 4.2,
            fluted: false,
            stuff: Stuff::Stucco,
        }
    }
}

/// Heights and plan lines that follow from the spec.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WhiteHousePlan {
    /// North lawn above the south lawn.
    pub north_lawn: f64,
    /// State floor.
    pub floor: f64,
    pub diameter: f64,
    /// Top of the columns.
    pub order_top: f64,
    pub cornice_top: f64,
    /// Radius and centre (on Z) of the ring of columns of the south bow.
    pub ring: f64,
    pub ring_z: f64,
    pub bow: f64,
    /// Half width of the part that both porticoes cover.
    pub middle: f64,
    pub side_bays: u32,
    pub end_bays: u32,
}

impl WhiteHouseSpec {
    pub fn plan(&self) -> WhiteHousePlan {
        let bal = self.parapet_south * 0.0725;
        let floor = self.parapet_south * 0.2515;
        let c = Order::Ionic.canon();
        let diameter = (self.parapet_south - bal - floor) / (c.height + c.entablature());
        let ring = self.length * 0.17;
        let south = (self.width_with_porticoes - self.width) * 0.435;
        let ring_z = self.width * 0.5 + south - 0.695 * diameter - ring;
        let middle = ring + 0.35;
        let side_bays = ((self.length * 0.5 - middle) / self.bay).round().max(1.0) as u32;
        WhiteHousePlan {
            north_lawn: self.parapet_south - self.parapet_north,
            floor,
            diameter,
            order_top: floor + c.height * diameter,
            cornice_top: self.parapet_south - bal,
            ring,
            ring_z,
            bow: ring - 2.4 * diameter,
            middle,
            side_bays,
            end_bays: (((self.width - diameter) / (self.bay * 1.15) - 1.0) * 0.5)
                .round()
                .max(1.0) as u32
                * 2
                + 1,
        }
    }
    /// Bays of the long fronts, with the three of the middle.
    pub fn bays(&self) -> u32 {
        self.plan().side_bays * 2 + 3
    }
    fn check(&self) -> Result<(), ClassicalError> {
        check_size("length", self.length, 28.0, 120.0)?;
        check_size("width", self.width, 13.0, 80.0)?;
        check_size(
            "width_with_porticoes",
            self.width_with_porticoes,
            self.width + 10.0,
            self.width + 50.0,
        )?;
        check_size("parapet_south", self.parapet_south, 10.0, 40.0)?;
        check_size(
            "parapet_north",
            self.parapet_north,
            self.parapet_south * 0.78,
            self.parapet_south,
        )?;
        check_size(
            "roof_south",
            self.roof_south,
            self.parapet_south * 1.05,
            self.parapet_south * 1.6,
        )?;
        check_size("bay", self.bay, 3.2, 8.0)
    }
}

/// Builds the residence. South portico, north portico, walls, roof, no rooms.
pub fn white_house(s: &WhiteHouseSpec) -> Result<BuildingModel, ClassicalError> {
    s.check()?;
    let g = s.plan();
    let (hl, hw, d, st) = (s.length * 0.5, s.width * 0.5, g.diameter, s.stuff);
    let k = s.parapet_south / 18.288;
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let thick = 0.6;
    let inside = |x: f64, z: f64| vec![v2(-x, -z), v2(x, -z), v2(x, z), v2(-x, z)];
    let second = g.floor + 5.75 * k;
    for (y0, y1) in [
        (0.0, g.floor),
        (g.floor, second),
        (second, g.order_top + 0.5 * d),
        (g.cornice_top, s.roof_south),
    ] {
        let back = if y0 >= g.cornice_top { 4.3 } else { thick };
        m.storeys.push(Storey {
            outline: inside(hl - back, hw - back),
            holes: vec![],
            elevation: y0,
            height: y1 - y0,
        });
    }

    // ---- walls ----
    let mut blocks = Blocks::default();
    let ashlar_ = AshlarSpec {
        thick,
        course: 0.52 * k,
        length: 1.25,
        edge: 0.0025,
        stuff: st,
    };
    let rough = AshlarSpec {
        thick: thick + 0.06,
        course: 0.46 * k,
        length: 1.05,
        edge: 0.028,
        stuff: st,
    };
    let pil = ColumnSpec {
        height: Some(g.order_top - g.floor),
        swag: true,
        fluted: false,
        ..ColumnSpec::new(Order::Ionic, d, st)
    };
    let (pw, po) = (d * 0.88, d * 0.17);
    let pilaster = pilaster_shapes(&mut m, &pil, pw, po);
    let win = |h: f64, w: f64, hood: Hood, panes: [u32; 2], surround: f64| WindowSpec {
        width: w,
        height: h * k,
        panes,
        surround,
        hood,
        back: 0.18,
        stuff: st,
    };
    let (w0, w1) = (1.18, 1.24);
    let state = [Hood::Triangular, Hood::Segmental]
        .map(|h| window_shapes(&mut m, &win(3.25, w1, h, [3, 2], 0.20)));
    let upper = window_shapes(&mut m, &win(2.05, w1, Hood::None, [3, 2], 0.20));
    let cellar = window_shapes(&mut m, &win(1.85, w0, Hood::None, [3, 2], 0.0));
    let french = window_shapes(&mut m, &win(3.95, 1.45, Hood::None, [3, 3], 0.22));
    let (ys, yu, yc) = (g.floor + 0.72 * k, second + 0.42 * k, 1.20 * k);
    let (hs, hu, hc) = (3.25 * k, 2.05 * k, 1.85 * k);
    let hole = |u: f64, w: f64, y: f64, h: f64| Hole {
        u: [u - w * 0.5, u + w * 0.5],
        y: [y, y + h],
    };
    let plinth = g.floor - 0.30 * k;
    let axes = |half: f64, n: u32, from: f64| -> Vec<f64> {
        (0..=n)
            .map(|i| from + (half - 0.5 * pw - 0.02 - from) * f64::from(i) / f64::from(n))
            .collect()
    };
    let side = axes(hl, g.side_bays, g.middle + 0.5 * pw);
    let faces = [
        (
            Face::Flat {
                origin: v3(0.0, 0.0, hw),
                out: DVec3::Z,
            },
            hl,
            0,
        ),
        (
            Face::Flat {
                origin: v3(hl, 0.0, 0.0),
                out: DVec3::X,
            },
            hw,
            1,
        ),
        (
            Face::Flat {
                origin: v3(0.0, 0.0, -hw),
                out: DVec3::NEG_Z,
            },
            hl,
            2,
        ),
        (
            Face::Flat {
                origin: v3(-hl, 0.0, 0.0),
                out: DVec3::NEG_X,
            },
            hw,
            3,
        ),
    ];
    let mut post_marks: Vec<DVec3> = Vec::new();
    let bow_chord = (g.bow * g.bow - (hw - g.ring_z).powi(2)).max(0.0).sqrt();
    for (f, half, which) in faces {
        let long = which % 2 == 0;
        let lines: Vec<f64> = if long {
            side.iter()
                .rev()
                .map(|x| -x)
                .chain(side.iter().copied())
                .collect()
        } else {
            let e = half - 0.5 * pw - 0.02;
            (0..=g.end_bays)
                .map(|i| -e + 2.0 * e * f64::from(i) / f64::from(g.end_bays))
                .collect()
        };
        let mid = side.len();
        let gaps: Vec<(f64, usize)> = lines
            .windows(2)
            .enumerate()
            .filter(|(i, _)| !(long && *i + 1 == mid))
            .map(|(i, w)| ((w[0] + w[1]) * 0.5, i))
            .collect();
        let mut holes = Vec::new();
        for &(u, _) in &gaps {
            holes.push(hole(u, w1, ys, hs));
            holes.push(hole(u, w1, yu, hu));
            if which != 2 {
                holes.push(hole(u, w0, yc, hc));
            }
        }
        let bay = (s.length * 0.0957).min(g.middle * 0.62);
        if which == 2 {
            holes.push(hole(0.0, 2.0, g.floor, 4.2 * k));
            holes.push(hole(0.0, w1, yu, hu));
            for u in [-bay, bay] {
                holes.push(hole(u, w1, ys, hs));
                holes.push(hole(u, w1, yu, hu));
            }
        }
        let e = if long { half } else { half - thick };
        // the bow takes the middle of the south front
        let spans: Vec<[f64; 2]> = if which == 0 {
            vec![[-e, -bow_chord], [bow_chord, e]]
        } else {
            vec![[-e, e]]
        };
        for sp in spans {
            let own: Vec<Hole> = holes
                .iter()
                .copied()
                .filter(|h| h.u[0] > sp[0] && h.u[1] < sp[1])
                .collect();
            m.storey = 0;
            let low = if which == 2 { g.north_lawn - 0.5 } else { -0.5 };
            ashlar(
                &mut m,
                &mut blocks,
                &shift(&f, 0.06),
                sp,
                [low, plinth],
                &own,
                &rough,
            );
            m.storey = 1;
            ashlar(
                &mut m,
                &mut blocks,
                &f,
                sp,
                [g.floor, g.order_top],
                &own,
                &ashlar_,
            );
        }
        for (i, &u) in lines.iter().enumerate() {
            let (p, _) = f.at(u, 0.0, 0.0);
            post_marks.push(p);
            if which == 0
                && (u.abs() < bow_chord + 0.2 || (i + 1 == mid || i == mid) && u.abs() < g.middle)
            {
                continue;
            }
            let (p, o) = f.at(u, g.floor, 0.0);
            m.storey = 1;
            stand_column(&mut m, &pilaster, p, yaw_of(o), DVec3::ONE);
        }
        for &(u, i) in &gaps {
            m.storey = 1;
            state[i % 2].put(&mut m, &f, u, ys);
            m.storey = 2;
            upper.put(&mut m, &f, u, yu);
            m.storey = 0;
            if which != 2 {
                cellar.put(&mut m, &shift(&f, 0.06), u, yc);
            }
        }
        if which == 2 {
            m.storey = 2;
            for u in [-bay, 0.0, bay] {
                upper.put(&mut m, &f, u, yu);
            }
            m.storey = 1;
            m.bears = false;
            for u in [-bay, bay] {
                state[1].put(&mut m, &f, u, ys);
            }
            for (part, mesh) in panel_door(2.0, 4.2 * k, OpeningHead::Flat, 3.0 * k, -0.2) {
                let stuff = match part {
                    TrimPart::Glass => Stuff::Glass,
                    TrimPart::Brass => Stuff::Bronze,
                    TrimPart::Stone => st,
                    _ => Stuff::PaintedWood,
                };
                let sh = m.shape(mesh, stuff);
                f.put(&mut m, sh, 0.0, g.floor, 0.0);
            }
            let sh = m.shape(surround(2.0, 4.2 * k, 0.28), st);
            f.put(&mut m, sh, 0.0, g.floor, 0.0);
            m.bears = true;
        }
    }
    // the bow
    let c = v3(0.0, 0.0, g.ring_z);
    let a_wall = ((hw - g.ring_z) / g.bow).clamp(-1.0, 1.0).acos();
    let bow = Face::Arc {
        centre: c,
        radius: g.bow,
        start: 0.0,
    };
    let gap = 2.0 * a_wall.min(1.47) / 7.0;
    let door = 2.0 * gap * g.bow;
    let e = a_wall * g.bow - 0.01;
    let curved = AshlarSpec {
        length: 0.95,
        ..ashlar_
    };
    let holes: Vec<Hole> = [-door, 0.0, door]
        .iter()
        .flat_map(|&u| [hole(u, 1.45, g.floor + 0.12, 3.95 * k), hole(u, w1, yu, hu)])
        .collect();
    m.storey = 1;
    ashlar(
        &mut m,
        &mut blocks,
        &bow,
        [-e, e],
        [g.floor, g.order_top],
        &holes,
        &curved,
    );
    m.storey = 0;
    ashlar(
        &mut m,
        &mut blocks,
        &bow,
        [-e, e],
        [-0.5, plinth],
        &[hole(0.0, 1.45, 0.05, 2.6 * k)],
        &curved,
    );
    for u in [-door, 0.0, door] {
        m.storey = 1;
        french.put(&mut m, &bow, u, g.floor + 0.12);
        m.storey = 2;
        upper.put(&mut m, &bow, u, yu);
    }

    // ---- belt under the order ----
    let wall_line = |off: f64, ring: f64, y: f64| -> Run {
        let (x, z) = (hl + off, hw + off);
        let a = ((z - g.ring_z) / ring).clamp(-1.0, 1.0).acos();
        let n = 48;
        let mut p = vec![v3(-x, y, z)];
        p.extend((0..=n).map(|i| {
            let t = a * (2.0 * f64::from(i) / f64::from(n) - 1.0);
            c + v3(ring * t.sin(), y, ring * t.cos())
        }));
        p.extend([v3(x, y, z), v3(x, y, -z), v3(-x, y, -z)]);
        Run::new(p, true)
    };
    let deck = g.ring + 0.80 * d;
    let belt = [
        v2(-0.30, 0.0),
        v2(0.07, 0.0),
        v2(0.10, 0.02),
        v2(0.10, 0.08),
        v2(0.13, 0.11),
        v2(0.15, 0.14),
        v2(0.15, 0.235),
        v2(0.135, 0.25),
        v2(0.09, 0.262),
        v2(0.02, 0.30),
        v2(-0.30, 0.30),
    ]
    .map(|p| v2(p.x, p.y * k));
    m.storey = 0;
    let line = wall_line(0.0, deck - 0.13, plinth);
    for (a, b) in line.stones(1.9, &[]) {
        m.once(run_profile(&belt, &line.frames(a, b), false), st);
    }

    // ---- entablature and balustrade all the way round ----
    let neck = d * 0.5 * Order::Ionic.canon().top;
    let line = wall_line(0.0, g.ring + neck - po, g.order_top);
    let ent = EntablatureSpec {
        order: Order::Ionic,
        diameter: d,
        tall: 1.0,
        face: po,
        back: 0.55,
        stone: 2.0,
        bearings: vec![],
        triglyphs: vec![],
        crown: true,
        stuff: st,
    };
    m.storey = 2;
    entablature(&mut m, &line, &ent);
    let cols: Vec<f64> = (0..6).map(|i| gap * (f64::from(i) - 2.5)).collect();
    post_marks.extend(
        cols.iter()
            .map(|a| c + v3(g.ring * a.sin(), 0.0, g.ring * a.cos())),
    );
    let line = wall_line(-0.12, g.ring + neck - po - 0.12, g.cornice_top);
    let mut posts: Vec<f64> = post_marks
        .iter()
        .filter(|p| !(p.z > hw - 0.5 && p.z < hw + 0.5 && p.x.abs() < g.middle))
        .map(|p| line.nearest(*p))
        .collect();
    posts.sort_by(f64::total_cmp);
    posts.dedup_by(|a, b| (*a - *b).abs() < 1.0);
    m.storey = 3;
    let bal = BalustradeSpec {
        post: 0.80 * k,
        thick: 0.42 * k,
        pitch: 0.31 * k,
        ..BalustradeSpec::new(s.parapet_south - g.cornice_top, st)
    };
    balustrade(&mut m, &line, &posts, &bal);

    // ---- south portico ----
    let col = ColumnSpec {
        fluted: s.fluted,
        ..pil
    };
    let column = column_shapes(&mut m, &col);
    m.storey = 1;
    for &a in &cols {
        let ids = stand_column(
            &mut m,
            &column,
            c + v3(g.ring * a.sin(), g.floor, g.ring * a.cos()),
            a,
            DVec3::ONE,
        );
        press_stack(&mut m, &ids);
    }
    // arches that carry it
    m.storey = 0;
    let ring_face = Face::Arc {
        centre: c,
        radius: deck,
        start: 0.0,
    };
    let half_cell = gap * 0.5 * deck;
    let rad = (half_cell - 0.80 * k).min(1.35 * k);
    let spring = plinth - rad - 0.72 * k;
    let pier = AshlarSpec {
        thick: 1.5 * d,
        course: 0.46 * k,
        length: 1.1,
        edge: 0.03,
        stuff: st,
    };
    for i in 0..7 {
        let u = gap * deck * (f64::from(i) - 3.0);
        arch_cell(
            &mut m,
            &ring_face,
            [u - half_cell, u + half_cell],
            [spring, plinth],
            rad,
            9,
            &pier,
        );
        for (a, b) in [(u - half_cell, u - rad), (u + rad, u + half_cell)] {
            ashlar(
                &mut m,
                &mut blocks,
                &ring_face,
                [a, b],
                [-0.5, spring],
                &[],
                &AshlarSpec {
                    length: 3.0,
                    ..pier
                },
            );
        }
    }
    let a_deck = 1.45;
    let paving = Stuff::Paving;
    ring_slab(
        &mut m,
        c,
        [g.bow, deck - 0.30],
        [-a_deck, a_deck],
        [plinth + 0.02, g.floor],
        21,
        0.004,
        paving,
    );
    ring_slab(
        &mut m,
        c,
        [g.bow, deck + 0.6],
        [-1.5, 1.5],
        [-0.3, 0.04],
        15,
        0.006,
        paving,
    );
    // the balcony between the columns, the ceiling and the roof over them
    let inner = g.ring - 0.56 * d;
    let bal_y = second - 0.45 * k;
    m.storey = 1;
    ring_slab(
        &mut m,
        c,
        [g.bow, inner],
        [-a_deck, a_deck],
        [bal_y - 0.28, bal_y],
        15,
        0.01,
        st,
    );
    m.storey = 2;
    ring_slab(
        &mut m,
        c,
        [g.bow - 0.2, g.ring + neck - po - 0.5],
        [-1.5, 1.5],
        [g.order_top + 0.005, g.order_top + 0.16],
        15,
        0.004,
        st,
    );
    m.storey = 3;
    ring_slab(
        &mut m,
        c,
        [0.5, g.ring - 0.1],
        [-1.5, 1.5],
        [g.cornice_top - 0.1, g.cornice_top - 0.02],
        9,
        0.004,
        Stuff::Lead,
    );
    let arc = |r: f64, y: f64, a0: f64, a1: f64| -> Vec<DVec3> {
        (0..=16)
            .map(|i| {
                let a = a0 + (a1 - a0) * f64::from(i) / 16.0;
                c + v3(r * a.sin(), y, r * a.cos())
            })
            .collect()
    };
    m.tint = 1.0;
    m.storey = 2;
    for i in 0..=6 {
        // one length per bay: the shaft of the column interrupts it below
        let a0 = if i == 0 { -a_deck } else { cols[i - 1] };
        let a1 = if i == 6 { a_deck } else { cols[i] };
        railing(
            &mut m,
            &arc(inner - 0.06, bal_y, a0, a1),
            1.02,
            Stuff::WroughtIron,
        );
        let e = 0.70 * d / g.ring;
        if i > 0 && i < 6 {
            m.storey = 1;
            railing(
                &mut m,
                &arc(g.ring + 0.1, g.floor, a0 + e, a1 - e),
                1.02,
                Stuff::WroughtIron,
            );
            m.storey = 2;
        }
    }
    m.tint = 0.0;
    // two curved stairs hugging the arches
    m.storey = 0;
    let (r0, r1) = (deck + 0.17, deck + 0.17 + 1.75);
    let steps = (g.floor / 0.162).round();
    let (at, ab) = (1.30, 0.42);
    let da = (at - ab) / steps;
    for side in [-1.0, 1.0] {
        for i in 0..steps as usize {
            let a = ab + da * i as f64;
            let y = g.floor * (i as f64 + 1.0) / steps;
            let (a0, a1) = if side > 0.0 {
                (a + 1e-4, a + da)
            } else {
                (-a - da, -a - 1e-4)
            };
            m.once(
                translate(
                    plan_solid(&sector(r0, r1, a0, a1, 2), &worn(-0.3, y - 0.05, 0.004)),
                    c,
                ),
                st,
            );
            m.once(
                translate(
                    plan_solid(
                        &sector(r0, r1 + 0.04, a0 - 0.002, a1 + 0.002, 2),
                        &worn(y - 0.05, y, 0.012),
                    ),
                    c,
                ),
                paving,
            );
        }
        // landing back to the porch
        let (a0, a1) = if side > 0.0 { (at, 1.62) } else { (-1.62, -at) };
        m.once(
            translate(
                plan_solid(
                    &sector(r0, r1 + 0.04, a0, a1, 6),
                    &worn(-0.3, g.floor, 0.012),
                ),
                c,
            ),
            st,
        );
        let mut hand: Vec<DVec3> = (0..=24)
            .map(|i| {
                let t = f64::from(i) / 24.0;
                let a = side * (ab + (at - ab) * t);
                c + v3(
                    (r1 - 0.05) * a.sin(),
                    g.floor * t + 0.02,
                    (r1 - 0.05) * a.cos(),
                )
            })
            .collect();
        hand.extend((1..=5).map(|i| {
            let a = side * (at + 0.06 * f64::from(i));
            c + v3((r1 - 0.05) * a.sin(), g.floor, (r1 - 0.05) * a.cos())
        }));
        m.tint = 1.0;
        railing(&mut m, &hand, 0.98, Stuff::WroughtIron);
        m.tint = 0.0;
    }

    // ---- north portico, built looking south and turned round ----
    let mut n = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let reach = (s.width_with_porticoes - s.width) * 0.565 - 0.695 * d;
    let bay = s.length * 0.0957;
    let px = bay * 1.5;
    let (z0, z1) = (hw, hw + reach);
    let run = Run::new(
        vec![
            v3(-px, g.floor, z0),
            v3(-px, g.floor, z1),
            v3(px, g.floor, z1),
            v3(px, g.floor, z0),
        ],
        false,
    );
    // walked anticlockwise: west side out, front, east side back
    let axes = vec![
        reach * 0.48,
        reach,
        reach + bay,
        reach + 2.0 * bay,
        reach + 3.0 * bay,
        2.0 * reach + 3.0 * bay - reach * 0.48,
    ];
    let top = colonnade(
        &mut n,
        &run,
        &ColonnadeSpec {
            column: col,
            axes: axes.clone(),
            triglyphs_between: 0,
            tall: 1.0,
            back: neck,
            stone: 2.4,
            crown: false,
        },
    );
    let low = g.north_lawn - 0.4;
    for a in axes {
        let (p, _) = run.at(a);
        let p = if (a - reach).abs() < 1e-6 {
            v3(-px, 0.0, z1)
        } else if (a - reach - 3.0 * bay).abs() < 1e-6 {
            v3(px, 0.0, z1)
        } else {
            p
        };
        let e = 0.74 * d;
        n.block(
            v3(p.x - e - 0.05, low, p.z - e - 0.05),
            v3(p.x + e + 0.05, g.north_lawn + 0.32, p.z + e + 0.05),
            0.02,
            st,
        );
        n.block(
            v3(p.x - e, g.north_lawn + 0.32, p.z - e),
            v3(p.x + e, g.floor, p.z + e),
            0.012,
            st,
        );
    }
    let half = px + neck;
    let ped = PedimentSpec {
        order: Order::Ionic,
        diameter: d,
        half,
        pitch: 0.27,
        front: z1 + neck,
        foot: top,
        back: 0.5,
        stone: 1.6,
        stuff: st,
    };
    pediment(&mut n, &ped);
    gable_roof(
        &mut n,
        &GableSpec {
            half: half + 0.45 * d,
            eaves: top,
            pitch: 0.27,
            from: z0,
            to: z1 + neck - 0.3,
            tile: v2(0.62, 2.0),
            thick: 0.02,
            antefixes: false,
            stuff: Stuff::Lead,
        },
    );
    n.block(
        v3(-px + 0.1, g.order_top + 0.3, z0),
        v3(px - 0.1, g.order_top + 0.5, z1 - 0.1),
        0.01,
        st,
    );
    let land = reach * 0.42;
    n.block(
        v3(-px - 0.4, low, z0 + 0.06),
        v3(px + 0.4, g.floor, z0 + land),
        0.015,
        paving,
    );
    let rise = g.floor - g.north_lawn - 0.06;
    let count = (rise / 0.16).round().max(2.0) as u32;
    flight(
        &mut n,
        v3(0.0, g.floor, z0 + land),
        2.0 * px - 2.2 * d,
        rise,
        count,
        0.31,
        paving,
    );
    merge(&mut m, &n, DVec3::ZERO, PI, 1);

    // ---- roof: deck behind the parapet, a set-back floor and a hipped roof ----
    m.storey = 3;
    let back = 4.3;
    let deck_y = g.cornice_top - 0.12;
    for i in 0..12 {
        let x = |i: usize| -hl + 0.5 + (s.length - 1.0) * i as f64 / 12.0;
        m.block(
            v3(x(i) + 0.002, deck_y - 0.35, -hw + 0.5),
            v3(x(i + 1) - 0.002, deck_y, hw - 0.5),
            0.01,
            Stuff::Lead,
        );
    }
    let eaves = g.cornice_top + (s.roof_south - g.cornice_top) * 0.44;
    let (ax, az) = (hl - back, hw - back);
    let attic = window_shapes(
        &mut m,
        &WindowSpec {
            width: 1.1,
            height: 1.0 * k,
            panes: [3, 1],
            surround: 0.0,
            hood: Hood::None,
            back: 0.12,
            stuff: st,
        },
    );
    for (f, e, long) in [
        (
            Face::Flat {
                origin: v3(0.0, 0.0, az),
                out: DVec3::Z,
            },
            ax,
            true,
        ),
        (
            Face::Flat {
                origin: v3(ax, 0.0, 0.0),
                out: DVec3::X,
            },
            az,
            false,
        ),
        (
            Face::Flat {
                origin: v3(0.0, 0.0, -az),
                out: DVec3::NEG_Z,
            },
            ax,
            true,
        ),
        (
            Face::Flat {
                origin: v3(-ax, 0.0, 0.0),
                out: DVec3::NEG_X,
            },
            az,
            false,
        ),
    ] {
        let n = (2.0 * e / 3.6).round().max(1.0);
        let us: Vec<f64> = (0..n as usize)
            .map(|i| -e + 2.0 * e * (i as f64 + 0.5) / n)
            .collect();
        let y = g.cornice_top + 0.30;
        let holes: Vec<Hole> = us.iter().map(|&u| hole(u, 1.1, y, 1.0 * k)).collect();
        let sp = if long { e } else { e - 0.4 };
        ashlar(
            &mut m,
            &mut blocks,
            &f,
            [-sp, sp],
            [deck_y, eaves],
            &holes,
            &AshlarSpec {
                thick: 0.4,
                ..ashlar_
            },
        );
        for u in us {
            attic.put(&mut m, &f, u, y);
        }
    }
    let gut = [
        v2(-0.35, 0.0),
        v2(0.05, 0.0),
        v2(0.10, 0.05),
        v2(0.28, 0.06),
        v2(0.28, 0.15),
        v2(0.33, 0.20),
        v2(0.33, 0.22),
        v2(-0.35, 0.22),
    ];
    m.once(
        sweep(
            &gut.iter().chain([&gut[0]]).copied().collect::<Vec<_>>(),
            &[
                v3(-ax, eaves, az),
                v3(ax, eaves, az),
                v3(ax, eaves, -az),
                v3(-ax, eaves, -az),
            ],
            DVec3::Y,
            true,
        ),
        st,
    );
    let y = eaves + 0.21;
    let o = 0.30;
    let rise = s.roof_south - y;
    let slope = (rise / (az + o)).atan().to_degrees();
    let plan: Vec<DVec2> = vec![
        v2(-ax - o, -az - o),
        v2(ax + o, -az - o),
        v2(ax + o, az + o),
        v2(-ax - o, az + o),
    ];
    if let Ok(roof) = sweep_roof(&[plan], &[(vec![vec![slope; 4]], rise + 1.0)]) {
        let spec = RoofCoverSpec {
            width: 0.50,
            length: 0.95,
            gauge: 0.42,
            thickness: 0.012,
            eave_overhang: 0.04,
            cap_wing: 0.12,
            min_slope_deg: 2.0,
            ..RoofCoverSpec::new(RoofCoverKind::Slate)
        };
        if let Ok(mut set) = cover_roof(&roof, &spec, 7) {
            // slates are laid from height 0
            set.instances.iter_mut().for_each(|i| i.m[2][3] += y as f32);
            set.backing
                .vertices
                .iter_mut()
                .for_each(|v| v.pos[2] += y as f32);
            m.bears = false;
            m.laid(
                set,
                |t| {
                    if matches!(t, crate::building_pieces::PieceTag::Slate) {
                        Stuff::Slate
                    } else {
                        Stuff::Lead
                    }
                },
                Stuff::Dark,
            );
            m.bears = true;
        }
    }
    for x in [-0.62, -0.30, 0.30, 0.62] {
        let (x, z) = (
            x * ax,
            if (x as f64).abs() > 0.5 {
                -0.18 * az
            } else {
                0.22 * az
            },
        );
        let (cw, cd, top) = (1.9, 0.95, s.roof_south + 1.55 * k);
        let n = 5;
        for i in 0..n {
            let y = |i: i32| g.cornice_top + (top - g.cornice_top) * f64::from(i) / f64::from(n);
            m.block(
                v3(x - cw * 0.5, y(i), z - cd * 0.5),
                v3(x + cw * 0.5, y(i + 1), z + cd * 0.5),
                0.008,
                st,
            );
        }
        m.once(
            shift_y(
                plan_solid(
                    &rect(cw * 0.5, cd * 0.5),
                    &[
                        v2(0.0, 0.0),
                        v2(0.05, 0.02),
                        v2(0.05, 0.08),
                        v2(0.11, 0.11),
                        v2(0.11, 0.20),
                        v2(0.09, 0.22),
                    ],
                ),
                v3(x, top, z),
            ),
            st,
        );
        let pot = m.shape(
            turned(
                &[
                    v2(0.0, 0.0),
                    v2(0.17, 0.0),
                    v2(0.16, 0.05),
                    v2(0.13, 0.08),
                    v2(0.12, 0.40),
                    v2(0.15, 0.43),
                    v2(0.15, 0.50),
                    v2(0.11, 0.52),
                    v2(0.10, 0.30),
                    v2(0.0, 0.30),
                ],
                18,
            ),
            Stuff::Terracotta,
        );
        for i in 0..4 {
            m.stand(pot, v3(x - 0.66 + 0.44 * f64::from(i), top + 0.215, z), 0.0);
        }
    }

    // ---- what fills the house, floor by floor ----
    m.bears = false;
    let t = thick + 0.02;
    for (i, (y0, y1)) in [(-0.4, plinth), (plinth, second), (second, deck_y - 0.36)]
        .into_iter()
        .enumerate()
    {
        m.storey = i as u16;
        m.block(
            v3(-hl + t, y0 + 0.002, -hw + t),
            v3(hl - t, y1, hw - t),
            0.001,
            Stuff::Dark,
        );
        m.once(
            translate(
                plan_solid(
                    &sector(0.2, g.bow - t, -a_wall, a_wall, 24),
                    &[v2(0.0, y0 + 0.002), v2(0.0, y1)],
                ),
                c,
            ),
            Stuff::Dark,
        );
    }
    m.storey = 3;
    m.block(
        v3(-ax + 0.42, deck_y, -az + 0.42),
        v3(ax - 0.42, eaves, az - 0.42),
        0.001,
        Stuff::Dark,
    );
    Ok(m)
}

fn translate(m: crate::building_pieces::PieceMesh, by: DVec3) -> crate::building_pieces::PieceMesh {
    crate::building_trim::shifted(m, by)
}
fn shift_y(m: crate::building_pieces::PieceMesh, by: DVec3) -> crate::building_pieces::PieceMesh {
    crate::building_trim::shifted(m, by)
}
fn shift(f: &Face, by: f64) -> Face {
    match *f {
        Face::Flat { origin, out } => Face::Flat {
            origin: origin + out * by,
            out,
        },
        Face::Arc {
            centre,
            radius,
            start,
        } => Face::Arc {
            centre,
            radius: radius + by,
            start,
        },
    }
}
