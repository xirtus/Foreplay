// SPDX-License-Identifier: MPL-2.0
//! The Lincoln Memorial (`foreplay-polyamour::dc_lincoln_memorial`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Published sizes (National Park Service building statistics; National Register nomination;
//! summarised in the Wikipedia article "Lincoln Memorial"): colonnade 189.7 by 118.5 ft, 99 ft
//! high; 36 fluted Doric columns 44 ft high and 7.5 ft across at the foot, two more in antis at
//! the entrance; a granite retaining wall 257 by 187 ft and 14 ft high round the terrace; 58 steps
//! from the chamber to the plaza; inside, two rows of four Ionic columns 50 ft high and 5.5 ft
//! across divide three chambers, the middle one 60 ft wide, 74 ft deep and 60 ft high; the
//! statue's pedestal 10 ft high, 16 ft wide and 17 ft deep on a platform 34.5 by 28 ft. The
//! depth of the walk round the walls, the wall thickness and the attic's mouldings are estimated
//! from photographs. The seated statue is in `dc_lincoln_statue`.
//! The entrance looks along +Z (east, to the Reflecting Pool). Y = 0 is the plaza round the terrace.

use crate::building_model::{BuildingModel, Storey, Stuff};
use crate::building_trim::{lathe, tube};
use crate::classical::{ClassicalError, Frame, Order, check_size, run_profile};
use crate::classical_column::{ColumnSpec, column_shapes, stand_column};
use crate::classical_run::{EntablatureSpec, Run, column_axes, entablature, press_stack};
use crate::classical_wall::{AshlarSpec, Blocks, Hole, flight};
use crate::dc_lincoln_statue::{SeatedSpec, seated_statue};
use crate::us_stone::*;
use bevy_math::{DMat3, DVec2, DVec3};
use std::f64::consts::{FRAC_PI_2, TAU};

const FT: f64 = 0.3048;

/// Sizes in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LincolnSpec {
    /// Stylobate under the colonnade, along X and along Z.
    pub length: f64,
    pub width: f64,
    /// Plaza to the top of the attic.
    pub height: f64,
    /// Columns along the long sides and the short sides, corners counted on both.
    pub long: u32,
    pub short: u32,
    pub column_height: f64,
    pub diameter: f64,
    /// Terrace inside its retaining wall.
    pub terrace: DVec2,
    pub terrace_height: f64,
    /// Steps from the plaza to the chamber floor.
    pub steps: u32,
    pub inner_height: f64,
    pub inner_diameter: f64,
    /// Middle chamber: width (X), depth (Z), height.
    pub chamber: DVec3,
    pub stuff: Stuff,
}

impl Default for LincolnSpec {
    fn default() -> Self {
        Self {
            length: 189.7 * FT,
            width: 118.5 * FT,
            height: 99.0 * FT,
            long: 12,
            short: 8,
            column_height: 44.0 * FT,
            diameter: 7.5 * FT,
            terrace: DVec2::new(257.0 * FT, 187.0 * FT),
            terrace_height: 14.0 * FT,
            steps: 58,
            inner_height: 50.0 * FT,
            inner_diameter: 5.5 * FT,
            chamber: DVec3::new(60.0 * FT, 60.0 * FT, 74.0 * FT),
            stuff: Stuff::Marble,
        }
    }
}

impl LincolnSpec {
    /// Chamber floor (the top of the stylobate) above the plaza.
    pub fn floor(&self) -> f64 {
        f64::from(self.steps) * 0.1524 * (self.height / (99.0 * FT))
    }
    /// Half extents of the cella walls, outside.
    pub fn cella(&self) -> DVec2 {
        let d = self.diameter;
        let walk = 2.75 * self.length / (189.7 * FT);
        DVec2::new(
            self.length * 0.5 - 0.535 * d - 0.5 * d - walk,
            self.width * 0.5 - 0.535 * d - 0.5 * d - walk,
        )
    }
    fn check(&self) -> Result<(), ClassicalError> {
        check_size("diameter", self.diameter, 0.5, 5.0)?;
        let d = self.diameter;
        crate::classical::check_count("long", self.long, 4, 30)?;
        crate::classical::check_count("short", self.short, 4, 30)?;
        check_size(
            "length",
            self.length,
            d * 1.9 * f64::from(self.long - 1),
            d * 6.0 * f64::from(self.long),
        )?;
        check_size(
            "width",
            self.width,
            d * 1.9 * f64::from(self.short - 1),
            d * 6.0 * f64::from(self.short),
        )?;
        check_size("column_height", self.column_height, 4.5 * d, 9.0 * d)?;
        check_size(
            "terrace.x",
            self.terrace.x,
            self.length + 4.0,
            self.length * 3.0,
        )?;
        check_size(
            "terrace.y",
            self.terrace.y,
            self.width + 4.0,
            self.width * 3.0,
        )?;
        check_size(
            "terrace_height",
            self.terrace_height,
            0.5,
            self.floor() - 1.0,
        )?;
        check_size("chamber.x", self.chamber.x, 4.0, self.cella().x * 1.2)?;
        check_size("chamber.z", self.chamber.z, 4.0, self.cella().y * 2.0 - 2.0)?;
        let cornice =
            self.floor() + self.column_height + Order::GreekDoric.canon().entablature() * d;
        check_size("height", self.height, cornice + 1.5, cornice + 12.0)?;
        check_size("inner_height", self.inner_height, 3.0, self.chamber.y)
    }
}

/// Builds the memorial on its terrace.
pub fn lincoln_memorial(s: &LincolnSpec) -> Result<BuildingModel, ClassicalError> {
    s.check()?;
    let (d, st) = (s.diameter, s.stuff);
    let k = s.height / (99.0 * FT);
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let mut b = Blocks::default();
    let floor = s.floor();
    let (hl, hw) = (s.length * 0.5, s.width * 0.5);
    let none: [Vec<Hole>; 4] = Default::default();

    // ---- terrace: granite retaining wall, earth fill, paving ----
    let t = s.terrace * 0.5;
    let granite = AshlarSpec {
        thick: 1.4 * k,
        course: 0.62 * k,
        length: 1.7 * k,
        edge: 0.03,
        stuff: Stuff::Granite,
    };
    let steps_w = 30.2 * k;
    let mut front = none.clone();
    front[0].push(Hole {
        u: [-steps_w * 0.5 - 2.6 * k, steps_w * 0.5 + 2.6 * k],
        y: [-0.6, s.terrace_height + 0.5],
    });
    rect_walls(
        &mut m,
        &mut b,
        t,
        [-0.6, s.terrace_height - 0.32 * k],
        &front,
        &granite,
    );
    // coping
    for (f, e) in rect_faces(t.x + 0.12, t.y + 0.12) {
        let (o, out) = match f {
            crate::classical_wall::Face::Flat { origin, out } => (origin, out),
            _ => unreachable!(),
        };
        let along = DVec3::Y.cross(out);
        let n = (2.0 * e / (2.2 * k)).round().max(1.0) as usize;
        for i in 0..n {
            let (u0, u1) = (
                -e + 2.0 * e * i as f64 / n as f64,
                -e + 2.0 * e * (i + 1) as f64 / n as f64,
            );
            let mid = (u0 + u1) * 0.5;
            if out.z > 0.5 && mid.abs() < steps_w * 0.5 + 2.6 * k {
                continue;
            }
            let c = o + along * mid - out * 0.6;
            let half =
                along.abs() * ((u1 - u0) * 0.5 - 0.002) + out.abs() * 0.75 + DVec3::Y * 0.16 * k;
            let y = s.terrace_height - 0.16 * k;
            blocks(
                &mut m,
                c + DVec3::Y * y - half,
                c + DVec3::Y * y + half,
                DVec3::splat(3.0),
                0.02,
                Stuff::Granite,
            );
        }
    }
    // the terrace's fill, in cells as a wrecker digs it
    blocks(
        &mut m,
        v3(-t.x + 1.45 * k, -0.6, -t.y + 1.45 * k),
        v3(t.x - 1.45 * k, s.terrace_height - 0.42 * k, t.y - 1.45 * k),
        DVec3::splat(9.0),
        0.05,
        Stuff::Earth,
    );
    // terrace paving outside the podium
    let ty = [s.terrace_height - 0.42 * k, s.terrace_height - 0.02];
    let pod = DVec2::new(hl + 1.2 * k, hw + 1.2 * k);
    for (lo, hi) in [
        (v2(-t.x + 1.45, -t.y + 1.45), v2(t.x - 1.45, -pod.y)),
        (v2(-t.x + 1.45, pod.y), v2(t.x - 1.45, t.y - 1.45)),
        (v2(-t.x + 1.45, -pod.y), v2(-pod.x, pod.y)),
        (v2(pod.x, -pod.y), v2(t.x - 1.45, pod.y)),
    ] {
        slabs(&mut m, lo, hi, ty, 2.4 * k, 0.012, Stuff::Paving);
    }

    // ---- podium and three steps round the colonnade ----
    let podium = AshlarSpec {
        thick: 1.6 * k,
        course: 0.58 * k,
        length: 1.9 * k,
        edge: 0.008,
        stuff: st,
    };
    let rise = 0.30 * k;
    let base_top = floor - 3.0 * rise;
    let mut hole = none.clone();
    hole[0].push(Hole {
        u: [-steps_w * 0.5, steps_w * 0.5],
        y: [s.terrace_height - 0.6, floor + 1.0],
    });
    rect_walls(
        &mut m,
        &mut b,
        pod,
        [s.terrace_height - 0.6, base_top],
        &hole,
        &podium,
    );
    for i in 0..3 {
        let g = 0.45 * k * f64::from(2 - i);
        let spec = AshlarSpec {
            thick: 1.2 * k,
            course: rise,
            length: 2.0 * k,
            edge: 0.01,
            stuff: st,
        };
        let y0 = base_top + rise * f64::from(i);
        rect_walls(
            &mut m,
            &mut b,
            v2(hl + g, hw + g),
            [y0, y0 + rise],
            &hole,
            &spec,
        );
    }
    // the concrete under the hall, carried down to rock
    blocks(
        &mut m,
        v3(-pod.x + 1.6 * k, s.terrace_height - 0.6, -pod.y + 1.6 * k),
        v3(pod.x - 1.6 * k, floor - 0.5 * k, pod.y - 1.6 * k),
        DVec3::splat(9.0),
        0.02,
        Stuff::Concrete,
    );
    // pink Tennessee marble underfoot
    m.tint = 0.97;
    slabs(
        &mut m,
        v2(-hl + 1.2 * k, -hw + 1.2 * k),
        v2(hl - 1.2 * k, hw - 1.2 * k),
        [floor - 0.5 * k, floor],
        1.9 * k,
        0.006,
        st,
    );
    m.tint = 0.0;

    // ---- the great steps: plaza to terrace, landing between buttresses, terrace to the floor ----
    let tread = 0.40 * k;
    let upper = ((floor - s.terrace_height) / 0.1524 / k).round().max(2.0) as u32;
    let lower = s.steps.saturating_sub(upper).max(2);
    let z1 = hw + 0.9 * k;
    flight(
        &mut m,
        v3(0.0, floor, z1),
        steps_w,
        floor - s.terrace_height + 0.4,
        upper,
        tread,
        st,
    );
    let land0 = z1 + tread * f64::from(upper - 1);
    let land1 = land0 + 7.2 * k;
    blocks(
        &mut m,
        v3(-steps_w * 0.5 - 2.6 * k, -0.6, land0),
        v3(steps_w * 0.5 + 2.6 * k, s.terrace_height, land1),
        DVec3::splat(3.0),
        0.02,
        Stuff::Granite,
    );
    m.bears = false;
    flight(
        &mut m,
        v3(0.0, s.terrace_height, land1),
        steps_w,
        s.terrace_height + 0.6,
        lower,
        tread,
        Stuff::Granite,
    );
    m.bears = true;
    // buttresses with their marble tripods
    let foot = land1 + tread * f64::from(lower - 1);
    for e in [-1.0, 1.0] {
        let x = e * (steps_w * 0.5 + 1.3 * k);
        blocks(
            &mut m,
            v3(x - 1.3 * k, -0.6, t.y - 0.2),
            v3(x + 1.3 * k, s.terrace_height + 0.5 * k, foot - 2.0 * k),
            DVec3::splat(3.0),
            0.03,
            Stuff::Granite,
        );
        m.block(
            v3(x - 1.45 * k, s.terrace_height + 0.5 * k, land1 - 3.2 * k),
            v3(x + 1.45 * k, s.terrace_height + 0.85 * k, land1 + 0.2 * k),
            0.02,
            Stuff::Granite,
        );
        tripod(
            &mut m,
            v3(x, s.terrace_height + 0.85 * k, land1 - 1.5 * k),
            11.0 * FT * k,
        );
    }

    // ---- peristyle: 36 Doric columns and an entablature with a plain frieze ----
    let e = 0.535 * d;
    let (ax, az) = (hl - e, hw - e);
    let pts = rect_run(ax, az, floor);
    let axes = rect_axes(ax, az, s.long, s.short, 0.12 * d);
    let column = ColumnSpec {
        height: Some(s.column_height),
        ..ColumnSpec::new(Order::GreekDoric, d, st)
    };
    let neck = d * 0.5 * Order::GreekDoric.canon().top;
    let cornice = columns_with_plain_frieze(
        &mut m,
        &pts,
        true,
        &axes,
        &column,
        1.0,
        neck + 0.9 * k,
        2.2 * k,
    );
    let c = Order::GreekDoric.canon();
    let ceil = floor + s.column_height + c.architrave * d;
    // double wreaths on the frieze between the columns, where the state names are cut over them
    let run = Run::new(pts.clone(), true);
    let ring = lathe(
        &(0..=16)
            .map(|i| {
                let a = TAU * f64::from(i) / 16.0;
                v2(0.36 * k + 0.075 * k * a.cos(), 0.075 * k * a.sin())
            })
            .collect::<Vec<_>>(),
        DVec3::ZERO,
        28,
    );
    let wreath = m.shape(ring, st);
    let mut sorted = axes.clone();
    sorted.push(run.length());
    m.bears = false;
    for w in sorted.windows(2) {
        let (p, o) = run.at((w[0] + w[1]) * 0.5);
        let y = s.column_height + c.architrave * d + c.frieze * d * 0.5;
        let turn = DMat3::from_rotation_y(o.x.atan2(o.z)) * DMat3::from_rotation_x(FRAC_PI_2);
        for dx in [-0.42 * k, 0.42 * k] {
            let side = DVec3::Y.cross(o) * dx;
            m.place(
                wreath,
                p + o * (neck + 0.05) + side + DVec3::Y * y,
                turn,
                DVec3::ONE,
            );
        }
    }
    m.bears = true;

    // ---- cella: walls through to the attic, open front with two columns in antis ----
    let cella = s.cella();
    // Colorado Yule marble outside, Indiana limestone lining the hall
    let wall = AshlarSpec {
        thick: 0.9 * k,
        course: 0.61 * k,
        length: 1.5 * k,
        edge: 0.004,
        stuff: st,
    };
    let lining = AshlarSpec {
        thick: 0.6 * k,
        stuff: Stuff::Limestone,
        ..wall
    };
    let attic_top = s.height - 0.8 * k;
    let opening = 4.0 * (ax / f64::from(s.long - 1));
    let mut door = none.clone();
    door[0].push(Hole {
        u: [-opening * 0.5, opening * 0.5],
        y: [floor, ceil],
    });
    rect_walls(&mut m, &mut b, cella, [floor, attic_top], &door, &wall);
    // indoor stone is clean (tint 1)
    m.tint = 1.0;
    rect_walls(
        &mut m,
        &mut b,
        cella - DVec2::splat(wall.thick + 0.002),
        [floor, attic_top],
        &door,
        &lining,
    );
    m.tint = 0.0;
    m.storeys.push(Storey {
        outline: vec![
            v2(-cella.x + wall.thick, -cella.y + wall.thick),
            v2(cella.x - wall.thick, -cella.y + wall.thick),
            v2(cella.x - wall.thick, cella.y - wall.thick),
            v2(-cella.x + wall.thick, cella.y - wall.thick),
        ],
        holes: vec![],
        elevation: floor,
        height: s.chamber.y,
    });
    let anta = ColumnSpec {
        height: Some(s.column_height),
        ..column
    };
    let cs = column_shapes(&mut m, &anta);
    for x in [-opening / 6.0, opening / 6.0] {
        let ids = stand_column(
            &mut m,
            &cs,
            v3(x, floor, cella.y - wall.thick * 0.5),
            0.0,
            DVec3::ONE,
        );
        press_stack(&mut m, &ids);
    }
    // ceiling of the walk round the cella and the roof over it
    let walk_slab = |m: &mut BuildingModel, lo: DVec2, hi: DVec2| {
        slabs(
            m,
            lo,
            hi,
            [ceil + 0.004, ceil + 0.45 * k],
            2.5 * k,
            0.01,
            st,
        );
        slabs(
            m,
            lo,
            hi,
            [cornice - 0.35 * k, cornice - 0.05],
            3.0 * k,
            0.01,
            Stuff::Lead,
        );
    };
    let i = v2(ax - neck - 0.002, az - neck - 0.002);
    walk_slab(&mut m, v2(-i.x, cella.y), v2(i.x, i.y));
    walk_slab(&mut m, v2(-i.x, -i.y), v2(i.x, -cella.y));
    walk_slab(&mut m, v2(-i.x, -cella.y), v2(-cella.x, cella.y));
    walk_slab(&mut m, v2(cella.x, -cella.y), v2(i.x, cella.y));

    // ---- attic: cornice at the top, garlands hung from eagles ----
    let attic = Run::new(rect_run(cella.x, cella.y, attic_top), true);
    let p = [
        v2(-1.2, 0.0),
        v2(0.0, 0.0),
        v2(0.05, 0.04),
        v2(0.08, 0.14),
        v2(0.14, 0.20),
        v2(0.38, 0.26),
        v2(0.40, 0.44),
        v2(0.52, 0.52),
        v2(0.58, 0.62),
        v2(0.60, 0.74),
        v2(0.55, 0.78),
        v2(0.0, 0.80),
        v2(-1.2, 0.80),
    ]
    .map(|q| q * k);
    for (a, c2) in attic.stones(2.0 * k, &[]) {
        let f: Vec<Frame> = attic.frames(a + 0.001, c2 - 0.001);
        m.once(run_profile(&p, &f, false), st);
    }
    let low = Run::new(rect_run(cella.x, cella.y, cornice + 0.05), true);
    let plinth = [
        v2(-1.0, 0.0),
        v2(0.12, 0.0),
        v2(0.12, 0.30),
        v2(0.06, 0.36),
        v2(0.0, 0.40),
        v2(-1.0, 0.40),
    ]
    .map(|q| q * k);
    for (a, c2) in low.stones(2.0 * k, &[]) {
        m.once(
            run_profile(&plinth, &low.frames(a + 0.001, c2 - 0.001), false),
            st,
        );
    }
    let g_y = (cornice + attic_top) * 0.5 + 0.35 * k;
    let n = 48;
    let l = attic.length();
    let eagle = m.shape(
        crate::building_trim::soft_box(
            v3(-0.32, -0.42, -0.14) * k,
            v3(0.32, 0.42, 0.14) * k,
            0.06 * k,
        ),
        st,
    );
    m.bears = false;
    for i in 0..n {
        let (a0, a1) = (
            l * f64::from(i) / f64::from(n),
            l * f64::from(i + 1) / f64::from(n),
        );
        let (p0, o0) = attic.at(a0 + 0.35 * k);
        let (p1, _) = attic.at(a1 - 0.35 * k);
        let (pe, oe) = attic.at(a0);
        m.stand(
            eagle,
            pe + oe * 0.16 * k + DVec3::Y * (g_y - attic_top),
            oe.x.atan2(oe.z),
        );
        let path: Vec<DVec3> = (0..=10)
            .map(|j| {
                let t = f64::from(j) / 10.0;
                p0.lerp(p1, t)
                    + o0 * 0.17 * k
                    + DVec3::Y * (g_y - attic_top - 0.65 * k * (1.0 - (2.0 * t - 1.0).powi(2)))
            })
            .collect();
        m.once(tube(&path, 0.15 * k, 10), st);
    }
    m.bears = true;
    // flat roof with the skylight over the chambers
    let r = cella - wall.thick + 0.002;
    // the ceiling: thin panels of Alabama marble between the bronze girders
    slabs(
        &mut m,
        -r,
        r,
        [floor + s.chamber.y + 0.002, floor + s.chamber.y + 0.6 * k],
        3.0 * k,
        0.01,
        st,
    );
    slabs(
        &mut m,
        -r,
        r,
        [attic_top - 0.5 * k, attic_top - 0.2 * k],
        3.0 * k,
        0.01,
        Stuff::Lead,
    );

    // ---- inside: two rows of Ionic columns, marble beams and bronze girders of the ceiling ----
    m.tint = 1.0;
    let inner = ColumnSpec {
        height: Some(s.inner_height),
        swag: false,
        ..ColumnSpec::new(Order::Ionic, s.inner_diameter, Stuff::Limestone)
    };
    let ic = Order::Ionic.canon();
    let tall =
        ((s.chamber.y - s.inner_height) / (ic.entablature() * s.inner_diameter)).clamp(0.5, 1.2);
    let dz = r.y - 1.6 * k;
    for side in [-1.0, 1.0] {
        let x = side * (s.chamber.x * 0.5 + s.inner_diameter * 0.5);
        let line = vec![v3(x, floor, dz), v3(x, floor, -dz)];
        let ax = column_axes(4, 2.0 * dz, 0.0);
        let ax: Vec<f64> = ax
            .iter()
            .map(|a| a * (2.0 * dz - 3.2 * k) / (2.0 * dz) + 1.6 * k)
            .collect();
        let shapes = column_shapes(&mut m, &inner);
        for a in &ax {
            let ids = stand_column(
                &mut m,
                &shapes,
                v3(x, floor, dz - a),
                FRAC_PI_2 * side,
                DVec3::ONE,
            );
            press_stack(&mut m, &ids);
        }
        let up = Run::new(
            line.iter().map(|p| *p + DVec3::Y * shapes.height).collect(),
            false,
        );
        entablature(
            &mut m,
            &up,
            &EntablatureSpec {
                order: Order::Ionic,
                diameter: s.inner_diameter,
                tall,
                face: shapes.neck,
                back: shapes.neck,
                stone: 2.4 * k,
                bearings: ax.clone(),
                triglyphs: vec![],
                crown: true,
                stuff: Stuff::Limestone,
            },
        );
    }
    m.tint = 0.0;
    let ceiling = floor + s.chamber.y;
    let mut x = -r.x;
    m.bears = true;
    while x < r.x - 0.5 {
        m.block(
            v3(x + 0.002, ceiling - 0.55 * k, -r.y),
            v3(x + 0.35 * k, ceiling, r.y),
            0.01,
            Stuff::Bronze,
        );
        x += 3.0 * k;
    }
    // the statue's platform and pedestal at the back of the middle chamber
    let back = -r.y + 1.2 * k;
    blocks(
        &mut m,
        v3(-34.5 * FT * k * 0.5, floor, back),
        v3(
            34.5 * FT * k * 0.5,
            floor + 6.5 * 0.0254 * k,
            back + 28.0 * FT * k,
        ),
        DVec3::splat(3.0),
        0.01,
        Stuff::Marble,
    );
    let pz = back + 28.0 * FT * k * 0.5;
    m.block(
        v3(
            -16.0 * FT * k * 0.5,
            floor + 6.5 * 0.0254 * k,
            pz - 17.0 * FT * k * 0.5,
        ),
        v3(
            16.0 * FT * k * 0.5,
            floor + 6.5 * 0.0254 * k + 10.0 * FT * k,
            pz + 17.0 * FT * k * 0.5,
        ),
        0.02,
        Stuff::Marble,
    );
    // the seated statue on its plinth
    let statue = SeatedSpec {
        height: SeatedSpec::default().height * k,
        chair: SeatedSpec::default().chair * k,
        plinth: SeatedSpec::default().plinth * k,
        ..SeatedSpec::default()
    };
    if let Ok(mut st) = seated_statue(&statue) {
        // statuary white Georgia marble, kept clean indoors (tint 1)
        for p in &mut st.pieces {
            p.tint = 1.0;
        }
        m.append(
            &st,
            v3(0.0, floor + 6.5 * 0.0254 * k + 10.0 * FT * k, pz),
            0.0,
        );
    }
    inscriptions(&mut m, r, floor, k);
    seal_model(&mut m);
    // the terrace and the hall
    storeys(&mut m, &[floor]);
    Ok(m)
}

/// Marble tripod with a shallow bowl, `h` high.
fn tripod(m: &mut BuildingModel, at: DVec3, h: f64) {
    let bowl = [
        v2(0.0, 0.0),
        v2(0.42, 0.0),
        v2(0.40, 0.05),
        v2(0.22, 0.10),
        v2(0.20, 0.30),
        v2(0.32, 0.36),
        v2(0.30, 0.40),
        v2(0.18, 0.44),
        v2(0.16, 0.62),
        v2(0.48, 0.72),
        v2(0.62, 0.86),
        v2(0.66, 0.95),
        v2(0.58, 1.0),
        v2(0.0, 0.96),
    ]
    .map(|p| p * h);
    m.once(lathe(&bowl, at, 36), Stuff::Marble);
    for i in 0..3 {
        let a = TAU * f64::from(i) / 3.0;
        let d = v3(a.sin(), 0.0, a.cos());
        let leg = [
            at + d * 0.40 * h,
            at + d * 0.46 * h + DVec3::Y * 0.4 * h,
            at + d * 0.62 * h + DVec3::Y * 0.86 * h,
        ];
        m.once(tube(&leg, 0.045 * h, 10), Stuff::Marble);
    }
}

/// The two addresses cut into the end walls of the side chambers and the epitaph over the statue.
fn inscriptions(m: &mut BuildingModel, r: DVec2, floor: f64, k: f64) {
    use crate::us_letters::{cut_line, text_width, wrap};
    let gettysburg = include_str!("text/gettysburg.txt").trim();
    let second = include_str!("text/second_inaugural.txt").trim();
    // three columns between the pilasters of each end wall, the text filling them
    let col = 4.3 * k;
    let gap = 0.9 * k;
    let (y0, y1) = (floor + 2.4 * k, floor + 8.6 * k);
    for (side, text) in [(1.0, gettysburg), (-1.0, second)] {
        let out = DVec3::new(-side, 0.0, 0.0);
        let right = DVec3::new(0.0, 0.0, side);
        // cap height so the text just fills three columns: lines * 1.7 cap = height
        let total = text_width(text);
        let cap = ((y1 - y0) * 3.0 * col / (total * 1.7 * 1.08)).sqrt();
        let lines = wrap(text, col / cap);
        let per = lines.len().div_ceil(3);
        let face = side * (r.x - 0.002);
        for (i, line) in lines.iter().enumerate() {
            let c = (i / per) as f64 - 1.0;
            let row = (i % per) as f64;
            let at = DVec3::new(face, y1 - cap * (1.0 + 1.7 * row), c * (col + gap) * side);
            // justified like the cut text: the line's own width scaled to the column
            let w = text_width(line) * cap;
            let mut mesh = cut_line(line, at, out, right, cap, cap * 0.05);
            if i % per != per - 1 && i != lines.len() - 1 && w > col * 0.7 {
                let s = col / w;
                for v in &mut mesh.vertices {
                    let z = f64::from(v.pos[2]) - at.z;
                    v.pos[2] = (at.z + z * s) as f32;
                }
            }
            m.once(mesh, Stuff::Lead);
        }
    }
    // over the statue
    let epitaph = [
        "IN THIS TEMPLE",
        "AS IN THE HEARTS OF THE PEOPLE",
        "FOR WHOM HE SAVED THE UNION",
        "THE MEMORY OF ABRAHAM LINCOLN",
        "IS ENSHRINED FOREVER",
    ];
    let cap = 0.30 * k;
    for (i, line) in epitaph.iter().enumerate() {
        let at = DVec3::new(0.0, floor + 15.6 * k - cap * 1.7 * i as f64, -r.y + 0.002);
        m.once(
            cut_line(line, at, DVec3::Z, DVec3::X, cap, cap * 0.05),
            Stuff::Lead,
        );
    }
}
