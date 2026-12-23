// SPDX-License-Identifier: MPL-2.0
//! The United States Capitol, Washington (`foreplay-polyamour::dc_capitol`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Published facts (Architect of the Capitol, "Dome by the numbers" and "Capitol Building"):
//! the building is 751 ft 4 in long and about 350 ft deep; 288 ft from the East Front Plaza to
//! the top of the Statue of Freedom; the dome is 135 ft across outside and 96 ft inside; 36
//! hollow cast-iron Corinthian columns in the peristyle, 36 windows each in the peristyle, the
//! second storey and the cupola, 12 columns in the tholos, whose balcony is 210 ft up; the
//! cupola's iron shell rests on 36 ribs; Freedom is 19 ft 6 in of bronze on an 18 ft 6 in
//! pedestal. The iron is painted to match the stone. The sizes of the storeys, porticoes and
//! wings below the dome are read from Thomas U. Walter's elevations and photographs.
//!
//! Plan: the central building of 1793-1829 with the rotunda (its middle at the origin), the
//! House (south, -X) and Senate (north, +X) extensions of 1851-1868 joined by short
//! corridors. The East Front looks along +Z. Y = 0 is the East Front Plaza.

use crate::building_model::{BuildingModel, Stuff};
use crate::building_trim::{lathe, tube};
use crate::classical::{ClassicalError, Order, check_size};
use crate::classical_column::{ColumnSpec, column_shapes, stand_column};
use crate::classical_run::{
    BalustradeSpec, GableSpec, PedimentSpec, Run, balustrade, column_axes, gable_roof, pediment,
    press_stack,
};
use crate::classical_wall::{AshlarSpec, Blocks, Face, Hole, flight, railing, ring_slab};
use crate::dc_supreme_court::{crown, pilasters, wall, windows};
use crate::dome_kit::{
    Cover, DomeForm, DomeProfile, DrumSpec, DrumWindow, Finial, LanternSpec, Lucarne, Opening,
    PeristyleSpec, RibSpec, ShellSpec, drum, lantern, peristyle, ring_cornice, ring_moulding,
    shell,
};
use crate::nyc_liberty_figure::{FigureSpec, plates, robed_figure};
use crate::us_stone::*;
use bevy_math::{DVec2, DVec3};
use foreplay_people::PoseSpec;
use std::f64::consts::{FRAC_PI_2, TAU};

const FT: f64 = 0.3048;
const Y: [f32; 3] = [0.0, 1.0, 0.0];
const Z: [f32; 3] = [0.0, 0.0, 1.0];

/// Sizes in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CapitolSpec {
    /// North to south (X).
    pub length: f64,
    /// East Front Plaza to the top of Freedom.
    pub height: f64,
    /// Outside, over the peristyle.
    pub dome_diameter: f64,
    /// Columns of the peristyle, windows of each ring, ribs of the cupola.
    pub columns: u32,
    /// The rusticated ground storey under the order.
    pub basement: f64,
    /// The great Corinthian order of the fronts.
    pub column_height: f64,
    pub diameter: f64,
    pub stuff: Stuff,
    /// The dome's iron, painted.
    pub iron: Stuff,
}

impl Default for CapitolSpec {
    fn default() -> Self {
        Self {
            length: 751.33 * FT,
            height: 288.0 * FT,
            dome_diameter: 135.0 * FT,
            columns: 36,
            basement: 22.0 * FT,
            column_height: 30.0 * FT,
            diameter: 3.0 * FT,
            stuff: Stuff::Marble,
            iron: Stuff::CastIron,
        }
    }
}

impl CapitolSpec {
    fn k(&self) -> f64 {
        self.height / (288.0 * FT)
    }
    fn check(&self) -> Result<(), ClassicalError> {
        let k = self.k();
        check_size("height", self.height, 20.0, 200.0)?;
        check_size("length", self.length, 600.0 * FT * k, 900.0 * FT * k)?;
        check_size(
            "dome_diameter",
            self.dome_diameter,
            110.0 * FT * k,
            150.0 * FT * k,
        )?;
        check_size("diameter", self.diameter, 2.2 * FT * k, 4.0 * FT * k)?;
        check_size(
            "column_height",
            self.column_height,
            8.5 * self.diameter,
            11.0 * self.diameter,
        )?;
        check_size("basement", self.basement, 12.0 * FT * k, 30.0 * FT * k)?;
        if !(24..=48).contains(&self.columns) || self.columns % 4 != 0 {
            return Err(ClassicalError::Count {
                what: "columns",
                value: self.columns,
                min: 24,
                max: 48,
            });
        }
        Ok(())
    }
}

/// Sashes in each opening of a face: dark glass behind a painted frame and a glazing bar.
fn glass(m: &mut BuildingModel, origin: DVec3, out: DVec3, holes: &[Hole], depth: f64) {
    let t = DVec3::Y.cross(out);
    m.bears = false;
    for h in holes {
        let a = origin + t * h.u[0] - out * depth;
        let b = origin + t * h.u[1] - out * (depth + 0.06);
        let (lo, hi) = (a.min(b), a.max(b));
        m.block(
            DVec3::new(lo.x, h.y[0], lo.z),
            DVec3::new(hi.x, h.y[1], hi.z),
            0.004,
            Stuff::Glass,
        );
        let c = (a + b) * 0.5;
        let p0 = c - t * 0.06 + out * 0.03;
        let p1 = c + t * 0.06 + out * 0.08;
        m.block(
            DVec3::new(p0.x.min(p1.x), h.y[0], p0.z.min(p1.z)),
            DVec3::new(p0.x.max(p1.x), h.y[1], p0.z.max(p1.z)),
            0.004,
            Stuff::PaintedWood,
        );
    }
    m.bears = true;
}

/// One block of the fronts round `c`, half sizes `h`: rusticated ground storey, two rows of
/// windows between pilasters, entablature, roof and balustrade.
/// `rotunda`: the outer radius of the round hall about the dome's axis, left open above the crypt.
fn block(
    m: &mut BuildingModel,
    b: &mut Blocks,
    s: &CapitolSpec,
    c: DVec2,
    h: DVec2,
    ends: bool,
    rotunda: Option<f64>,
) {
    let k = s.k();
    let f = |x: f64| x * FT * k;
    let st = s.stuff;
    let d = s.diameter;
    let g = s.basement;
    let top = g + s.column_height;
    let ent = Order::Corinthian.canon().entablature() * d;
    let foot = -f(4.0);
    let outer = AshlarSpec {
        thick: f(3.0),
        course: f(3.6),
        length: f(14.0),
        edge: 0.012,
        stuff: st,
    };
    let rust = AshlarSpec {
        edge: 0.045,
        course: f(4.2),
        ..outer
    };
    let bay = f(16.0);
    let low = [[f(4.0), g - f(5.0)]];
    let main = [g + f(4.0), g + f(17.5)];
    let attic = [g + f(21.5), g + f(26.5)];
    let o = DVec3::new(c.x, 0.0, c.y);
    for (i, (face, half)) in rect_faces(h.x, h.y).into_iter().enumerate() {
        let Face::Flat { origin, out } = face else {
            continue;
        };
        if i % 2 == 1 && !ends {
            continue;
        }
        let half = if i % 2 == 0 { half } else { half - outer.thick };
        let at = o + origin;
        let t = DVec3::Y.cross(out);
        let (lh, _) = windows(half, bay, f(4.5), &low);
        wall(m, b, at, out, half, [foot, g], &lh, &rust);
        glass(m, at, out, &lh, rust.thick * 0.55);
        let (uh, piers) = windows(half, bay, f(5.5), &[main, attic]);
        wall(m, b, at, out, half, [g, top], &uh, &outer);
        glass(m, at, out, &uh, outer.thick * 0.55);
        pilasters(m, at, out, &piers, [g, top], d * 0.95, st);
        // cornices over and sills under the tall windows, so the front throws shadows
        let shelf = |m: &mut BuildingModel, u: [f64; 2], y: [f64; 2], deep: f64| {
            let a = at + t * u[0] - out * 0.05;
            let bb = at + t * u[1] + out * deep;
            m.block(
                DVec3::new(a.x.min(bb.x), y[0], a.z.min(bb.z)),
                DVec3::new(a.x.max(bb.x), y[1], a.z.max(bb.z)),
                0.02,
                st,
            );
        };
        for w in uh.iter().filter(|w| (w.y[0] - main[0]).abs() < 0.01) {
            shelf(
                m,
                [w.u[0] - f(1.0), w.u[1] + f(1.0)],
                [w.y[1] + 0.02, w.y[1] + f(1.6)],
                f(1.1),
            );
            shelf(
                m,
                [w.u[0] - f(0.5), w.u[1] + f(0.5)],
                [w.y[0] - f(0.6), w.y[0]],
                f(0.7),
            );
        }
        // band between the ground storey and the order
        shelf(
            m,
            [-half - 0.02, half + 0.02],
            [g - f(1.2), g + 0.02],
            f(1.0),
        );
    }
    if ends {
        crown(
            m,
            rect_run(h.x, h.y, top).into_iter().map(|p| p + o).collect(),
            true,
            Order::Corinthian,
            d,
            0.0,
            st,
        );
    } else {
        for z in [h.y, -h.y] {
            crown(
                m,
                vec![
                    o + v3(-h.x * z.signum(), top, z),
                    o + v3(h.x * z.signum(), top, z),
                ],
                false,
                Order::Corinthian,
                d,
                0.0,
                st,
            );
        }
    }
    // roof inside the parapet, and dark rooms behind the windows
    let lo = c - h + outer.thick;
    let hi = c + h - outer.thick;
    let bays = ((hi - lo) / f(30.0)).round().max(DVec2::ONE);
    slab_bays(
        m,
        lo,
        hi,
        bays,
        [top + ent - f(2.0), top + ent - f(1.0)],
        Stuff::Lead,
        rotunda.map(|r| (DVec2::ZERO, r)),
    );
    // brick floors on brick piers behind the windows: the ground storey, the principal floor,
    // the attic floor and the roof deck under the lead
    frame(
        m,
        lo,
        hi,
        &[foot, g, g + f(20.0), top + ent - f(2.0)],
        f(1.2),
        f(26.0),
        f(2.5),
        foot,
        Stuff::Brick,
        true,
        rotunda.map(|r| (DVec2::ZERO, r)),
    );
    let runs = if ends {
        vec![Run::new(
            rect_run(h.x - f(1.2), h.y - f(1.2), top + ent)
                .into_iter()
                .map(|p| p + o)
                .collect(),
            true,
        )]
    } else {
        [h.y, -h.y]
            .map(|z| {
                let z = z - z.signum() * f(1.2);
                Run::new(
                    vec![
                        o + v3(-h.x * z.signum(), top + ent, z),
                        o + v3(h.x * z.signum(), top + ent, z),
                    ],
                    false,
                )
            })
            .to_vec()
    };
    for run in runs {
        let l = run.length();
        let n = (l / bay).round().max(2.0) as usize;
        let posts: Vec<f64> = (0..=n)
            .map(|i| l * i as f64 / n as f64)
            .filter(|x| ends || (*x > 0.3 && *x < l - 0.3))
            .collect();
        balustrade(
            m,
            &run,
            &posts,
            &BalustradeSpec {
                pitch: f(4.5) * 0.3,
                ..BalustradeSpec::new(f(4.5), st)
            },
        );
    }
}

/// A pedimented portico `n` columns wide and `rows` deep before the wall at `wall_z`, centred on
/// `cx`, on a podium the height of the ground storey with a flight down to the plaza.
#[allow(clippy::too_many_arguments)]
fn portico(
    m: &mut BuildingModel,
    s: &CapitolSpec,
    cx: f64,
    wall_z: f64,
    n: usize,
    rows: usize,
    sculpture: bool,
    stairs: bool,
) -> f64 {
    let k = s.k();
    let f = |x: f64| x * FT * k;
    let st = s.stuff;
    let d = s.diameter;
    let g = s.basement;
    let pitch = 2.75 * d;
    let half = pitch * (n - 1) as f64 * 0.5;
    let front = wall_z + pitch * rows as f64 + 0.6 * d;
    let mut p = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let col = ColumnSpec {
        order: Order::Corinthian,
        diameter: d,
        height: Some(s.column_height),
        fluted: true,
        swag: false,
        stuff: st,
    };
    let shapes = column_shapes(&mut p, &col);
    let (h, neck) = (shapes.height, shapes.neck);
    let ent = Order::Corinthian.canon().entablature() * d;
    let cornice = g + h + ent;
    // podium, floor and the flight
    let edge = half + 1.3 * d;
    let mut b = Blocks::default();
    let rust = AshlarSpec {
        thick: f(3.0),
        course: f(3.6),
        length: f(12.0),
        edge: 0.045,
        stuff: st,
    };
    let mut holes: [Vec<Hole>; 4] = Default::default();
    let stair = 2.0 * half - 2.0 * d;
    if stairs {
        holes[0].push(Hole {
            u: [-stair * 0.5, stair * 0.5],
            y: [-f(4.0), g + 0.1],
        });
    }
    let ph = DVec2::new(edge, (front + 1.2 * d - wall_z) * 0.5);
    {
        let mut q = BuildingModel {
            bears: true,
            ..Default::default()
        };
        rect_walls(&mut q, &mut b, ph, [-f(4.0), g - f(0.8)], &holes, &rust);
        p.append(&q, DVec3::new(0.0, 0.0, wall_z + ph.y), 0.0);
    }
    slabs(
        &mut p,
        DVec2::new(-edge, wall_z),
        DVec2::new(edge, front + 1.2 * d),
        [g - f(0.8), g],
        f(6.0),
        0.006,
        st,
    );
    let tread = f(1.25);
    let steps = (g / f(0.55)).round().max(3.0) as u32;
    let run_out = if stairs {
        front + 1.2 * d + tread * f64::from(steps)
    } else {
        front + 1.2 * d
    };
    if stairs {
        flight(
            &mut p,
            DVec3::new(0.0, g, front + 1.2 * d),
            stair,
            g,
            steps,
            tread,
            st,
        );
    }
    for side in [-1.0, 1.0].into_iter().filter(|_| stairs) {
        let x = side * (stair * 0.5 + f(3.0));
        p.block(
            DVec3::new(x - f(3.0), -f(4.0), front + 1.2 * d),
            DVec3::new(x + f(3.0), g + f(2.5), run_out - f(2.0)),
            0.03,
            st,
        );
    }
    // the columns, rows deep
    let ax = column_axes(n as u32, 2.0 * half, 0.0);
    for r in 0..rows {
        let z = front - pitch * r as f64;
        for a in &ax {
            if r > 0 && r + 1 < rows && *a > 0.5 && *a < 2.0 * half - 0.5 {
                continue;
            }
            let ids = stand_column(&mut p, &shapes, DVec3::new(a - half, g, z), 0.0, DVec3::ONE);
            press_stack(&mut p, &ids);
        }
    }
    let pts = vec![
        v3(-half, g + h, front),
        v3(half, g + h, front),
        v3(half, g + h, wall_z),
        v3(-half, g + h, wall_z),
    ];
    crown(&mut p, pts, true, Order::Corinthian, d, neck, st);
    slabs(
        &mut p,
        DVec2::new(-half, wall_z),
        DVec2::new(half, front),
        [g + h + 0.8 * ent, cornice - 0.3],
        f(8.0),
        0.01,
        st,
    );
    let ped = PedimentSpec {
        order: Order::Corinthian,
        diameter: d,
        half: half + neck,
        pitch: 0.24,
        front: front + neck - 0.02,
        foot: cornice,
        back: 0.7,
        stone: 1.9,
        stuff: st,
    };
    let rise = pediment(&mut p, &ped);
    if sculpture {
        tympanum(
            &mut p,
            half * 0.9,
            cornice + 0.15,
            front + neck - 0.35,
            (half * 0.24).min(rise),
            st,
        );
    }
    let out = (Order::Corinthian.canon().projection - 0.08) * d;
    gable_roof(
        &mut p,
        &GableSpec {
            half: half + neck + out - 0.02,
            eaves: cornice,
            pitch: 0.24,
            from: wall_z - f(6.0),
            to: front + neck - 0.15,
            tile: DVec2::new(1.4, 1.8),
            thick: 0.04,
            antefixes: false,
            stuff: Stuff::Lead,
        },
    );
    m.append(&p, DVec3::new(cx, 0.0, 0.0), 0.0);
    run_out
}

/// Figures in the triangle of a pediment: a group of robed figures, tallest in the middle,
/// `half` wide and `rise` high at the apex, standing on `y` with their fronts at `z`.
fn tympanum(m: &mut BuildingModel, half: f64, y: f64, z: f64, rise: f64, st: Stuff) {
    let n = 9;
    for i in 0..n {
        let u = -1.0 + 2.0 * (i as f64 + 0.5) / n as f64;
        let room = rise * (1.0 - u.abs()) * 0.88;
        if room < rise * 0.18 {
            continue;
        }
        let s = crate::dome_kit::statue(room, i as u32 % 3);
        let id = m.shape(s, st);
        m.stand(id, DVec3::new(u * half, y, z - room * 0.12), 0.0);
    }
}

/// Columns in one row along the front from `x0` to `x1` at `wall_z + deep`, on the ground
/// storey, with a ceiling back to the wall.
fn loggia(m: &mut BuildingModel, s: &CapitolSpec, x: [f64; 2], wall_z: f64, deep: f64) {
    let k = s.k();
    let f = |v: f64| v * FT * k;
    let st = s.stuff;
    let d = s.diameter;
    let g = s.basement;
    let col = ColumnSpec {
        order: Order::Corinthian,
        diameter: d,
        height: Some(s.column_height),
        fluted: true,
        swag: false,
        stuff: st,
    };
    let shapes = column_shapes(m, &col);
    let (h, neck) = (shapes.height, shapes.neck);
    let ent = Order::Corinthian.canon().entablature() * d;
    let z = wall_z + deep;
    let n = ((x[1] - x[0]) / (2.75 * d)).round().max(1.0) as usize + 1;
    for a in column_axes(n as u32, x[1] - x[0], 0.0) {
        let ids = stand_column(m, &shapes, DVec3::new(x[0] + a, g, z), 0.0, DVec3::ONE);
        press_stack(m, &ids);
    }
    crown(
        m,
        vec![v3(x[0], g + h, z), v3(x[1], g + h, z)],
        false,
        Order::Corinthian,
        d,
        neck,
        st,
    );
    slabs(
        m,
        DVec2::new(x[0], wall_z),
        DVec2::new(x[1], z),
        [g + h + 0.8 * ent, g + h + ent - 0.3],
        f(8.0),
        0.01,
        st,
    );
    // the ground storey under it, rusticated with its windows, and its floor
    let front = z + 0.9 * d;
    let half = (x[1] - x[0]) * 0.5 + 0.6 * d;
    let at = DVec3::new((x[0] + x[1]) * 0.5, 0.0, front);
    let rust = AshlarSpec {
        thick: f(3.0),
        course: f(4.2),
        length: f(14.0),
        edge: 0.045,
        stuff: st,
    };
    let (holes, _) = windows(half, f(16.0), f(4.5), &[[f(4.0), g - f(5.0)]]);
    let mut b = Blocks::default();
    wall(
        m,
        &mut b,
        at,
        DVec3::Z,
        half,
        [-f(4.0), g - f(0.8)],
        &holes,
        &rust,
    );
    glass(m, at, DVec3::Z, &holes, rust.thick * 0.55);
    // brick piers under the loggia's floor
    frame(
        m,
        DVec2::new(x[0] - 0.6 * d, wall_z),
        DVec2::new(x[1] + 0.6 * d, front - rust.thick),
        &[-f(4.0), g - f(0.8)],
        0.0,
        f(20.0),
        f(2.5),
        -f(4.0),
        Stuff::Brick,
        false,
        None,
    );
    slabs(
        m,
        DVec2::new(x[0] - 0.6 * d, wall_z),
        DVec2::new(x[1] + 0.6 * d, z + 0.9 * d),
        [g - f(0.8), g],
        f(6.0),
        0.006,
        st,
    );
}

/// Freedom stands with her right hand on the hilt of her sheathed sword, the left forearm
/// forward holding the wreath and resting on the shield.
fn freedom_pose() -> PoseSpec {
    use foreplay_people::Side::{Left, Right};
    let mut p = PoseSpec::rest();
    for side in [Left, Right] {
        p.rotate_side("humerus", side, Z, -74.0);
    }
    p.rotate_side("humerus", Left, [1.0, 0.0, 0.0], -14.0);
    for bone in ["ulna", "radius"] {
        p.rotate_side(bone, Left, Y, -58.0);
        p.rotate_side(bone, Right, Y, -28.0);
    }
    p.rotate_side("femur", Left, [1.0, 0.0, 0.0], -5.0);
    p.rotate_side("tibia", Left, [1.0, 0.0, 0.0], 8.0);
    foreplay_people::motion::curl_hand(&mut p, Right, 0.9);
    foreplay_people::motion::curl_hand(&mut p, Left, 0.7);
    p
}

/// The Statue of Freedom on her globe, the pedestal's foot at `at`.
fn freedom(m: &mut BuildingModel, at: DVec3, k: f64) -> Result<(), ClassicalError> {
    let f = |x: f64| x * FT * k;
    let iron = Stuff::Bronze;
    // the cast-iron globe on its fluted base, wreaths and fasces round it
    let ped = [
        v2(0.0, 0.0),
        v2(5.2, 0.0),
        v2(5.2, 1.2),
        v2(4.4, 1.8),
        v2(3.9, 2.4),
        v2(3.9, 7.4),
        v2(4.6, 7.9),
        v2(4.6, 8.4),
        v2(3.0, 8.9),
        v2(4.3, 10.2),
        v2(4.8, 12.0),
        v2(4.6, 14.0),
        v2(3.6, 15.8),
        v2(2.2, 17.0),
        v2(2.6, 17.6),
        v2(2.6, 18.5),
        v2(0.0, 18.5),
    ];
    m.once(lathe(&ped.map(|p| p * FT * k), at, 36), iron);
    // wreaths, helmet, crest, sword and shield are cast on: they carry nothing
    m.bears = false;
    for i in 0..12 {
        let a = TAU * f64::from(i) / 12.0;
        let r = f(4.05);
        let c = at + v3(a.sin() * r, f(5.0), a.cos() * r);
        let wreath: Vec<DVec3> = (0..=12)
            .map(|j| {
                let b = TAU * f64::from(j) / 12.0;
                c + v3(a.cos() * b.cos(), b.sin(), -a.sin() * b.cos()) * f(0.9)
            })
            .collect();
        m.once(tube(&wreath, f(0.2), 6), iron);
    }
    let spec = FigureSpec {
        height: f(18.2),
        seed: 1863,
        plate: f(2.2),
        folds: 1.3,
    };
    let fig = robed_figure(&spec, &freedom_pose()).map_err(|_| ClassicalError::Count {
        what: "freedom figure",
        value: 0,
        min: 1,
        max: 1,
    })?;
    let put = |m: &mut BuildingModel, mesh: &crate::building_pieces::PieceMesh, size: f64| {
        let mut mesh = mesh.clone();
        for v in &mut mesh.vertices {
            v.pos = [
                v.pos[0] + at.x as f32,
                v.pos[1] + (at.y + f(18.5)) as f32,
                v.pos[2] + at.z as f32,
            ];
        }
        plates(m, &mesh, size, 0.0095 * k, iron);
    };
    m.bears = true;
    put(m, &fig.robe, spec.plate);
    put(m, &fig.body, spec.plate * 0.8);
    m.bears = false;
    let base = at + DVec3::Y * f(18.5);
    // helmet with a crest of feathers rising from an eagle's head
    let (hc, hr) = fig.head;
    let hc = base + hc;
    let cap: Vec<DVec2> = (0..=10)
        .map(|i| {
            let a = std::f64::consts::FRAC_PI_2 * f64::from(i) / 10.0;
            v2(hr * 1.12 * a.cos(), hr * 1.05 * a.sin())
        })
        .collect();
    m.once(lathe(&cap, hc - DVec3::Y * hr * 0.05, 24), iron);
    for i in 0..9 {
        let s = (f64::from(i) - 4.0) / 4.0;
        let p0 = hc + v3(s * hr * 0.3, hr * 0.9, hr * 0.3);
        let p1 = hc + v3(s * hr * 0.55, hr * 2.0, -hr * 0.2);
        let p2 = hc + v3(s * hr * 0.75, hr * 2.4, -hr * 1.3);
        let p3 = hc + v3(s * hr * 0.8, hr * 1.8, -hr * 2.4);
        m.once(
            tube(&[p0, p1, p2, p3], hr * 0.16 * (1.0 - 0.4 * s.abs()), 6),
            iron,
        );
    }
    m.once(
        tube(
            &[
                hc + v3(0.0, hr * 0.9, hr * 0.4),
                hc + v3(0.0, hr * 1.4, hr * 1.1),
                hc + v3(0.0, hr * 1.1, hr * 1.5),
            ],
            hr * 0.28,
            8,
        ),
        iron,
    );
    // sheathed sword under the right hand, down to the globe
    let fist = base + fig.fist;
    m.once(
        tube(
            &[
                fist + DVec3::Y * hr * 0.6,
                fist - DVec3::Y * hr * 0.3,
                base + v3(fig.fist.x * 1.05, 0.3, fig.fist.z + hr * 0.6),
            ],
            hr * 0.11,
            8,
        ),
        iron,
    );
    // shield on the left, resting on the globe, and the wreath in the hand
    let lh = base + fig.left_hand;
    let sc = base
        + v3(
            fig.left_hand.x * 1.25,
            f(3.6),
            fig.left_hand.z * 0.6 + hr * 0.4,
        );
    let shield: Vec<DVec3> = (0..=24)
        .map(|i| {
            let a = TAU * f64::from(i) / 24.0;
            sc + v3(0.0, a.sin() * f(2.9), a.cos() * f(2.4))
        })
        .collect();
    for r in [1.0, 0.75, 0.45] {
        let ring: Vec<DVec3> = shield
            .iter()
            .map(|p| sc + (*p - sc) * r + DVec3::X * (1.0 - r) * f(0.3) * fig.left_hand.x.signum())
            .collect();
        m.once(tube(&ring, f(0.35) * r, 6), iron);
    }
    let wreath: Vec<DVec3> = (0..=12)
        .map(|j| {
            let b = TAU * f64::from(j) / 12.0;
            lh + v3(b.cos(), b.sin(), 0.0) * hr * 0.9
        })
        .collect();
    m.once(tube(&wreath, hr * 0.18, 6), iron);
    m.bears = true;
    Ok(())
}

/// The Capitol: wings, central building, porticoes, the iron dome and Freedom.
pub fn capitol(s: &CapitolSpec) -> Result<BuildingModel, ClassicalError> {
    s.check()?;
    let k = s.k();
    let f = |x: f64| x * FT * k;
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let mut b = Blocks::default();
    let iron = s.iron;
    let ent = Order::Corinthian.canon().entablature() * s.diameter;
    let cornice = s.basement + s.column_height + ent;
    let half_l = s.length * 0.5;

    // ---- the fronts ----
    let centre = (DVec2::new(0.0, -f(25.0)), DVec2::new(f(176.0), f(115.0)));
    block(
        &mut m,
        &mut b,
        s,
        centre.0,
        centre.1,
        true,
        Some(f(48.0) + f(5.0)),
    );
    let east = centre.0.y + centre.1.y;
    let (cx0, wx0) = (f(176.0), f(228.0));
    let end_deep = 2.75 * s.diameter + 1.8 * s.diameter;
    let wing_h = DVec2::new((half_l - end_deep - wx0) * 0.5, f(120.0));
    let wing_z = -f(20.0);
    for side in [-1.0, 1.0] {
        block(
            &mut m,
            &mut b,
            s,
            DVec2::new(side * (cx0 + wx0) * 0.5, -f(30.0)),
            DVec2::new((wx0 - cx0) * 0.5 + f(1.0), f(48.0)),
            false,
            None,
        );
        block(
            &mut m,
            &mut b,
            s,
            DVec2::new(side * (wx0 + wing_h.x), wing_z),
            wing_h,
            true,
            None,
        );
    }
    // the East Front: the great portico, eight wide and three deep, with colonnades either side
    let pz = east;
    let foot = portico(&mut m, s, 0.0, pz, 8, 3, true, true);
    let ph = 2.75 * s.diameter * 3.5 + 1.3 * s.diameter;
    for side in [-1.0, 1.0] {
        let (a, bb) = (side * (ph + f(4.0)), side * (centre.1.x - f(14.0)));
        loggia(&mut m, s, [a.min(bb), a.max(bb)], pz, f(14.0));
    }
    // the wings' east fronts: a portico of eight with colonnades, as on the House and Senate
    let wz = wing_z + wing_h.y;
    for side in [-1.0, 1.0] {
        let cx = side * (wx0 + wing_h.x);
        portico(&mut m, s, cx, wz, 8, 2, true, true);
        for e in [-1.0, 1.0] {
            let (a, bb) = (cx + e * (ph + f(4.0)), cx + e * (wing_h.x - f(12.0)));
            loggia(&mut m, s, [a.min(bb), a.max(bb)], wz, f(12.0));
        }
        // the end fronts, north and south: a portico of ten without a pediment's sculpture
        let mut end = BuildingModel {
            bears: true,
            ..Default::default()
        };
        portico(&mut end, s, 0.0, wing_h.x, 10, 1, false, false);
        let x = side * (wx0 + wing_h.x);
        m.append(
            &end,
            DVec3::new(x, 0.0, wing_z),
            side * std::f64::consts::FRAC_PI_2,
        );
    }
    // the plaza before the East Front, paved
    slabs(
        &mut m,
        DVec2::new(-half_l, foot),
        DVec2::new(half_l, foot + f(260.0)),
        [-f(0.6), 0.0],
        f(24.0),
        0.01,
        Stuff::Paving,
    );
    slabs(
        &mut m,
        DVec2::new(-half_l, wz + f(14.0)),
        DVec2::new(half_l, foot),
        [-f(0.6), -0.01],
        f(24.0),
        0.01,
        Stuff::Paving,
    );

    // ---- the dome ----
    let r = s.dome_diameter * 0.5;
    let n = s.columns;
    let deck = cornice - f(2.0);
    // the skirt: a ring of pilasters on the roof, stepping in
    let skirt = f(22.0);
    drum(
        &mut m,
        DVec3::Y * deck,
        &DrumSpec {
            pilaster: Some((Order::Corinthian, f(3.0))),
            cornice: f(2.5),
            plinth: f(1.5),
            thick: f(3.0),
            course: f(3.0),
            ..DrumSpec::new(r * 1.02, skirt, n, iron)
        },
    );
    ring_slab(
        &mut m,
        DVec3::Y * (deck + skirt),
        [r * 0.80, r * 1.0],
        [0.0, TAU],
        [0.0, f(2.5)],
        n as usize,
        0.02,
        iron,
    );
    let foot_y = deck + skirt + f(2.5);
    let cd = f(3.0);
    let ring = PeristyleSpec {
        radius: r - cd * 0.78 - 0.05,
        wall: r * 0.85,
        count: n,
        column: ColumnSpec {
            order: Order::Corinthian,
            diameter: cd,
            height: Some(f(27.0)),
            fluted: true,
            swag: false,
            stuff: iron,
        },
        solid_every: 0,
        pedestal: f(3.0),
        balustrade: f(4.5),
    };
    ring.check()?;
    let glass = DrumWindow {
        width: f(5.0),
        height: f(15.0),
        sill: f(6.5),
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
            thick: f(4.0),
            course: f(3.0),
            ..DrumSpec::new(ring.wall, ring.height(), n, iron)
        },
    );
    let top = foot_y + peristyle(&mut m, DVec3::Y * foot_y, &ring);
    // the second storey behind the peristyle's balustrade
    let ar = ring.wall * 0.97;
    let ah = f(27.0);
    let small = DrumWindow {
        width: f(4.4),
        height: f(10.0),
        sill: f(8.0),
        head: Opening::Flat,
        every: 1,
    };
    drum(
        &mut m,
        DVec3::Y * top,
        &DrumSpec {
            window: Some(small),
            pilaster: Some((Order::Corinthian, f(2.6))),
            cornice: ah * 0.16,
            plinth: ah * 0.12,
            thick: f(3.0),
            course: f(3.0),
            ..DrumSpec::new(ar, ah, n, iron)
        },
    );
    let mut y = top + ah;
    for t in [0.99, 0.965] {
        ring_slab(
            &mut m,
            DVec3::Y * y,
            [ar * 0.80, ar * t],
            [0.0, TAU],
            [0.0, f(2.0)],
            n as usize,
            0.02,
            iron,
        );
        y += f(2.0);
    }
    // the cupola: iron plates on 36 ribs, one row of windows, to the tholos' balcony at 210 ft
    let balcony = f(210.0);
    let sr = ar * 0.95;
    let eye = f(14.0);
    let rise = (balcony - y) / sr / (1.0 - (eye / sr).powi(2)).sqrt();
    let form = DomeForm::round(sr, DomeProfile::Round { rise }).with_eye(eye);
    let ribs = RibSpec {
        count: n,
        width: [f(2.4), f(1.0)],
        height: f(1.0),
        rolled: false,
        stuff: iron,
    };
    let holes = Lucarne {
        t: 0.10,
        count: n,
        shift: 0.5,
        width: f(3.4),
        height: f(7.0),
        head: Opening::Arched,
        stuff: iron,
    };
    let up = shell(
        &mut m,
        DVec3::Y * y,
        &ShellSpec {
            ribs: Some(ribs),
            lucarnes: vec![holes],
            sheets: [2, 14],
            thick: f(0.5),
            ..ShellSpec::new(form, Cover::CastIron)
        },
    );
    let y = y + up;
    let rail = eye * 1.12;
    ring_moulding(
        &mut m,
        DVec3::Y * (y - f(1.0)),
        eye,
        0,
        0.0,
        &ring_cornice(rail - eye + 0.1, f(1.2), eye * 0.6),
        1.2,
        iron,
    );
    railing(
        &mut m,
        &(0..=48)
            .map(|i| {
                let a = TAU * f64::from(i) / 48.0;
                v3(rail * a.sin(), y + 0.04, rail * a.cos())
            })
            .collect::<Vec<_>>(),
        f(3.5),
        iron,
    );
    // the tholos: twelve columns under a small ribbed dome
    let freedom_foot = s.height - f(38.0);
    lantern(
        &mut m,
        DVec3::Y * y,
        &LanternSpec {
            bays: 12,
            columns: 1,
            parts: [0.10, 0.58, 0.14],
            scrolls: false,
            cap: DomeProfile::Round { rise: 0.8 },
            cover: Cover::CastIron,
            finial: Finial::None,
            finial_height: 0.0,
            stuff: iron,
            ..LanternSpec::new(eye * 0.86, freedom_foot - y)
        },
    );
    rotunda(&mut m, s, deck, foot_y);
    // the iron post and cross plate inside the lantern that the statue is bolted to
    let mast = f(1.2);
    m.once(
        lathe(
            &[
                v2(0.0, y),
                v2(eye * 0.5, y),
                v2(eye * 0.5, y + f(0.8)),
                v2(mast, y + f(0.8)),
                v2(mast, freedom_foot),
                v2(0.0, freedom_foot),
            ],
            DVec3::ZERO,
            24,
        ),
        iron,
    );
    freedom(&mut m, DVec3::Y * freedom_foot, k)?;
    seal_model(&mut m);
    // basement, principal floor, attic, the roof deck under the dome, the drum, the cupola
    storeys(
        &mut m,
        &[s.basement, s.basement + f(20.0), deck, foot_y, balcony],
    );
    Ok(m)
}

#[cfg(test)]
mod probe {
    #[test]
    #[ignore]
    fn where_things_are() {
        let m = super::capitol(&super::CapitolSpec::default()).unwrap();
        println!("bounds {:?} pieces {}", m.bounds(), m.pieces.len());
        let mut by: std::collections::BTreeMap<String, usize> = Default::default();
        for b in m.boxes() {
            *by.entry(format!("{:?} y{}", b.stuff, (b.center.y / 10.0) as i32))
                .or_default() += 1;
        }
        println!("{by:?}");
        let mut rr: std::collections::BTreeMap<i32, f64> = Default::default();
        for b in m
            .boxes()
            .iter()
            .filter(|b| b.stuff == crate::building_model::Stuff::CastIron)
        {
            let e = b.axes[0].abs() * b.half.x
                + b.axes[1].abs() * b.half.y
                + b.axes[2].abs() * b.half.z;
            let r = (b.center.x.abs() + e.x).max(b.center.z.abs() + e.z);
            let v = rr.entry((b.center.y * 2.0) as i32).or_default();
            *v = v.max(r);
        }
        println!("{rr:?}");
    }
}

/// The Rotunda under the dome, 96 ft across: a sandstone wall from the principal floor to the
/// roof deck with a doorway at each point of the compass, the iron inner drum above it, the inner
/// dome with its oculus 65 ft wide and the canopy over the oculus at 180 ft, which in the real
/// building carries Brumidi's fresco.
fn rotunda(m: &mut BuildingModel, s: &CapitolSpec, deck: f64, drum_top: f64) {
    let k = s.k();
    let f = |x: f64| x * FT * k;
    let floor = s.basement;
    let r = [f(48.0), f(53.0)];
    let around = 32;
    let w = TAU / f64::from(around);
    let door = [f(10.0), f(20.0)];
    // sandstone in courses of 4 ft up to the deck, iron plates above as in the real inner drum
    let spring = drum_top + f(30.0);
    let mut y = floor;
    let mut i = 0;
    while y < spring - 0.01 {
        let h = if y < deck {
            f(4.0).min(deck - y)
        } else {
            f(6.0).min(spring - y)
        };
        let stuff = if y < deck { Stuff::Sandstone } else { s.iron };
        let thick = if y < deck { r } else { [r[0], r[0] + f(1.5)] };
        for j in 0..around {
            let a = w * f64::from(j);
            // a doorway on each axis, the stones over it laid whole as a lintel
            let mid = (a + w * 0.5).rem_euclid(FRAC_PI_2);
            let in_door = (mid < w * 0.5 + 1e-6 || mid > FRAC_PI_2 - w * 0.5 - 1e-6)
                && y < floor + door[1] - 0.01;
            // windows round the inner drum, under the outer drum's own windows
            let in_window = j % 2 == 0 && y >= deck + f(18.0) - 0.01 && y < deck + f(42.0) - 0.01;
            if in_door || in_window {
                continue;
            }
            ring_slab(
                m,
                DVec3::ZERO,
                thick,
                [a, a + w],
                [y, y + h - 0.003],
                1,
                0.008,
                stuff,
            );
        }
        y += h;
        i += 1;
    }
    let _ = i;
    // the inner dome: cast-iron coffers rising to the oculus at 160 ft above the floor
    let eye = f(32.5);
    let top = floor + f(160.0);
    let rise = (top - spring) / (r[0] + f(0.75)) / (1.0 - (eye / (r[0] + f(0.75))).powi(2)).sqrt();
    let form = DomeForm::round(r[0] + f(0.75), DomeProfile::Round { rise }).with_eye(eye);
    let ribs = RibSpec {
        count: 40,
        width: [f(1.2), f(0.8)],
        height: f(1.4),
        rolled: false,
        stuff: s.iron,
    };
    let up = shell(
        m,
        DVec3::Y * spring,
        &ShellSpec {
            ribs: Some(ribs),
            sheets: [2, 10],
            thick: f(0.4),
            ..ShellSpec::new(form, Cover::CastIron)
        },
    );
    let ring_y = spring + up;
    ring_slab(
        m,
        DVec3::ZERO,
        [eye, eye + f(3.0)],
        [0.0, TAU],
        [ring_y - f(1.5), ring_y],
        24,
        0.01,
        s.iron,
    );
    // the canopy over the oculus on eight iron posts, its painted face down
    let canopy = floor + f(180.0);
    for j in 0..8 {
        let a = TAU * f64::from(j) / 8.0;
        let p = DVec3::new(a.sin(), 0.0, a.cos()) * (eye + f(1.5));
        m.block(
            p + DVec3::new(-f(0.5), ring_y, -f(0.5)),
            p + DVec3::new(f(0.5), canopy - f(1.0), f(0.5)),
            0.01,
            s.iron,
        );
    }
    // plaster panels on an iron grid: a ring of sixteen and a round middle
    let y = [canopy - f(1.0), canopy];
    ring_slab(
        m,
        DVec3::ZERO,
        [f(9.0), eye + f(3.0)],
        [0.0, TAU],
        y,
        16,
        0.01,
        Stuff::Plaster,
    );
    m.once(
        lathe(
            &[
                v2(0.0, y[0]),
                v2(f(9.0) + 0.002, y[0]),
                v2(f(9.0) + 0.002, y[1]),
                v2(0.0, y[1]),
            ],
            DVec3::ZERO,
            32,
        ),
        Stuff::Plaster,
    );
}
