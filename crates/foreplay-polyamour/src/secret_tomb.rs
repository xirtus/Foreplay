// SPDX-License-Identifier: MPL-2.0
//! The first secret door and hidden hall of the adventure (`foreplay-polyamour::secret_tomb`).
//!
//! Licensed under `MPL-2.0`.
//!
//! **All of this is invented.** It belongs to the story, not to the landmark set, and nothing here
//! says anything about the real Giza (see `docs/design/giza/README.md` for that layer).
//!
//! A painted room cut into the rock ends in a false door, the kind of stone door that real tombs
//! had for the soul of the dead. This one opens: it stands on a column of sand. When the plug at the
//! foot of the shaft is pulled the sand runs out into a side chamber and the door sinks into the
//! floor. Behind it lies a hall of dark granite with four pillars and the machine they guard.
//!
//! The face of the false door is the plane x = 0; the painted room lies towards +X and the hall
//! towards -X. Heights count from the floor.

use crate::building_model::{BuildingModel, Storey, Stuff};
use crate::building_trim::{lathe, soft_box, tube};
use crate::giza_carve::chunk;
use crate::tomb_goods::casket;
use crate::worn_stone::{dice, heap, worn_block};
use bevy_math::{DMat3, DVec2, DVec3};
use std::f64::consts::{FRAC_PI_2, TAU};

/// The painted room: length, height, width.
pub const ROOM: DVec3 = DVec3::new(7.2, 3.2, 4.2);
/// The hidden hall: length, height, width.
pub const HALL: DVec3 = DVec3::new(10.0, 5.0, 10.0);
/// Thickness of the wall between them.
pub const WALL: f64 = 1.6;
/// Width and height of the secret door.
pub const DOOR: DVec2 = DVec2::new(1.3, 2.4);
/// The way in from outside: its middle along X, width and height.
pub const ENTRY: DVec3 = DVec3::new(5.8, 1.1, 2.1);
/// The middle of the hall, where the machine stands.
pub const HEART: DVec3 = DVec3::new(-WALL - HALL.x * 0.5, 0.0, 0.0);
/// How high the ball of the machine floats, and its radius.
pub const BALL: DVec2 = DVec2::new(2.30, 0.42);

/// What a piece belongs to: its tint.
pub mod part {
    /// Limestone of the painted room.
    pub const PAINTED: f32 = 1.0;
    /// Granite walls of the hall.
    pub const DARK: f32 = 2.0;
    pub const FLOOR: f32 = 3.0;
    pub const CEILING: f32 = 4.0;
    pub const ROCK: f32 = 5.0;
    pub const DOOR: f32 = 6.0;
    /// Metal and stone of the machine and of the lamps.
    pub const MACHINE: f32 = 7.0;
    /// Gives light of its own.
    pub const GLOW: f32 = 8.0;
    pub const FLAME: f32 = 9.0;
    pub const SAND: f32 = 10.0;
}

#[derive(Clone, Copy, Debug)]
pub struct TombSpec {
    /// How far the door has sunk: 0 shut, 1 open.
    pub open: f64,
}

impl Default for TombSpec {
    fn default() -> Self {
        Self { open: 0.0 }
    }
}

#[derive(Clone, Copy, Debug)]
struct Cell {
    lo: DVec3,
    hi: DVec3,
}

fn cell(x: [f64; 2], y: [f64; 2], z: [f64; 2]) -> Cell {
    Cell {
        lo: DVec3::new(x[0], y[0], z[0]),
        hi: DVec3::new(x[1], y[1], z[1]),
    }
}

impl Cell {
    fn meets(&self, o: &Self) -> bool {
        (self.lo + 1e-6).cmplt(o.hi).all() && (o.lo + 1e-6).cmplt(self.hi).all()
    }

    /// This box without `o`, as boxes.
    fn less(&self, o: &Self) -> Vec<Self> {
        if !self.meets(o) {
            return vec![*self];
        }
        let (mut rest, mut out) = (*self, Vec::new());
        for k in [0, 2, 1] {
            if rest.lo[k] < o.lo[k] - 1e-6 {
                let mut a = rest;
                a.hi[k] = o.lo[k];
                rest.lo[k] = o.lo[k];
                out.push(a);
            }
            if rest.hi[k] > o.hi[k] + 1e-6 {
                let mut a = rest;
                a.lo[k] = o.hi[k];
                rest.hi[k] = o.hi[k];
                out.push(a);
            }
        }
        out
    }
}

struct Works {
    m: BuildingModel,
    holes: Vec<Cell>,
    /// The walls laid now are dressed flat, to carry reliefs; the others stay rough.
    dressed: bool,
}

impl Works {
    fn lay(&mut self, c: Cell, tint: f32, stuff: Stuff, bevel: f64) {
        self.m.tint = tint;
        self.m.bears = true;
        self.m.storey = u16::from(c.lo.y >= -0.41);
        for c in self
            .holes
            .iter()
            .fold(vec![c], |v, h| v.iter().flat_map(|c| c.less(h)).collect())
        {
            if (c.hi - c.lo).min_element() > 0.015 {
                self.m.once(soft_box(c.lo, c.hi, bevel), stuff);
            }
        }
    }

    /// A rough stone with worn edges that fills `c`, or what the holes leave of it.
    fn worn(&mut self, c: Cell, tint: f32, stuff: Stuff, wear: f64) {
        self.m.tint = tint;
        self.m.bears = true;
        self.m.storey = u16::from(c.lo.y >= -0.41);
        for c in self
            .holes
            .iter()
            .fold(vec![c], |v, h| v.iter().flat_map(|c| c.less(h)).collect())
        {
            let size = c.hi - c.lo;
            if size.min_element() > 0.05 {
                let s = self.m.shape(
                    worn_block(size, wear, self.m.pieces.len() as u64, 0.05),
                    stuff,
                );
                self.m
                    .place(s, (c.lo + c.hi) * 0.5, DMat3::IDENTITY, DVec3::ONE);
            } else if size.min_element() > 0.015 {
                self.m.once(soft_box(c.lo, c.hi, 0.003), stuff);
            }
        }
    }

    /// Masonry that fills `c`: stones of about `size`, every other row shifted by half a stone.
    /// `rows` is the axis on which the rows are stacked, `along` the one they run along.
    fn wall(
        &mut self,
        c: Cell,
        rows: usize,
        along: usize,
        size: [f64; 2],
        tint: f32,
        stuff: Stuff,
    ) {
        let span = c.hi - c.lo;
        let n = (span[rows] / size[0]).round().max(1.0);
        for j in 0..n as usize {
            let (a, b) = (
                c.lo[rows] + span[rows] * j as f64 / n,
                c.lo[rows] + span[rows] * (j + 1) as f64 / n,
            );
            let count = (span[along] / size[1]).round().max(1.0);
            let step = span[along] / count;
            let mut cuts = vec![c.lo[along]];
            let shift = if j % 2 == 0 { step } else { step * 0.5 };
            // no two joints exactly over each other
            cuts.extend(
                (0..count as usize)
                    .map(|i| {
                        c.lo[along] + shift + step * i as f64 + 0.09 * ((i * 7 + j * 13) % 5) as f64
                            - 0.18
                    })
                    .filter(|x| *x < c.hi[along] - 0.25),
            );
            cuts.push(c.hi[along]);
            for w in cuts.windows(2) {
                let mut s = c;
                (s.lo[rows], s.hi[rows], s.lo[along], s.hi[along]) = (a, b, w[0], w[1]);
                if self.dressed {
                    self.lay(s, tint, stuff, 0.004)
                } else {
                    self.worn(
                        s,
                        tint,
                        stuff,
                        if stuff == Stuff::Granite { 0.04 } else { 0.14 },
                    )
                }
            }
        }
    }

    /// Living rock in `c`, in lumps, with all the holes left free.
    fn rock(&mut self, c: Cell) {
        let cuts = |k: usize| {
            let mut v: Vec<f64> = vec![c.lo[k], c.hi[k]];
            v.extend(
                self.holes
                    .iter()
                    .flat_map(|h| [h.lo[k], h.hi[k]])
                    .filter(|x| *x > c.lo[k] && *x < c.hi[k]),
            );
            v.sort_by(f64::total_cmp);
            v.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
            let mut all = vec![v[0]];
            for w in v.windows(2) {
                let n = ((w[1] - w[0]) / 3.0).ceil();
                all.extend((1..=n as usize).map(|i| w[0] + (w[1] - w[0]) * i as f64 / n));
            }
            all
        };
        let (x, y, z) = (cuts(0), cuts(1), cuts(2));
        for x in x.windows(2) {
            for y in y.windows(2) {
                for z in z.windows(2) {
                    let c = cell([x[0], x[1]], [y[0], y[1]], [z[0], z[1]]);
                    if !self.holes.iter().any(|h| h.meets(&c)) {
                        self.lay(c, part::ROCK, Stuff::Limestone, 0.0);
                    }
                }
            }
        }
    }

    fn turned(
        &mut self,
        profile: &[[f64; 2]],
        at: DVec3,
        sides: usize,
        tint: f32,
        stuff: Stuff,
        bears: bool,
    ) {
        let p: Vec<DVec2> = profile.iter().map(|p| DVec2::from(*p)).collect();
        (self.m.tint, self.m.bears, self.m.storey) = (tint, bears, 1);
        self.m.once(lathe(&p, at, sides), stuff);
    }
}

/// The false door: a cornice, a frame, the panel of the meal, and under a rolled mat the narrow way
/// for the soul. The wall is the plane x = 0, and the frame stands out from it. The steps agree with
/// the painting of the west wall in Matsynth.
fn false_door(cell: f64) -> crate::building_pieces::PieceMesh {
    let f = move |p: DVec3| {
        let z = p.z.abs();
        // a box from the back of the slab to the front `x`, `w` wide to each side, from `y[0]` to `y[1]`
        let slab = |x: f64, w: f64, y: [f64; 2]| {
            (p.x - x)
                .max(-0.5 - p.x)
                .max(z - w)
                .max(p.y - y[1])
                .max(y[0] - p.y)
        };
        // the same shape as a hollow, open to the front
        let hollow =
            |x: f64, w: f64, y: [f64; 2]| (x - p.x).max(z - w).max(p.y - y[1]).max(y[0] - p.y);
        let curl = ((p.y - 2.234) / 0.105).clamp(0.0, 1.0);
        let cornice = slab(
            0.028 + 0.027 * curl * curl,
            0.574 + 0.062 * curl.powi(3),
            [2.22, DOOR.y - 0.004],
        ) * 0.85;
        let mut d = slab(0.040, 0.636, [0.0, 2.234]).max(-hollow(0.0255, 0.604, [-1.0, 2.20]));
        d = d.max(-hollow(0.004, 0.404, [-1.0, 2.016]));
        d = d
            .min(slab(0.0205, 0.304, [1.456, 2.02]))
            .min(slab(0.0165, 0.394, [1.286, 1.424]))
            .min(slab(0.0130, 0.384, [0.0, 1.266]));
        d = d
            .max(-hollow(0.004, 0.19, [-1.0, 1.27]))
            .max(-hollow(-0.050, 0.168, [-1.0, 1.264]));
        let roll = (DVec2::new(p.x + 0.037, p.y - 1.206).length() - 0.045).max(z - 0.175);
        // the slab itself, flush with the wall beside it
        let back =
            slab(-0.007, 0.646, [0.0, DOOR.y - 0.004]).max(-hollow(-0.050, 0.168, [-1.0, 1.264]));
        d.min(roll).min(cornice).min(back)
    };
    let w = DOOR.x * 0.5;
    chunk(
        &f,
        DVec3::new(-0.51, -0.01, -w),
        DVec3::new(0.07, DOOR.y, w),
        cell,
    )
    .unwrap_or_default()
}

/// Builds the tomb.
pub fn secret_tomb(s: &TombSpec) -> Result<BuildingModel, String> {
    if !(0.0..=1.0).contains(&s.open) {
        return Err(format!("the door is open by {}, not from 0 to 1", s.open));
    }
    let (hx, hz) = ([-WALL - HALL.x, -WALL], [-HALL.z * 0.5, HALL.z * 0.5]);
    let (rx, rz) = ([0.0, ROOM.x], [-ROOM.z * 0.5, ROOM.z * 0.5]);
    let dz = [-DOOR.x * 0.5, DOOR.x * 0.5];
    let entry = cell(
        [ENTRY.x - ENTRY.y * 0.5, ENTRY.x + ENTRY.y * 0.5],
        [0.0, ENTRY.z],
        [rz[1], rz[1] + 3.4],
    );
    let shaft = cell([-0.56, 0.06], [-5.2, 0.0], dz);
    let drain = cell([-1.9, 0.06], [-5.2, -3.6], [dz[1] + 0.5, dz[1] + 3.0]);
    let bore = cell([-0.45, -0.15], [-5.2, -4.9], [dz[1], dz[1] + 0.5]);
    let mut w = Works {
        m: BuildingModel::default(),
        holes: vec![],
        dressed: false,
    };
    w.m.storeys = [(-5.6, 5.2), (-0.4, 6.4)]
        .map(|(elevation, height)| Storey {
            outline: vec![
                DVec2::new(hx[0], hz[0]),
                DVec2::new(rx[1], hz[0]),
                DVec2::new(rx[1], hz[1]),
                DVec2::new(hx[0], hz[1]),
            ],
            holes: vec![],
            elevation,
            height,
        })
        .into();

    // ---- the rock round everything; the linings stand inside its holes ----
    let (thin, thick) = (0.3, 0.4);
    let passage = cell([-WALL, 0.0], [0.0, DOOR.y], dz);
    let sunk = cell([-0.56, 0.06], [-5.2, DOOR.y], dz);
    w.holes = vec![
        cell(
            [rx[0] - thin, rx[1] + thin],
            [-thin, ROOM.y + thin],
            [rz[0] - thin, rz[1] + thin],
        ),
        cell(
            [hx[0] - thick, hx[1] + thick],
            [-thick, HALL.y + thick],
            [hz[0] - thick, hz[1] + thick],
        ),
        cell(
            [-WALL, 0.0],
            [-0.25, DOOR.y + 0.25],
            [dz[0] - 0.25, dz[1] + 0.25],
        ),
        shaft,
        sunk,
        drain,
        bore,
        entry,
    ];
    w.rock(cell(
        [hx[0] - 1.6, rx[1] + 1.5],
        [-5.6, HALL.y + 1.6],
        [hz[0] - 1.6, hz[1] + 1.6],
    ));

    // ---- the painted room ----
    w.holes = vec![passage, sunk, entry];
    let lime = Stuff::Limestone;
    w.wall(
        cell(
            [rx[0] - thin, rx[1] + thin],
            [-thin, 0.0],
            [rz[0] - thin, rz[1] + thin],
        ),
        0,
        2,
        [0.94, 1.6],
        part::FLOOR,
        lime,
    );
    for z in [[rz[0] - thin, rz[0]], [rz[1], rz[1] + thin]] {
        w.wall(
            cell([rx[0], rx[1] + thin], [0.0, ROOM.y], z),
            1,
            0,
            [0.53, 1.45],
            part::PAINTED,
            lime,
        );
    }
    w.dressed = true;
    w.wall(
        cell([-thin, 0.0], [0.0, ROOM.y], [rz[0] - thin, rz[1] + thin]),
        1,
        2,
        [0.53, 1.4],
        part::PAINTED,
        lime,
    );
    w.dressed = false;
    w.wall(
        cell([rx[1], rx[1] + thin], [0.0, ROOM.y], rz),
        1,
        2,
        [0.53, 1.4],
        part::PAINTED,
        lime,
    );
    w.wall(
        cell(
            [rx[0] - thin, rx[1] + thin],
            [ROOM.y, ROOM.y + thin],
            [rz[0] - thin, rz[1] + thin],
        ),
        0,
        2,
        [1.07, 9.0],
        part::CEILING,
        lime,
    );

    // ---- the hall ----
    let dark = Stuff::Granite;
    w.wall(
        cell(
            [hx[0] - thick, hx[1] + thick],
            [-thick, 0.0],
            [hz[0] - thick, hz[1] + thick],
        ),
        0,
        2,
        [1.3, 1.8],
        part::FLOOR,
        dark,
    );
    w.dressed = true;
    for z in [[hz[0] - thick, hz[0]], [hz[1], hz[1] + thick]] {
        w.wall(
            cell([hx[0] - thick, hx[1] + thick], [0.0, HALL.y], z),
            1,
            0,
            [1.0, 2.5],
            part::DARK,
            dark,
        );
    }
    w.wall(
        cell([hx[0] - thick, hx[0]], [0.0, HALL.y], hz),
        1,
        2,
        [1.0, 2.5],
        part::DARK,
        dark,
    );
    w.dressed = false;
    w.wall(
        cell([hx[1], hx[1] + thick], [0.0, HALL.y], hz),
        1,
        2,
        [1.0, 2.5],
        part::DARK,
        dark,
    );
    // the way through, rough from the chisel
    let (a, b) = (hx[1] + thick, -thin);
    w.wall(
        cell([a, b], [-0.25, 0.0], [dz[0] - 0.25, dz[1] + 0.25]),
        0,
        2,
        [0.6, 0.9],
        part::FLOOR,
        lime,
    );
    for z in [[dz[0] - 0.25, dz[0]], [dz[1], dz[1] + 0.25]] {
        w.wall(
            cell([a, b], [0.0, DOOR.y], z),
            1,
            0,
            [0.48, 0.7],
            part::ROCK,
            lime,
        );
    }
    w.wall(
        cell(
            [a, b],
            [DOOR.y, DOOR.y + 0.25],
            [dz[0] - 0.25, dz[1] + 0.25],
        ),
        0,
        2,
        [0.6, 9.0],
        part::ROCK,
        lime,
    );
    let c = HEART;
    for (sx, sz) in [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)] {
        let (x, z) = (c.x + 2.9 * sx, 2.9 * sz);
        let sq = |h: f64, y: [f64; 2]| cell([x - h, x + h], y, [z - h, z + h]);
        w.lay(sq(0.58, [0.0, 0.16]), part::MACHINE, dark, 0.012);
        for j in 0..4 {
            w.lay(
                sq(
                    0.42,
                    [0.16 + 1.06 * f64::from(j), 0.16 + 1.06 * f64::from(j + 1)],
                ),
                part::DARK,
                dark,
                0.006,
            );
        }
        // bands of gold leaf on copper
        for y in [0.34, 4.02] {
            for (a, b) in [
                ([x - 0.432, x + 0.432], [z - 0.432, z - 0.42]),
                ([x - 0.432, x + 0.432], [z + 0.42, z + 0.432]),
                ([x - 0.432, x - 0.42], [z - 0.42, z + 0.42]),
                ([x + 0.42, x + 0.432], [z - 0.42, z + 0.42]),
            ] {
                (w.m.tint, w.m.bears, w.m.storey) = (part::MACHINE, false, 1);
                let k = cell(a, [y, y + 0.14], b);
                w.m.once(soft_box(k.lo, k.hi, 0.002), Stuff::Gilt);
            }
        }
    }
    for sz in [-2.9, 2.9] {
        w.wall(
            cell([hx[0], hx[1]], [4.4, HALL.y], [sz - 0.42, sz + 0.42]),
            1,
            0,
            [0.6, 3.3],
            part::DARK,
            dark,
        );
    }
    w.dressed = true;
    for z in [[hz[0] - thick, -2.9], [-2.9, 2.9], [2.9, hz[1] + thick]] {
        w.wall(
            cell([hx[0] - thick, hx[1] + thick], [HALL.y, HALL.y + thick], z),
            0,
            2,
            [1.15, 9.0],
            part::CEILING,
            dark,
        );
    }

    w.dressed = false;

    // ---- the machine ----
    let at = DVec3::new(c.x, 0.0, 0.0);
    for (r, a, b) in [(1.95, 0.0, 0.17), (1.60, 0.17, 0.34), (0.62, 0.34, 0.52)] {
        w.turned(
            &[
                [0.0, a],
                [r - 0.012, a],
                [r, a + 0.012],
                [r, b - 0.012],
                [r - 0.012, b],
                [0.0, b],
            ],
            at,
            96,
            part::MACHINE,
            dark,
            true,
        );
    }
    // a pillar with four collars, after the pillar of Osiris
    w.turned(
        &[
            [0.0, 0.52],
            [0.34, 0.52],
            [0.25, 0.72],
            [0.20, 1.02],
            [0.20, 1.10],
            [0.40, 1.12],
            [0.40, 1.17],
            [0.21, 1.19],
            [0.21, 1.25],
            [0.40, 1.27],
            [0.40, 1.32],
            [0.21, 1.34],
            [0.21, 1.40],
            [0.40, 1.42],
            [0.40, 1.47],
            [0.21, 1.49],
            [0.21, 1.55],
            [0.40, 1.57],
            [0.40, 1.62],
            [0.22, 1.64],
            [0.22, 1.72],
            [0.34, 1.86],
            [0.32, 1.88],
            [0.17, 1.80],
            [0.0, 1.78],
        ],
        at,
        64,
        part::MACHINE,
        Stuff::Gilt,
        true,
    );
    let ball: Vec<[f64; 2]> = (0..=24)
        .map(|i| (f64::from(i) / 24.0 - 0.5) * TAU * 0.5)
        .map(|a| [(BALL.y * a.cos()).max(0.0), BALL.x + BALL.y * a.sin()])
        .collect();
    w.turned(&ball, at, 64, part::GLOW, Stuff::Glass, false);
    let ring = |w: &mut Works, r: f64, thick: f64, turn: DMat3, stuff: Stuff| {
        let path: Vec<DVec3> = (0..=96)
            .map(|i| f64::from(i) / 96.0 * TAU)
            .map(|a| at + DVec3::Y * BALL.x + turn * DVec3::new(a.cos() * r, 0.0, a.sin() * r))
            .collect();
        (w.m.tint, w.m.bears, w.m.storey) = (part::MACHINE, true, 1);
        w.m.once(tube(&path, thick, 14), stuff);
    };
    ring(
        &mut w,
        1.32,
        0.045,
        DMat3::from_rotation_y(0.7) * DMat3::from_rotation_x(FRAC_PI_2),
        Stuff::Gilt,
    );
    ring(&mut w, 1.32, 0.045, DMat3::IDENTITY, Stuff::Gilt);
    ring(
        &mut w,
        1.12,
        0.032,
        DMat3::from_rotation_y(0.5) * DMat3::from_rotation_x(1.05),
        Stuff::Bronze,
    );
    ring(
        &mut w,
        0.94,
        0.026,
        DMat3::from_rotation_y(2.1) * DMat3::from_rotation_x(0.62),
        Stuff::Gilt,
    );
    // teeth round the level ring, as on the wheel that measures the year
    let tooth = w.m.shape(
        soft_box(
            DVec3::new(-0.05, -0.022, -0.016),
            DVec3::new(0.05, 0.022, 0.016),
            0.005,
        ),
        Stuff::Gilt,
    );
    for i in 0..72 {
        let t = DMat3::from_rotation_y(TAU * f64::from(i) / 72.0);
        let long = if i % 6 == 0 { 1.9 } else { 1.0 };
        w.m.bears = false;
        w.m.place(
            tooth,
            at + DVec3::Y * BALL.x + t * (DVec3::X * (1.36 + 0.05 * long)),
            t,
            DVec3::new(long, 1.0, 1.0),
        );
    }
    // blades that lead from the step to the pillar
    for i in 0..12 {
        let t = DMat3::from_rotation_y(TAU * (f64::from(i) + 0.5) / 12.0);
        (w.m.tint, w.m.bears) = (part::MACHINE, true);
        let blade = w.m.shape(
            soft_box(
                DVec3::new(0.62, 0.0, -0.035),
                DVec3::new(1.18, 0.11, 0.035),
                0.012,
            ),
            if i % 3 == 0 {
                Stuff::Gilt
            } else {
                Stuff::Bronze
            },
        );
        w.m.place(blade, at + DVec3::Y * 0.34, t, DVec3::ONE);
    }
    // four arms rise from the step like cobras and hold the rings
    for i in 0..4 {
        let t = DMat3::from_rotation_y(FRAC_PI_2 * (f64::from(i) + 0.5));
        let path: Vec<DVec3> = (0..=28)
            .map(|k| f64::from(k) / 28.0)
            .map(|u| {
                at + t * DVec3::new(
                    1.36 + 0.24 * (u * TAU * 0.5).sin() - 0.05 * u,
                    0.33 + (BALL.x - 0.33) * u,
                    0.10 * (u * TAU).sin(),
                )
            })
            .collect();
        (w.m.tint, w.m.bears) = (part::MACHINE, true);
        w.m.once(tube(&path, 0.062, 18), Stuff::Bronze);
    }
    // gold in the floor, from the machine to the pillars and to the door
    for (a, b) in [
        ([-2.9, 2.9], [-2.93, -2.87]),
        ([-2.9, 2.9], [2.87, 2.93]),
        ([-2.93, -2.87], [-2.9, 2.9]),
        ([2.87, 2.93], [-2.9, 2.9]),
        ([1.93, HALL.x * 0.5], [-0.05, 0.05]),
        ([-HALL.x * 0.5, -1.93], [-0.05, 0.05]),
    ] {
        (w.m.tint, w.m.bears, w.m.storey) = (part::GLOW, false, 1);
        let k = cell([c.x + a[0], c.x + a[1]], [-0.004, 0.003], b);
        w.m.once(soft_box(k.lo, k.hi, 0.001), Stuff::Gilt);
    }
    // the builders sleep upright along both walls; one of them has gone
    for sz in [-1.0, 1.0] {
        let z = sz * (hz[1] - 0.36);
        w.lay(
            cell([c.x - 3.6, c.x + 3.6], [0.0, 0.30], [z - 0.35, z + 0.35]),
            part::MACHINE,
            dark,
            0.01,
        );
        for i in 0..4 {
            let at = DVec3::new(c.x + (f64::from(i) - 1.5) * 1.84, 0.30, z);
            w.m.storey = 1;
            casket(
                &mut w.m,
                at,
                if sz > 0.0 { TAU * 0.5 } else { 0.0 },
                sz < 0.0 && i == 1,
            );
        }
    }

    // ---- lamps in the painted room ----
    for z in LAMPS.map(|l| l.z) {
        let at = DVec3::new(LAMPS[0].x, 0.0, z);
        w.turned(
            &[
                [0.0, 0.0],
                [0.17, 0.0],
                [0.16, 0.03],
                [0.04, 0.09],
                [0.022, 0.2],
                [0.020, 1.10],
                [0.04, 1.16],
                [0.0, 1.17],
            ],
            at,
            32,
            part::MACHINE,
            Stuff::Bronze,
            true,
        );
        w.turned(
            &[
                [0.0, 1.17],
                [0.04, 1.17],
                [0.095, 1.215],
                [0.115, 1.255],
                [0.103, 1.255],
                [0.08, 1.23],
                [0.0, 1.225],
            ],
            at,
            48,
            part::MACHINE,
            Stuff::Bronze,
            true,
        );
        w.turned(
            &[
                [0.0, 1.225],
                [0.020, 1.24],
                [0.034, 1.29],
                [0.028, 1.36],
                [0.012, 1.44],
                [0.0, 1.50],
            ],
            at,
            16,
            part::FLAME,
            Stuff::Cloth,
            false,
        );
    }
    // the offering slab before the false door, with what somebody left on it
    w.worn(
        cell([0.14, 0.92], [0.0, 0.22], [-0.5, 0.5]),
        part::MACHINE,
        lime,
        0.25,
    );
    let clay = [
        [0.0, 0.0],
        [0.045, 0.0],
        [0.075, 0.06],
        [0.082, 0.12],
        [0.060, 0.19],
        [0.036, 0.225],
        [0.048, 0.25],
        [0.040, 0.25],
        [0.028, 0.222],
        [0.0, 0.215],
    ];
    let bowl = [
        [0.0, 0.0],
        [0.05, 0.0],
        [0.10, 0.03],
        [0.135, 0.075],
        [0.127, 0.078],
        [0.09, 0.04],
        [0.0, 0.022],
    ];
    for (x, z, shape, big) in [
        (0.42, -0.30, &clay[..], 1.0),
        (0.60, -0.14, &clay[..], 0.72),
        (0.52, 0.18, &bowl[..], 1.0),
        (0.72, 0.34, &bowl[..], 0.7),
    ] {
        let p: Vec<[f64; 2]> = shape.iter().map(|q| [q[0] * big, q[1] * big]).collect();
        w.turned(
            &p,
            DVec3::new(x, 0.219, z),
            40,
            part::MACHINE,
            Stuff::Terracotta,
            false,
        );
    }

    // ---- sand that came in through the cracks, and chips of stone ----
    let drift = |w: &mut Works, at: DVec3, size: DVec3, yaw: f64, seed: u64| {
        (w.m.tint, w.m.bears, w.m.storey) = (part::SAND, false, 1);
        let s = w.m.shape_lods(heap(size, seed), Stuff::Earth);
        w.m.stand(s, at + DVec3::Y * (size.y * 0.5 - 0.02), yaw);
    };
    for i in 0..9_u64 {
        let d = |k: u64| dice(i + 5, k);
        let (long, deep) = (1.2 + 1.6 * d(0), 0.35 + 0.55 * d(1));
        let x = 1.0 + 5.4 * d(2);
        let s = if i % 2 == 0 { 1.0 } else { -1.0 };
        drift(
            &mut w,
            DVec3::new(x, 0.0, s * (rz[1] - deep * 0.5)),
            DVec3::new(long, 0.10 + 0.24 * d(3), deep),
            if s > 0.0 { TAU * 0.5 } else { 0.0 },
            i,
        );
    }
    drift(
        &mut w,
        DVec3::new(rx[1] - 0.5, 0.0, -1.0),
        DVec3::new(2.1, 0.45, 1.0),
        -FRAC_PI_2,
        31,
    );
    for i in 0..6_u64 {
        let d = |k: u64| dice(i + 50, k);
        let s = if i % 2 == 0 { 1.0 } else { -1.0 };
        drift(
            &mut w,
            DVec3::new(hx[0] + 0.45, 0.0, s * (1.2 + 3.0 * d(0))),
            DVec3::new(1.5 + d(1), 0.10 + 0.16 * d(2), 0.9),
            FRAC_PI_2,
            60 + i,
        );
    }
    (w.m.tint, w.m.bears, w.m.storey) = (part::ROCK, false, 1);
    for i in 0..90_u64 {
        let d = |k: u64| dice(i + 900, k);
        let size =
            DVec3::new(1.0, 0.35 + 0.4 * d(5), 0.6 + 0.5 * d(6)) * (0.014 + 0.12 * d(0).powi(5));
        // most lie along the walls
        let z = (1.0 - d(1).powi(2)) * (rz[1] - 0.08) * if d(2) < 0.5 { 1.0 } else { -1.0 };
        // a chip is as broken as a large block, only small
        let big = 1.2 / size.x;
        let s = w.m.shape(worn_block(size * big, 1.0, i, 0.10), lime);
        w.m.place(
            s,
            DVec3::new(0.3 + 6.6 * d(3), size.y * 0.42, z),
            DMat3::from_rotation_y(TAU * d(4)),
            DVec3::splat(1.0 / big),
        );
    }

    // ---- the door on its column of sand ----
    let down = s.open * (DOOR.y - 0.02);
    (w.m.tint, w.m.bears, w.m.storey) = (part::DOOR, true, 1);
    let door = w.m.shape(false_door(0.012), lime);
    w.m.place(
        door,
        DVec3::new(0.0, -down, 0.0),
        DMat3::IDENTITY,
        DVec3::ONE,
    );
    (w.m.tint, w.m.bears, w.m.storey) = (part::SAND, true, 0);
    let mut y = -5.2;
    while y < -down - 0.01 {
        let top = (y + 1.3).min(-down);
        w.m.block(
            DVec3::new(shaft.lo.x + 0.002, y, dz[0] + 0.002),
            DVec3::new(shaft.hi.x - 0.002, top, dz[1] - 0.002),
            0.0,
            Stuff::Earth,
        );
        y = top;
    }
    // what has run out lies in the side chamber
    let area = (drain.hi.x - drain.lo.x) * (drain.hi.z - drain.lo.z);
    let ran = down * (shaft.hi.x - shaft.lo.x) * DOOR.x / area;
    if ran > 0.02 {
        w.m.block(
            DVec3::new(drain.lo.x, -5.2, drain.lo.z),
            DVec3::new(drain.hi.x, -5.2 + ran, drain.hi.z),
            0.0,
            Stuff::Earth,
        );
    }
    Ok(w.m)
}

/// Where the flames of the two lamps burn.
pub const LAMPS: [DVec3; 2] = [DVec3::new(1.15, 1.40, -1.35), DVec3::new(1.15, 1.40, 1.35)];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demolish::demolishable;

    #[test]
    fn it_stands_and_opens() {
        let way = cell([-WALL, 0.1], [0.05, 2.0], [-0.3, 0.3]);
        for (open, free) in [(0.0, false), (0.6, false), (1.0, true)] {
            let m = secret_tomb(&TombSpec { open }).unwrap();
            let f = demolishable(&m).unwrap_or_else(|e| panic!("open {open}: {e}"));
            println!("open {open}: {} pieces, {} bearing", f.pieces, f.bearing);
            let blocked = m.boxes().iter().any(|b| {
                Cell {
                    lo: b.center - b.half,
                    hi: b.center + b.half,
                }
                .meets(&way)
            });
            assert_eq!(blocked, !free, "open {open}");
        }
        assert!(secret_tomb(&TombSpec { open: 1.5 }).is_err());
    }
}
