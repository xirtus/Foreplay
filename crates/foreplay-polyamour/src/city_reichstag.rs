// SPDX-License-Identifier: MPL-2.0
//! Berlin: the Reichstag building with Foster's glass dome (`foreplay-polyamour::city_reichstag`).
//!
//! Licensed under `MPL-2.0`.
//!
//! [`reichstag`]: Paul Wallot's parliament of 1884-94, rebuilt by Foster + Partners 1995-99.
//! Published sizes and facts: a block of 137.4 by 97.2 m (German Wikipedia "Reichstagsgebäude"
//! rounds it to 138 by 96 m); 30,000 m³ of Silesian sandstone; the inscription "DEM DEUTSCHEN
//! VOLKE" (1916) on the architrave of the west portal in letters 60 cm high, cast from cannon;
//! granite steps at the main entrance; storey heights of 5.30 m (ground floor rooms) and 10 m
//! (main floor) from the description of 1894 ("Das neue Reichstagshaus", de.wikisource). The dome
//! (Deutscher Bundestag, "Die Kuppel"; Structurae "Reichstagsgebäude"): 40 m across, 23.5 m high
//! over the roof terrace 24 m above the ground, so 47.5 m at the top; 800 t of steel in 24 main ribs
//! and 17 rings; 3,000 m² of glass in 17 rows of 24 panes; an opening of 8 m at the top; two
//! ramps, each 230 m long, starting half a turn apart, of 18 precast concrete parts; a viewing
//! platform at 40.7 m of about 200 m²; the light cone of 360 mirrors.
//!
//! Estimated from photographs and stated here: towers of 17.5 m standing 1 m out from the fronts
//! and 34 m high (they were cut down in the 1960s); the giant Corinthian order of pilasters 12.4 m
//! high over a rusticated ground floor; the portico of six columns at 5 m centres standing 6.5 m
//! in front of the wall; bays of about 5.3 m; inner courts of 26 by 55 m beside the plenary hall;
//! the dome's profile as half an ellipse cut at the opening; 30 mirrors round and 12 up the cone
//! (the Bundestag gives "30 rows of 12"); ramps 1.9 m wide. The ramps rise 16 m over 230 m here,
//! about 7 %, against the 8 % published; the platform height and the length were kept.
//!
//! Left out: the movable sun shield in the dome, the sculpture of the pediment and of the towers,
//! the eagle and the rooms. The west front looks along +Z; X runs along it; Y = 0 is the ground.

use crate::building_model::{BuildingModel, Storey, Stuff};
use crate::building_pieces::PieceMesh;
use crate::building_trim::{cornice_profile, join, plate, soft_box, sweep, tube};
use crate::classical::{
    ClassicalError, Order, check_count, check_size, run_profile, sector, v2, v3,
};
use crate::classical_column::{
    ColumnShapes, ColumnSpec, column_shapes, pilaster_shapes, stand_column,
};
use crate::classical_run::{
    BalustradeSpec, EntablatureSpec, PedimentSpec, Run, balustrade, entablature, modillion,
    pediment,
};
use crate::classical_wall::{
    AshlarSpec, Blocks, Face, Hole, Hood, WindowShapes, WindowSpec, ashlar, window_shapes,
};
use crate::iron_glass::{Rolled, bar};
use crate::roman_arch::outward;
use bevy_math::{DMat3, DVec2, DVec3};
use std::f64::consts::{PI, TAU};

/// Tints that tell glass apart for a renderer: the mirror panes of the cone, and the clear panes
/// of the dome and of the parapets of its ramps (window glass keeps tint 0).
pub const MIRROR: f32 = 1.0;
pub const CLEAR: f32 = 2.0;

/// The glass dome.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlassDome {
    pub diameter: f64,
    /// Over the roof terrace.
    pub height: f64,
    pub opening: f64,
    pub ribs: u32,
    pub rings: u32,
    /// Length of each of the two ramps, and the floor of the platform they lead to.
    pub ramp: f64,
    pub platform: f64,
    /// Mirrors of the cone round and up.
    pub mirrors: [u32; 2],
}

impl Default for GlassDome {
    fn default() -> Self {
        Self {
            diameter: 40.0,
            height: 23.5,
            opening: 8.0,
            ribs: 24,
            rings: 17,
            ramp: 230.0,
            platform: 40.7,
            mirrors: [30, 12],
        }
    }
}

/// Sizes in metres.
#[derive(Clone, Debug, PartialEq)]
pub struct ReichstagSpec {
    pub length: f64,
    pub depth: f64,
    /// Side of the corner towers, and their height.
    pub tower: f64,
    pub tower_height: f64,
    /// Ground to the top of the main cornice.
    pub eaves: f64,
    /// The roof terrace the dome stands on.
    pub terrace: f64,
    pub bay: f64,
    pub columns: u32,
    pub inscription: String,
    pub dome: GlassDome,
    pub stuff: Stuff,
}

impl Default for ReichstagSpec {
    fn default() -> Self {
        Self {
            length: 137.4,
            depth: 97.2,
            tower: 17.5,
            tower_height: 34.0,
            eaves: 22.7,
            terrace: 24.0,
            bay: 5.3,
            columns: 6,
            inscription: "DEM DEUTSCHEN VOLKE".into(),
            dome: GlassDome::default(),
            stuff: Stuff::Sandstone,
        }
    }
}

/// Lines that follow from the spec.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReichstagPlan {
    pub hx: f64,
    pub hz: f64,
    /// Top of the socle and of the rusticated ground floor, foot of the giant order.
    pub socle: f64,
    pub ground: f64,
    pub order: f64,
    /// Foot of the architrave and width of the pilasters.
    pub architrave: f64,
    pub pilaster: f64,
    /// Inner courts: x from, x to; half length in z.
    pub court: [f64; 3],
}

const SETBACK: f64 = 1.0;

impl ReichstagSpec {
    pub fn plan(&self) -> ReichstagPlan {
        let (hx, hz) = (self.length * 0.5, self.depth * 0.5);
        let order = 7.2;
        // giant order of ten diameters plus an entablature of two and a half
        let pilaster = (self.eaves - order) / 12.5;
        let wing = (self.depth * 0.216).max(8.0);
        ReichstagPlan {
            hx,
            hz,
            socle: 1.2,
            ground: 6.6,
            order,
            architrave: order + 10.0 * pilaster,
            pilaster,
            court: [self.dome.diameter * 0.5 + 1.5, hx - wing, hz - wing],
        }
    }
    fn check(&self) -> Result<(), ClassicalError> {
        check_size("depth", self.depth, 40.0, 200.0)?;
        check_size("length", self.length, self.depth, 300.0)?;
        check_size("tower", self.tower, 8.0, self.depth * 0.3)?;
        check_size("eaves", self.eaves, 16.0, 40.0)?;
        check_size("terrace", self.terrace, self.eaves, self.eaves + 3.0)?;
        check_size(
            "tower height",
            self.tower_height,
            self.eaves + 7.0,
            self.eaves + 30.0,
        )?;
        check_size("bay", self.bay, 3.5, 9.0)?;
        check_count("columns", self.columns, 2, 12)?;
        let d = &self.dome;
        check_size(
            "dome diameter",
            d.diameter,
            10.0,
            (self.length * 0.5 - (self.depth * 0.216).max(8.0)) * 2.0 - 12.0,
        )?;
        check_size(
            "dome diameter",
            d.diameter,
            10.0,
            self.depth - 2.0 * (self.depth * 0.216).max(8.0) - 4.0,
        )?;
        check_size("dome height", d.height, d.diameter * 0.3, d.diameter * 1.2)?;
        check_size("opening", d.opening, 1.0, d.diameter * 0.5)?;
        check_count("ribs", d.ribs, 8, 64)?;
        check_count("rings", d.rings, 4, 40)?;
        check_size(
            "platform",
            d.platform,
            self.terrace + d.height * 0.4,
            self.terrace + d.height * 0.85,
        )?;
        check_size("ramp", d.ramp, d.diameter * 2.0, d.diameter * 12.0)?;
        check_count("mirrors round", d.mirrors[0], 6, 80)?;
        check_count("mirrors up", d.mirrors[1], 3, 40)?;
        let span = f64::from(self.columns - 1) * 5.0 + 5.0;
        check_size("portico", span, 5.0, self.length - 2.0 * self.tower - 10.0)
    }
}

// ---------------------------------------------------------------------------------------------
// Helpers

fn flat(origin: DVec3, out: DVec3) -> Face {
    Face::Flat { origin, out }
}
/// `u` of a world point on a face.
fn u_of(f: &Face, p: DVec3) -> f64 {
    match *f {
        Face::Flat { origin, out } => (p - origin).dot(DVec3::Y.cross(out)),
        Face::Arc { .. } => 0.0,
    }
}
fn out_of(f: &Face) -> DVec3 {
    match *f {
        Face::Flat { out, .. } => out,
        Face::Arc { .. } => DVec3::Z,
    }
}

/// Moulding run along a closed or open line, cut into stones about `stone` long.
fn band(
    m: &mut BuildingModel,
    pts: Vec<DVec3>,
    closed: bool,
    profile: &[DVec2],
    stone: f64,
    stuff: Stuff,
) {
    let run = Run::new(pts, closed);
    for (a, c) in run.stones(stone, &[]) {
        m.once(
            run_profile(profile, &run.frames(a + 0.001, c - 0.001), false),
            stuff,
        );
    }
}

/// Points of a level rectangle in the order the moulding runs want.
fn rect_pts(x: [f64; 2], z: [f64; 2], y: f64) -> Vec<DVec3> {
    vec![
        v3(x[0], y, z[1]),
        v3(x[1], y, z[1]),
        v3(x[1], y, z[0]),
        v3(x[0], y, z[0]),
    ]
}

/// Takes a mesh drawn in (x, y, z) into a frame at `o` with the axes `e1`, `e2`, `n`.
fn framed(mut m: PieceMesh, o: DVec3, e1: DVec3, e2: DVec3, n: DVec3) -> PieceMesh {
    for v in &mut m.vertices {
        let p = DVec3::from(v.pos.map(f64::from));
        v.pos = (o + e1 * p.x + e2 * p.y + n * p.z).as_vec3().to_array();
        let q = DVec3::from(v.normal.map(f64::from));
        v.normal = (e1 * q.x + e2 * q.y + n * q.z).as_vec3().to_array();
    }
    m
}

/// Flat pane on four corners of a plane quad, `t` thick towards `n`, about its own middle.
fn pane(c: [DVec3; 4], t: f64, n: DVec3) -> (PieceMesh, DVec3) {
    let mid = (c[0] + c[1] + c[2] + c[3]) * 0.25;
    let e1 = (c[1] - c[0]).normalize_or(DVec3::X);
    let e2 = n.cross(e1).normalize_or(DVec3::Y);
    let n = e1.cross(e2);
    let p: Vec<DVec2> = c
        .iter()
        .map(|q| v2((*q - mid).dot(e1), (*q - mid).dot(e2)))
        .collect();
    let p = if (p[1] - p[0]).perp_dot(p[2] - p[1]) < 0.0 {
        p.into_iter().rev().collect()
    } else {
        p
    };
    (
        framed(
            plate(&p, 0.0, t, (t * 0.25).min(0.01)),
            DVec3::ZERO,
            e1,
            e2,
            n,
        ),
        mid,
    )
}

/// Mesh about the world origin moved so that its middle is its origin; returns the middle.
fn centred(mut m: PieceMesh) -> (PieceMesh, DVec3) {
    let (mut lo, mut hi) = (DVec3::MAX, DVec3::MIN);
    for v in &m.vertices {
        let p = DVec3::from(v.pos.map(f64::from));
        (lo, hi) = (lo.min(p), hi.max(p));
    }
    let mid = (lo + hi) * 0.5;
    for v in &mut m.vertices {
        v.pos = (DVec3::from(v.pos.map(f64::from)) - mid)
            .as_vec3()
            .to_array();
    }
    (m, mid)
}

/// The same shape round the vertical axis `n` times, the first copy at `mid`.
fn round_copies(m: &mut BuildingModel, shape: u32, mid: DVec3, base: DVec3, n: u32, skip: f64) {
    for i in 0..n {
        let turn = DMat3::from_rotation_y(TAU * f64::from(i) / f64::from(n) + skip);
        m.place(shape, base + turn * mid, turn, DVec3::ONE);
    }
}

// Stroke letters on a grid four wide and six high.
fn strokes(c: char) -> &'static [&'static [(f64, f64)]] {
    match c {
        'D' => &[
            &[(0.0, 0.0), (0.0, 6.0)],
            &[
                (0.0, 6.0),
                (2.5, 6.0),
                (4.0, 4.5),
                (4.0, 1.5),
                (2.5, 0.0),
                (0.0, 0.0),
            ],
        ],
        'E' => &[
            &[(4.0, 6.0), (0.0, 6.0), (0.0, 0.0), (4.0, 0.0)],
            &[(0.0, 3.0), (3.0, 3.0)],
        ],
        'M' => &[&[(0.0, 0.0), (0.0, 6.0), (2.0, 2.5), (4.0, 6.0), (4.0, 0.0)]],
        'U' => &[&[
            (0.0, 6.0),
            (0.0, 1.5),
            (1.0, 0.0),
            (3.0, 0.0),
            (4.0, 1.5),
            (4.0, 6.0),
        ]],
        'T' => &[&[(0.0, 6.0), (4.0, 6.0)], &[(2.0, 6.0), (2.0, 0.0)]],
        'S' => &[&[
            (4.0, 5.0),
            (3.0, 6.0),
            (1.0, 6.0),
            (0.0, 5.0),
            (0.0, 4.0),
            (1.0, 3.0),
            (3.0, 3.0),
            (4.0, 2.0),
            (4.0, 1.0),
            (3.0, 0.0),
            (1.0, 0.0),
            (0.0, 1.0),
        ]],
        'C' => &[&[
            (4.0, 5.0),
            (3.0, 6.0),
            (1.0, 6.0),
            (0.0, 5.0),
            (0.0, 1.0),
            (1.0, 0.0),
            (3.0, 0.0),
            (4.0, 1.0),
        ]],
        'H' => &[
            &[(0.0, 0.0), (0.0, 6.0)],
            &[(4.0, 0.0), (4.0, 6.0)],
            &[(0.0, 3.0), (4.0, 3.0)],
        ],
        'N' => &[&[(0.0, 0.0), (0.0, 6.0), (4.0, 0.0), (4.0, 6.0)]],
        'V' => &[&[(0.0, 6.0), (2.0, 0.0), (4.0, 6.0)]],
        'O' => &[&[
            (1.0, 0.0),
            (0.0, 1.0),
            (0.0, 5.0),
            (1.0, 6.0),
            (3.0, 6.0),
            (4.0, 5.0),
            (4.0, 1.0),
            (3.0, 0.0),
            (1.0, 0.0),
        ]],
        'L' => &[&[(0.0, 6.0), (0.0, 0.0), (4.0, 0.0)]],
        'K' => &[
            &[(0.0, 0.0), (0.0, 6.0)],
            &[(4.0, 6.0), (0.0, 2.5)],
            &[(1.3, 3.6), (4.0, 0.0)],
        ],
        'R' => &[
            &[
                (0.0, 0.0),
                (0.0, 6.0),
                (3.0, 6.0),
                (4.0, 5.0),
                (4.0, 4.0),
                (3.0, 3.0),
                (0.0, 3.0),
            ],
            &[(2.0, 3.0), (4.0, 0.0)],
        ],
        'A' => &[
            &[(0.0, 0.0), (2.0, 6.0), (4.0, 0.0)],
            &[(0.8, 2.4), (3.2, 2.4)],
        ],
        'I' => &[&[(2.0, 0.0), (2.0, 6.0)]],
        'G' => &[&[
            (4.0, 5.0),
            (3.0, 6.0),
            (1.0, 6.0),
            (0.0, 5.0),
            (0.0, 1.0),
            (1.0, 0.0),
            (3.0, 0.0),
            (4.0, 1.0),
            (4.0, 3.0),
            (2.2, 3.0),
        ]],
        _ => &[],
    }
}

/// One letter `h` high standing on `(0, 0)` in the XY plane, standing out along +Z.
fn letter(c: char, h: f64, out: f64) -> PieceMesh {
    let k = h / 6.0;
    let w = 0.85 * k;
    let mut m = PieceMesh::default();
    for s in strokes(c) {
        for pair in s.windows(2) {
            let (a, b) = (v2(pair[0].0, pair[0].1) * k, v2(pair[1].0, pair[1].1) * k);
            let d = (b - a).normalize_or(DVec2::X);
            let (a, b) = (a - d * w * 0.5, b + d * w * 0.5);
            let n = d.perp() * w * 0.5;
            join(
                &mut m,
                &plate(&[a - n, b - n, b + n, a + n], 0.0, out, w * 0.15),
            );
        }
    }
    m
}

/// Lays a line of letters centred on `u` of a face, feet at `y`. Returns the pieces.
fn inscription(
    m: &mut BuildingModel,
    f: &Face,
    text: &str,
    u: f64,
    y: f64,
    h: f64,
    stuff: Stuff,
) -> usize {
    let k = h / 6.0;
    let adv = |c: char| if c == ' ' { 3.0 * k } else { 5.6 * k };
    let total: f64 = text.chars().map(adv).sum::<f64>() - 1.6 * k;
    let mut at = u - total * 0.5;
    let mut n = 0;
    for c in text.chars() {
        if c != ' ' {
            let mesh = letter(c, h, 0.04);
            if !mesh.indices.is_empty() {
                let s = m.shape(mesh, stuff);
                let (p, o) = f.at(at, y, 0.0);
                m.stand(s, p, o.x.atan2(o.z));
                n += 1;
            }
        }
        at += adv(c);
    }
    n
}

/// Shapes shared by all fronts.
struct Kit {
    blocks: Blocks,
    rustic: AshlarSpec,
    smooth: AshlarSpec,
    big: AshlarSpec,
    ground_w: WindowShapes,
    main_w: [WindowShapes; 2],
    upper_w: WindowShapes,
    door: WindowShapes,
    court_w: WindowShapes,
    pil: ColumnShapes,
    small_pil: ColumnShapes,
}

/// What a bay of a front holds.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Bay {
    Windows,
    Doors,
    Blank,
}

// window rows: sill, width, height
const GROUND: [f64; 3] = [2.3, 1.8, 2.8];
const MAIN: [f64; 3] = [8.2, 2.3, 5.2];
const UPPER: [f64; 3] = [15.3, 2.0, 2.7];
const DOOR: [f64; 3] = [7.2, 2.9, 5.6];

/// One stretch of an outer front between pilaster stations `us`, from the ground up to the
/// architrave. `ground` false leaves the ground floor out (where a podium stands before it).
fn front(
    m: &mut BuildingModel,
    k: &mut Kit,
    p: &ReichstagPlan,
    f: &Face,
    us: &[f64],
    bays: &dyn Fn(usize) -> Bay,
    ground: bool,
) {
    let u = [us[0], us[us.len() - 1]];
    let mut low = Vec::new();
    let mut high = Vec::new();
    for (i, w) in us.windows(2).enumerate() {
        let c = (w[0] + w[1]) * 0.5;
        match bays(i) {
            Bay::Windows => {
                low.push(Hole {
                    u: [c - GROUND[1] * 0.5, c + GROUND[1] * 0.5],
                    y: [GROUND[0], GROUND[0] + GROUND[2]],
                });
                high.push(Hole {
                    u: [c - MAIN[1] * 0.5, c + MAIN[1] * 0.5],
                    y: [MAIN[0], MAIN[0] + MAIN[2]],
                });
                high.push(Hole {
                    u: [c - UPPER[1] * 0.5, c + UPPER[1] * 0.5],
                    y: [UPPER[0], UPPER[0] + UPPER[2]],
                });
            }
            Bay::Doors => {
                high.push(Hole {
                    u: [c - DOOR[1] * 0.5, c + DOOR[1] * 0.5],
                    y: [DOOR[0], DOOR[0] + DOOR[2]],
                });
                high.push(Hole {
                    u: [c - UPPER[1] * 0.5, c + UPPER[1] * 0.5],
                    y: [UPPER[0], UPPER[0] + UPPER[2]],
                });
            }
            Bay::Blank => {}
        }
    }
    if ground {
        ashlar(m, &mut k.blocks, f, u, [p.socle, p.ground], &low, &k.rustic);
    }
    ashlar(
        m,
        &mut k.blocks,
        f,
        u,
        [p.ground + 0.6, p.architrave],
        &high,
        &k.smooth,
    );
    for (i, w) in us.windows(2).enumerate() {
        let c = (w[0] + w[1]) * 0.5;
        match bays(i) {
            Bay::Windows => {
                if ground {
                    k.ground_w.put(m, f, c, GROUND[0]);
                }
                k.main_w[i % 2].put(m, f, c, MAIN[0]);
                k.upper_w.put(m, f, c, UPPER[0]);
            }
            Bay::Doors => {
                k.door.put(m, f, c, DOOR[0]);
                k.upper_w.put(m, f, c, UPPER[0]);
            }
            Bay::Blank => {}
        }
    }
    let yaw = {
        let o = out_of(f);
        o.x.atan2(o.z)
    };
    let last = us.len() - 1;
    for (i, &s) in us.iter().enumerate() {
        // the end pilasters keep clear of the tower beside them
        let s = if i == 0 {
            s + p.pilaster * 0.6
        } else if i == last {
            s - p.pilaster * 0.6
        } else {
            s
        };
        let (at, _) = f.at(s, p.order, 0.0);
        stand_column(m, &k.pil, at, yaw, DVec3::ONE);
    }
}

/// Stations `n` bays apart between `a` and `b`.
fn stations(a: f64, b: f64, bay: f64) -> Vec<f64> {
    let n = ((b - a) / bay).round().max(1.0);
    (0..=n as usize)
        .map(|i| a + (b - a) * i as f64 / n)
        .collect()
}

/// Builds the Reichstag with its dome.
pub fn reichstag(s: &ReichstagSpec) -> Result<BuildingModel, ClassicalError> {
    s.check()?;
    let p = s.plan();
    let st = s.stuff;
    let (hx, hz, t) = (p.hx, p.hz, s.tower);
    let e = SETBACK;
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let pil_spec = ColumnSpec {
        height: Some(10.0 * p.pilaster),
        fluted: true,
        ..ColumnSpec::new(Order::Corinthian, p.pilaster, st)
    };
    let pil = pilaster_shapes(&mut m, &pil_spec, p.pilaster, 0.24);
    let stage = [p.architrave + 2.5 * p.pilaster + 0.4, s.tower_height - 1.4];
    let sp = (stage[1] - stage[0]) / 12.5;
    let small_pil = pilaster_shapes(
        &mut m,
        &ColumnSpec {
            height: Some(10.0 * sp),
            fluted: true,
            ..ColumnSpec::new(Order::Corinthian, sp, st)
        },
        sp,
        0.16,
    );
    let win = |m: &mut BuildingModel, r: [f64; 3], hood: Hood, sur: f64| {
        window_shapes(
            m,
            &WindowSpec {
                width: r[1],
                height: r[2],
                panes: [2, 3],
                surround: sur,
                hood,
                back: 0.18,
                stuff: st,
            },
        )
    };
    let mut k = Kit {
        blocks: Blocks::default(),
        rustic: AshlarSpec {
            thick: 0.9,
            course: 0.6,
            length: 1.6,
            edge: 0.05,
            stuff: st,
        },
        smooth: AshlarSpec {
            thick: 0.9,
            course: 0.62,
            length: 1.7,
            edge: 0.012,
            stuff: st,
        },
        big: AshlarSpec {
            thick: 0.6,
            course: 1.15,
            length: 3.0,
            edge: 0.01,
            stuff: st,
        },
        ground_w: win(&mut m, GROUND, Hood::None, 0.2),
        main_w: [
            win(&mut m, MAIN, Hood::Triangular, 0.26),
            win(&mut m, MAIN, Hood::Segmental, 0.26),
        ],
        upper_w: win(&mut m, UPPER, Hood::Flat, 0.2),
        door: win(&mut m, DOOR, Hood::Triangular, 0.32),
        court_w: win(&mut m, [0.0, 2.0, 3.0], Hood::None, 0.0),
        pil,
        small_pil,
    };

    // ---- the wings between the towers ----
    let west = flat(v3(0.0, 0.0, hz - e), DVec3::Z);
    let east = flat(v3(0.0, 0.0, -hz + e), DVec3::NEG_Z);
    let north = flat(v3(hx - e, 0.0, 0.0), DVec3::X);
    let south = flat(v3(-hx + e, 0.0, 0.0), DVec3::NEG_X);
    let half_portico = f64::from(s.columns - 1) * 2.5 + 2.5;
    for (f, a, b) in [
        (west, v3(-hx + t, 0.0, hz - e), v3(hx - t, 0.0, hz - e)),
        (east, v3(hx - t, 0.0, -hz + e), v3(-hx + t, 0.0, -hz + e)),
        (north, v3(hx - e, 0.0, hz - t), v3(hx - e, 0.0, -hz + t)),
        (south, v3(-hx + e, 0.0, -hz + t), v3(-hx + e, 0.0, hz - t)),
    ] {
        let (ua, ub) = (u_of(&f, a), u_of(&f, b));
        let (ua, ub) = (ua.min(ub), ua.max(ub));
        let mid = (ua + ub) * 0.5;
        if f == west {
            // wings, then the frontispiece behind the portico with its doors
            for (a, b) in [(ua, mid - half_portico), (mid + half_portico, ub)] {
                front(
                    &mut m,
                    &mut k,
                    &p,
                    &f,
                    &stations(a, b, s.bay),
                    &|_| Bay::Windows,
                    true,
                );
            }
            let mut us = vec![mid - half_portico];
            us.extend((0..s.columns).map(|i| mid - half_portico + 2.5 + 5.0 * f64::from(i)));
            us.push(mid + half_portico);
            let n = us.len() - 1;
            let doors = move |i: usize| {
                if i == 0 || i == n - 1 {
                    Bay::Blank
                } else if i.abs_diff((n - 1) / 2) <= 1 {
                    Bay::Doors
                } else {
                    Bay::Windows
                }
            };
            front(&mut m, &mut k, &p, &f, &us, &doors, false);
        } else {
            front(
                &mut m,
                &mut k,
                &p,
                &f,
                &stations(ua, ub, s.bay),
                &|_| Bay::Windows,
                true,
            );
        }
    }

    // ---- the four towers ----
    let top_band = p.architrave + 2.5 * p.pilaster;
    for (sx, sz) in [(1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)] {
        let x = [sx * (hx - t), sx * hx];
        let z = [sz * (hz - t), sz * hz];
        let (x, z) = (
            [x[0].min(x[1]), x[0].max(x[1])],
            [z[0].min(z[1]), z[0].max(z[1])],
        );
        let mid = v3(sx * (hx - t * 0.5), 0.0, sz * (hz - t * 0.5));
        let faces = [
            (flat(v3(mid.x, 0.0, sz * hz), DVec3::Z * sz), true),
            (flat(v3(sx * hx, 0.0, mid.z), DVec3::X * sx), true),
            (flat(v3(mid.x, 0.0, sz * (hz - t)), DVec3::Z * -sz), false),
            (flat(v3(sx * (hx - t), 0.0, mid.z), DVec3::X * -sx), false),
        ];
        for (fi, (f, outer)) in faces.iter().enumerate() {
            let half = t * 0.5;
            let c = u_of(f, mid);
            // the side faces stop where the other faces stand in front of them
            let trim = if fi % 2 == 1 { 0.9 } else { 0.0 };
            let u = [c - half + trim, c + half - trim];
            if *outer {
                let us = stations(u[0], u[1], t / 3.0);
                front(&mut m, &mut k, &p, f, &us, &|_| Bay::Windows, true);
            } else {
                // only the return of a metre in front of the wing shows below the roof
                let ends = if fi == 2 {
                    [v3(sx * (hx - e), 0.0, 0.0), v3(sx * hx, 0.0, 0.0)]
                } else {
                    [v3(0.0, 0.0, sz * (hz - e)), v3(0.0, 0.0, sz * hz)]
                };
                let (a, b) = (u_of(f, ends[0]), u_of(f, ends[1]));
                let ret = [a.min(b).max(u[0]), a.max(b).min(u[1])];
                if ret[1] - ret[0] > 0.05 {
                    ashlar(
                        &mut m,
                        &mut k.blocks,
                        f,
                        ret,
                        [p.socle, p.ground],
                        &[],
                        &k.rustic,
                    );
                    ashlar(
                        &mut m,
                        &mut k.blocks,
                        f,
                        ret,
                        [p.ground + 0.6, top_band],
                        &[],
                        &k.smooth,
                    );
                }
            }
            // the upper stage on all four faces
            let us = stations(u[0], u[1], t / 3.0);
            let mut holes = Vec::new();
            for w in us.windows(2) {
                let c = (w[0] + w[1]) * 0.5;
                holes.push(Hole {
                    u: [c - 1.0, c + 1.0],
                    y: [stage[0] + 1.2, stage[0] + 1.2 + (10.0 * sp - 2.4).min(4.2)],
                });
            }
            ashlar(
                &mut m,
                &mut k.blocks,
                f,
                u,
                [top_band + 0.4, stage[0] + 10.0 * sp],
                &holes,
                &k.smooth,
            );
            let yaw = {
                let o = out_of(f);
                o.x.atan2(o.z)
            };
            for w in us.windows(2) {
                let c = (w[0] + w[1]) * 0.5;
                k.court_w.put(&mut m, f, c, stage[0] + 1.2);
            }
            for &q in &[u[0] + sp * 0.7, u[1] - sp * 0.7] {
                let (at, _) = f.at(q, stage[0], 0.0);
                stand_column(&mut m, &k.small_pil, at, yaw, DVec3::ONE);
            }
        }
        // bands round the tower: foot of the upper stage, its entablature, parapet
        let foot = [
            v2(-0.6, 0.0),
            v2(0.30, 0.0),
            v2(0.30, 0.25),
            v2(0.20, 0.32),
            v2(0.12, 0.4),
            v2(-0.6, 0.4),
        ];
        band(&mut m, rect_pts(x, z, top_band), true, &foot, 2.0, st);
        let eh = 2.5 * sp;
        let a = 0.75 * sp;
        let arch = [
            v2(-0.6, 0.0),
            v2(0.18, 0.0),
            v2(0.18, 0.5 * a),
            v2(0.24, 0.55 * a),
            v2(0.24, a),
            v2(-0.6, a),
        ];
        let ey = stage[0] + 10.0 * sp;
        band(&mut m, rect_pts(x, z, ey), true, &arch, 2.0, st);
        band(
            &mut m,
            rect_pts(x, z, ey + a),
            true,
            &[
                v2(-0.6, 0.0),
                v2(0.16, 0.0),
                v2(0.16, 0.75 * sp),
                v2(-0.6, 0.75 * sp),
            ],
            2.0,
            st,
        );
        let mut cp = cornice_profile(1.0 * sp + 0.2, eh - 1.5 * sp);
        cp.insert(0, v2(-0.6, 0.0));
        cp.push(v2(-0.6, eh - 1.5 * sp));
        band(&mut m, rect_pts(x, z, ey + 1.5 * sp), true, &cp, 2.0, st);
        let top = ey + eh;
        let bs = BalustradeSpec::new(s.tower_height - top, st);
        let inset = 0.4;
        let run = Run::new(
            rect_pts(
                [x[0] + inset, x[1] - inset],
                [z[0] + inset, z[1] - inset],
                top,
            ),
            true,
        );
        let l = run.length();
        let posts: Vec<f64> = (0..16).map(|i| l * f64::from(i) / 16.0).collect();
        balustrade(&mut m, &run, &posts, &bs);
        // roof of the tower
        let n = (t / 3.5).round().max(1.0);
        for i in 0..n as usize {
            for j in 0..n as usize {
                let (a0, a1) = (
                    x[0] + 0.9 + (t - 1.8) * i as f64 / n,
                    x[0] + 0.9 + (t - 1.8) * (i + 1) as f64 / n,
                );
                let (b0, b1) = (
                    z[0] + 0.9 + (t - 1.8) * j as f64 / n,
                    z[0] + 0.9 + (t - 1.8) * (j + 1) as f64 / n,
                );
                m.block(
                    v3(a0, top - 0.3, b0),
                    v3(a1 - 0.005, top, b1 - 0.005),
                    0.01,
                    Stuff::Zinc,
                );
            }
        }
    }

    // ---- bands all round: socle, cordon, entablature, then the balustrade ----
    let outline = vec![
        v3(-hx, 0.0, hz),
        v3(-hx + t, 0.0, hz),
        v3(-hx + t, 0.0, hz - e),
        v3(hx - t, 0.0, hz - e),
        v3(hx - t, 0.0, hz),
        v3(hx, 0.0, hz),
        v3(hx, 0.0, hz - t),
        v3(hx - e, 0.0, hz - t),
        v3(hx - e, 0.0, -hz + t),
        v3(hx, 0.0, -hz + t),
        v3(hx, 0.0, -hz),
        v3(hx - t, 0.0, -hz),
        v3(hx - t, 0.0, -hz + e),
        v3(-hx + t, 0.0, -hz + e),
        v3(-hx + t, 0.0, -hz),
        v3(-hx, 0.0, -hz),
        v3(-hx, 0.0, -hz + t),
        v3(-hx + e, 0.0, -hz + t),
        v3(-hx + e, 0.0, hz - t),
        v3(-hx, 0.0, hz - t),
    ];
    let at = |y: f64| {
        outline
            .iter()
            .map(|q| *q + DVec3::Y * y)
            .collect::<Vec<_>>()
    };
    let socle = [
        v2(-0.9, 0.0),
        v2(0.45, 0.0),
        v2(0.45, 0.85),
        v2(0.38, 0.92),
        v2(0.30, 1.0),
        v2(0.22, 1.08),
        v2(0.12, 1.14),
        v2(0.0, p.socle),
        v2(-0.9, p.socle),
    ];
    band(&mut m, at(0.0), true, &socle, 2.0, Stuff::Granite);
    let cordon = [
        v2(-0.9, 0.0),
        v2(0.10, 0.0),
        v2(0.16, 0.10),
        v2(0.30, 0.22),
        v2(0.36, 0.30),
        v2(0.36, 0.52),
        v2(0.40, 0.55),
        v2(0.40, 0.6),
        v2(-0.9, 0.6),
    ];
    band(&mut m, at(p.ground), true, &cordon, 2.0, st);
    let d = p.pilaster;
    let a = 0.75 * d;
    let arch = [
        v2(-0.9, 0.0),
        v2(0.30, 0.0),
        v2(0.30, 0.32 * a),
        v2(0.34, 0.34 * a),
        v2(0.34, 0.66 * a),
        v2(0.38, 0.68 * a),
        v2(0.38, 0.86 * a),
        v2(0.44, 0.92 * a),
        v2(0.46, a),
        v2(-0.9, a),
    ];
    band(&mut m, at(p.architrave), true, &arch, 2.2, st);
    band(
        &mut m,
        at(p.architrave + a),
        true,
        &[
            v2(-0.9, 0.0),
            v2(0.32, 0.0),
            v2(0.32, 0.75 * d),
            v2(-0.9, 0.75 * d),
        ],
        2.2,
        st,
    );
    let ch = d;
    let over = 1.3;
    let mut cp: Vec<DVec2> = cornice_profile(over, ch)
        .into_iter()
        .map(|q| q + v2(0.32, 0.0))
        .collect();
    cp.insert(0, v2(-0.9, 0.0));
    cp.push(v2(-0.9, ch));
    band(&mut m, at(p.architrave + 1.5 * d), true, &cp, 2.2, st);
    // modillions under the corona, along the whole outline
    let mshape = m.shape(modillion(0.26, 0.30, 0.53 * over), st);
    let soffit = p.architrave + 1.5 * d + 0.70 * ch;
    m.bears = false;
    let ring = Run::new(at(soffit), true);
    for (q, o, _) in ring.spread(0.9, 0.32 + 0.27 * over) {
        m.stand(mshape, q, o.x.atan2(o.z));
    }
    m.bears = true;
    // balustrade along the wings, at the edge of the roof
    let eaves = s.eaves;
    let bs = BalustradeSpec::new(1.35, st);
    for (a, b) in [
        (
            v3(-hx + t, eaves, hz - e - 0.5),
            v3(hx - t, eaves, hz - e - 0.5),
        ),
        (
            v3(hx - e - 0.5, eaves, hz - t),
            v3(hx - e - 0.5, eaves, -hz + t),
        ),
        (
            v3(hx - t, eaves, -hz + e + 0.5),
            v3(-hx + t, eaves, -hz + e + 0.5),
        ),
        (
            v3(-hx + e + 0.5, eaves, -hz + t),
            v3(-hx + e + 0.5, eaves, hz - t),
        ),
    ] {
        let run = Run::new(vec![a, b], false);
        let l = run.length();
        let n = (l / s.bay).round().max(1.0);
        let posts: Vec<f64> = (0..=n as usize).map(|i| l * i as f64 / n).collect();
        balustrade(&mut m, &run, &posts, &bs);
    }

    // ---- the west portico: podium, stairs, six columns, entablature with the inscription, pediment ----
    let zc = hz - e + 6.5;
    let axes: Vec<f64> = (0..s.columns)
        .map(|i| -half_portico + 2.5 + 5.0 * f64::from(i))
        .collect();
    let pod = [-half_portico, half_portico];
    let pz = [hz - e - 0.5, zc + 1.6];
    for f in [
        flat(v3(0.0, 0.0, pz[1]), DVec3::Z),
        flat(v3(pod[1], 0.0, 0.0), DVec3::X),
        flat(v3(pod[0], 0.0, 0.0), DVec3::NEG_X),
    ] {
        let o = out_of(&f);
        let (ua, ub) = if o.z > 0.5 {
            (pod[0], pod[1])
        } else {
            let q = [
                u_of(&f, v3(0.0, 0.0, pz[0])),
                u_of(&f, v3(0.0, 0.0, pz[1] - 0.9)),
            ];
            (q[0].min(q[1]), q[0].max(q[1]))
        };
        ashlar(
            &mut m,
            &mut k.blocks,
            &f,
            [ua, ub],
            [p.socle, p.order - 0.3],
            &[],
            &k.rustic,
        );
    }
    band(
        &mut m,
        rect_pts(pod, pz, 0.0),
        true,
        &socle,
        2.0,
        Stuff::Granite,
    );
    let cap = [
        v2(-0.9, 0.0),
        v2(0.10, 0.0),
        v2(0.22, 0.12),
        v2(0.30, 0.22),
        v2(0.30, 0.3),
        v2(-0.9, 0.3),
    ];
    band(
        &mut m,
        rect_pts(pod, pz, p.order - 0.3),
        true,
        &cap,
        2.0,
        st,
    );
    // floor of the portico, granite slabs
    let nx = ((pod[1] - pod[0] - 1.8) / 1.8).round().max(1.0);
    let nz = ((pz[1] - pz[0] - 1.4) / 1.4).round().max(1.0);
    for i in 0..nx as usize {
        for j in 0..nz as usize {
            let a0 = pod[0] + 0.9 + (pod[1] - pod[0] - 1.8) * i as f64 / nx;
            let a1 = pod[0] + 0.9 + (pod[1] - pod[0] - 1.8) * (i + 1) as f64 / nx;
            let b0 = pz[0] + 0.5 + (pz[1] - pz[0] - 1.4) * j as f64 / nz;
            let b1 = pz[0] + 0.5 + (pz[1] - pz[0] - 1.4) * (j + 1) as f64 / nz;
            m.block(
                v3(a0, p.order - 0.3, b0),
                v3(a1 - 0.004, p.order, b1 - 0.004),
                0.008,
                Stuff::Granite,
            );
        }
    }
    // stairs of granite between low walls
    let rise = 0.165;
    let steps = ((p.order - 0.3 - 0.0) / rise).round() as usize;
    let rise = (p.order - 0.3) / steps as f64;
    let tread = 0.40;
    let sw = [pod[0] + 1.2, pod[1] - 1.2];
    for i in 0..steps {
        let z1 = pz[1] + tread * (steps - i) as f64;
        let y1 = rise * (i + 1) as f64;
        let n = ((sw[1] - sw[0]) / 3.2).round().max(1.0);
        for j in 0..n as usize {
            let a0 = sw[0] + (sw[1] - sw[0]) * j as f64 / n;
            let a1 = sw[0] + (sw[1] - sw[0]) * (j + 1) as f64 / n;
            m.block(
                v3(a0, (y1 - 0.45).max(0.0), z1 - tread - 0.05),
                v3(a1 - 0.004, y1, z1),
                0.01,
                Stuff::Granite,
            );
        }
        for side in [sw[0] - 1.2, sw[1]] {
            m.block(
                v3(side, 0.0, z1 - tread),
                v3(side + 1.2, y1 + 0.9, z1),
                0.01,
                st,
            );
        }
    }
    m.bears = true;
    let cols = column_shapes(
        &mut m,
        &ColumnSpec {
            height: Some(10.0 * d),
            fluted: true,
            ..ColumnSpec::new(Order::Corinthian, d, st)
        },
    );
    for &x in &axes {
        stand_column(&mut m, &cols, v3(x, p.order, zc), 0.0, DVec3::ONE);
    }
    let neck = cols.neck;
    let run = Run::new(
        vec![
            v3(axes[0], p.architrave, hz - e),
            v3(axes[0], p.architrave, zc),
            v3(axes[axes.len() - 1], p.architrave, zc),
            v3(axes[axes.len() - 1], p.architrave, hz - e),
        ],
        false,
    );
    let first = run.station(1);
    let bearings: Vec<f64> = axes.iter().map(|x| first + (x - axes[0])).collect();
    entablature(
        &mut m,
        &run,
        &EntablatureSpec {
            order: Order::Corinthian,
            diameter: d,
            tall: 1.0,
            face: neck,
            back: 1.0,
            stone: 2.5,
            bearings,
            triglyphs: vec![],
            crown: false,
            stuff: st,
        },
    );
    let fz = flat(v3(0.0, 0.0, zc + neck), DVec3::Z);
    m.bears = false;
    inscription(
        &mut m,
        &fz,
        &s.inscription,
        0.0,
        p.architrave + 0.75 * d + (0.75 * d - 0.6) * 0.5,
        0.6,
        Stuff::Bronze,
    );
    m.bears = true;
    let half = axes[axes.len() - 1] + neck;
    let ridge = pediment(
        &mut m,
        &PedimentSpec {
            order: Order::Corinthian,
            diameter: d,
            half,
            pitch: 0.24,
            front: zc,
            foot: p.architrave + 2.5 * d,
            back: 1.0,
            stone: 2.0,
            stuff: st,
        },
    );
    // ceiling of the portico and its roof of zinc, standing seams down both slopes
    m.block(
        v3(axes[0] - 0.4, p.architrave - 0.02, hz - e),
        v3(axes[axes.len() - 1] + 0.4, p.architrave + 2.5 * d, zc - 0.6),
        0.01,
        st,
    );
    let foot = p.architrave + 2.5 * d;
    let rise_r = ridge - foot - 0.25;
    let slope = (rise_r / half).atan();
    let len = (half * half + rise_r * rise_r).sqrt();
    let seam = 0.55;
    let n = ((zc - (hz - e)) / seam).round().max(1.0);
    let sheet = m.shape(
        soft_box(
            v3(0.0, 0.0, -0.5 * (zc - hz + e) / n + 0.006),
            v3(len + 0.2, 0.025, 0.5 * (zc - hz + e) / n - 0.006),
            0.004,
        ),
        Stuff::Zinc,
    );
    for side in [-1.0, 1.0] {
        for i in 0..n as usize {
            let z = hz - e + (zc - hz + e) * (i as f64 + 0.5) / n;
            let turn = if side > 0.0 {
                DMat3::from_rotation_z(-slope)
            } else {
                DMat3::from_rotation_z(PI + slope) * DMat3::from_rotation_x(PI)
            };
            let at = v3(0.0, ridge - 0.25, z);
            m.place(sheet, at, turn, DVec3::ONE);
        }
    }
    // the gable over the roof at the back, against the wall
    m.once(
        framed(
            plate(
                &[v2(-half, foot), v2(half, foot), v2(0.0, ridge - 0.2)],
                0.0,
                0.6,
                0.0,
            ),
            v3(0.0, 0.0, hz - e - 0.6),
            DVec3::X,
            DVec3::Y,
            DVec3::Z,
        ),
        st,
    );

    // ---- inner courts, simple: coursed walls with plain windows, paved floors ----
    let [cx0, cx1, cz] = p.court;
    for sx in [-1.0, 1.0] {
        let (xa, xb) = if sx > 0.0 { (cx0, cx1) } else { (-cx1, -cx0) };
        let hall_x = if sx > 0.0 { xa } else { xb };
        let walls = [
            (
                flat(v3(xa, 0.0, 0.0), DVec3::X),
                [-cz + 0.6, cz - 0.6],
                xa == hall_x,
            ),
            (
                flat(v3(xb, 0.0, 0.0), DVec3::NEG_X),
                [-cz + 0.6, cz - 0.6],
                xb == hall_x,
            ),
            (flat(v3(0.0, 0.0, cz), DVec3::NEG_Z), [xa, xb], false),
            (flat(v3(0.0, 0.0, -cz), DVec3::Z), [xa, xb], false),
        ];
        for (f, r, hall) in walls {
            let o = out_of(&f);
            let pts = if o.x.abs() > 0.5 {
                [v3(0.0, 0.0, r[0]), v3(0.0, 0.0, r[1])]
            } else {
                [v3(r[0], 0.0, 0.0), v3(r[1], 0.0, 0.0)]
            };
            let (ua, ub) = (u_of(&f, pts[0]), u_of(&f, pts[1]));
            let u = [ua.min(ub), ua.max(ub)];
            let top = if hall { s.terrace } else { s.eaves - 0.3 };
            let us = stations(u[0], u[1], 4.6);
            let mut holes = Vec::new();
            for w in us.windows(2) {
                let c = (w[0] + w[1]) * 0.5;
                for y in [2.0, 9.0, 15.5] {
                    holes.push(Hole {
                        u: [c - 1.0, c + 1.0],
                        y: [y, y + 3.0],
                    });
                }
            }
            ashlar(&mut m, &mut k.blocks, &f, u, [0.0, top], &holes, &k.big);
            for w in us.windows(2) {
                let c = (w[0] + w[1]) * 0.5;
                for y in [2.0, 9.0, 15.5] {
                    k.court_w.put(&mut m, &f, c, y);
                }
            }
            let line: Vec<DVec3> = [u[0], u[1]].iter().map(|q| f.at(*q, top, 0.0).0).collect();
            let coping = [v2(-0.6, 0.0), v2(0.12, 0.0), v2(0.12, 0.35), v2(-0.6, 0.35)];
            band(&mut m, line, false, &coping, 2.4, st);
        }
        let slab = m.shape(
            soft_box(v3(-1.45, -0.2, -1.45), v3(1.45, 0.0, 1.45), 0.01),
            Stuff::Paving,
        );
        let (nx, nz) = (((xb - xa) / 3.0).round(), ((2.0 * cz) / 3.0).round());
        for i in 0..nx as usize {
            for j in 0..nz as usize {
                let x = xa + (xb - xa) * (i as f64 + 0.5) / nx;
                let z = -cz + 2.0 * cz * (j as f64 + 0.5) / nz;
                m.place(
                    slab,
                    v3(x, 0.0, z),
                    DMat3::IDENTITY,
                    v3(
                        (xb - xa) / nx / 2.9 - 0.002,
                        1.0,
                        2.0 * cz / nz / 2.9 - 0.002,
                    ),
                );
            }
        }
    }
    // the hall rises over the wing roofs to the terrace: walls between the courts
    for sz in [-1.0, 1.0] {
        let f = flat(v3(0.0, 0.0, sz * cz), DVec3::Z * sz);
        let (ua, ub) = (u_of(&f, v3(-cx0, 0.0, 0.0)), u_of(&f, v3(cx0, 0.0, 0.0)));
        ashlar(
            &mut m,
            &mut k.blocks,
            &f,
            [ua.min(ub), ua.max(ub)],
            [s.eaves - 0.3, s.terrace],
            &[],
            &k.big,
        );
    }

    // ---- roofs: the wings a little under the eaves, the hall at the terrace ----
    let g = 3.6;
    let (nx, nz) = (
        ((2.0 * hx - 2.0 * e - 1.0) / g).round(),
        ((2.0 * hz - 2.0 * e - 1.0) / g).round(),
    );
    let (lx, lz) = (
        (2.0 * hx - 2.0 * e - 1.0) / nx,
        (2.0 * hz - 2.0 * e - 1.0) / nz,
    );
    let roof = m.shape(
        soft_box(
            v3(-lx * 0.5 + 0.004, -0.25, -lz * 0.5 + 0.004),
            v3(lx * 0.5 - 0.004, 0.0, lz * 0.5 - 0.004),
            0.01,
        ),
        Stuff::Paving,
    );
    for i in 0..nx as usize {
        for j in 0..nz as usize {
            let x = -hx + e + 0.5 + lx * (i as f64 + 0.5);
            let z = -hz + e + 0.5 + lz * (j as f64 + 0.5);
            let in_court =
                x.abs() > cx0 - lx * 0.5 && x.abs() < cx1 + lx * 0.5 && z.abs() < cz + lz * 0.5;
            let in_hall = x.abs() < cx0 + lx * 0.5 && z.abs() < cz + lz * 0.5;
            let in_tower = x.abs() > hx - t && z.abs() > hz - t;
            if !(in_court || in_hall || in_tower) {
                m.stand(roof, v3(x, s.eaves - 0.3, z), 0.0);
            }
        }
    }
    let r_dome = s.dome.diameter * 0.5;
    let reach = r_dome + 4.0;
    let g = 2.5;
    let (nx, nz) = ((2.0 * cx0 / g).round(), (2.0 * cz / g).round());
    let (lx, lz) = (2.0 * cx0 / nx, 2.0 * cz / nz);
    let hall_slab = m.shape(
        soft_box(
            v3(-lx * 0.5 + 0.004, -0.3, -lz * 0.5 + 0.004),
            v3(lx * 0.5 - 0.004, 0.0, lz * 0.5 - 0.004),
            0.01,
        ),
        Stuff::Paving,
    );
    for i in 0..nx as usize {
        for j in 0..nz as usize {
            let x = -cx0 + lx * (i as f64 + 0.5);
            let z = -cz + lz * (j as f64 + 0.5);
            let far = v2(x.abs() + lx * 0.5, z.abs() + lz * 0.5).length();
            if far > reach {
                m.stand(hall_slab, v3(x, s.terrace, z), 0.0);
            }
        }
    }

    // ---- the dome ----
    dome(&mut m, s, reach)?;

    // ---- floors ----
    let outer: Vec<DVec2> = outline.iter().map(|q| v2(q.x, -q.z)).collect();
    let court = |sx: f64| -> Vec<DVec2> {
        let (a, b) = if sx > 0.0 { (cx0, cx1) } else { (-cx1, -cx0) };
        vec![v2(a, -cz), v2(b, -cz), v2(b, cz), v2(a, cz)]
    };
    for (y, h) in [
        (0.0, p.ground),
        (p.ground, MAIN[0] + MAIN[2] + 0.8 - p.ground),
        (
            MAIN[0] + MAIN[2] + 0.8,
            s.eaves - 0.3 - MAIN[0] - MAIN[2] - 0.8,
        ),
    ] {
        m.storeys.push(Storey {
            outline: outer.clone(),
            holes: vec![court(-1.0), court(1.0)],
            elevation: y,
            height: h,
        });
    }
    let disc: Vec<DVec2> = (0..48)
        .map(|i| {
            let a = TAU * f64::from(i) / 48.0;
            v2(r_dome * a.cos(), r_dome * a.sin())
        })
        .collect();
    m.storeys.push(Storey {
        outline: disc,
        holes: vec![],
        elevation: s.terrace,
        height: s.dome.height,
    });
    Ok(m)
}

/// Radius and height over the terrace of the dome's skin at the share `t` of its profile.
fn dome_profile(g: &GlassDome, t: f64) -> DVec2 {
    let r = g.diameter * 0.5;
    let top = (g.opening * 0.5 / r).clamp(0.01, 0.99).acos();
    let c = g.height / top.sin();
    let a = top * t;
    v2(r * a.cos(), c * a.sin())
}

/// Shares of the profile at equal steps along it, `n + 1` of them.
fn dome_levels(g: &GlassDome, n: u32) -> Vec<f64> {
    let fine = 2000;
    let mut run = vec![0.0];
    for i in 0..fine {
        let (a, b) = (
            dome_profile(g, i as f64 / fine as f64),
            dome_profile(g, (i + 1) as f64 / fine as f64),
        );
        run.push(run[i] + a.distance(b));
    }
    let total = run[fine];
    (0..=n)
        .map(|k| {
            let s = total * f64::from(k) / f64::from(n);
            let i = run.partition_point(|r| *r <= s).clamp(1, fine) - 1;
            (i as f64 + (s - run[i]) / (run[i + 1] - run[i]).max(1e-12)) / fine as f64
        })
        .collect()
}

/// Radius of the dome's skin at a height over the terrace.
fn dome_radius(g: &GlassDome, y: f64) -> f64 {
    let (mut lo, mut hi) = (0.0, 1.0);
    for _ in 0..50 {
        let mid = (lo + hi) * 0.5;
        if dome_profile(g, mid).y < y {
            lo = mid
        } else {
            hi = mid
        }
    }
    dome_profile(g, lo).x
}

/// Points along one helical ramp: radius at each height from `radius`, rising from `y0` to `y1`
/// with the length `len`, starting at the angle `a0`.
fn helix(radius: &dyn Fn(f64) -> f64, y0: f64, y1: f64, len: f64, a0: f64) -> Vec<DVec3> {
    let n = 1600;
    let path = |turn: f64| -> Vec<DVec3> {
        (0..=n)
            .map(|i| {
                let t = f64::from(i) / f64::from(n);
                let y = y0 + (y1 - y0) * t;
                let a = a0 + turn * t;
                let r = radius(y);
                v3(r * a.sin(), y, r * a.cos())
            })
            .collect()
    };
    let length = |p: &[DVec3]| p.windows(2).map(|w| w[0].distance(w[1])).sum::<f64>();
    let (mut lo, mut hi) = (0.5, 40.0);
    for _ in 0..60 {
        let mid = (lo + hi) * 0.5;
        if length(&path(mid)) < len {
            lo = mid
        } else {
            hi = mid
        }
    }
    path((lo + hi) * 0.5)
}

/// Lays Foster's dome on the terrace: ring beam, ribs, rings, glass, the two ramps, the platform
/// and the mirror cone, each part on its own.
fn dome(m: &mut BuildingModel, s: &ReichstagSpec, reach: f64) -> Result<(), ClassicalError> {
    let g = &s.dome;
    let base = v3(0.0, s.terrace, 0.0);
    let n = g.ribs;
    let step = TAU / f64::from(n);
    let lv = dome_levels(g, g.rings);
    let node = |k: usize, i: f64| {
        let q = dome_profile(g, lv[k]);
        let a = step * i;
        base + v3(q.x * a.sin(), q.y, q.x * a.cos())
    };
    // outward normal of the skin at a level, in the plane of rib 0
    let normal = |k: usize| {
        let (a, b) = (
            dome_profile(g, (lv[k] - 0.002).max(0.0)),
            dome_profile(g, (lv[k] + 0.002).min(1.0)),
        );
        let d = (b - a).normalize_or(DVec2::Y);
        v3(d.y, -d.x, 0.0)
    };
    // the normal in the plane of rib 0 is along +Z
    let normal3 = |k: usize| {
        let q = normal(k);
        v3(0.0, q.y, q.x)
    };
    let steel = Stuff::PaintedSteel;
    m.tint = 0.0;
    // ring beam on the terrace
    let (p0, p1) = (node(0, 0.0), node(0, 1.0));
    let (beam, mid) = centred(bar(
        Rolled::Joist(0.7, 1.0, 0.05),
        p0 - base + DVec3::Y * 0.5,
        p1 - base + DVec3::Y * 0.5,
        DVec3::Y,
    ));
    let beam = m.shape(beam, steel);
    round_copies(m, beam, mid, base, n, 0.0);
    // ribs: tapering plate girders, one piece from ring to ring
    let rows = lv.len() - 1;
    for k in 0..rows {
        let depth = 0.95 - 0.55 * k as f64 / rows as f64;
        let (a, b) = (node(k, 0.0) - base, node(k + 1, 0.0) - base);
        let up = (normal3(k) + normal3(k + 1)).normalize_or(DVec3::Z);
        let mesh = bar(
            Rolled::Joist(0.28, depth, 0.035),
            a - up * (depth * 0.5 + 0.02) + DVec3::Y * if k == 0 { 1.0 } else { 0.0 },
            b - up * (depth * 0.5 + 0.02),
            up,
        );
        let (mesh, mid) = centred(mesh);
        let sh = m.shape(mesh, steel);
        round_copies(m, sh, mid, base, n, 0.0);
    }
    // rings: box sections between the ribs, the last one the compression ring at the opening
    for k in 1..=rows {
        let up = normal3(k);
        let (sec, off) = if k == rows {
            (Rolled::Flat(0.9, 0.7), 0.4)
        } else {
            (Rolled::Flat(0.16, 0.26), 0.15)
        };
        let (a, b) = (
            node(k, 0.0) - base - up * off,
            node(k, 1.0) - base - DMat3::from_rotation_y(step) * up * off,
        );
        let (mesh, mid) = centred(bar(sec, a, b, up));
        let sh = m.shape(mesh, steel);
        round_copies(m, sh, mid, base, n, 0.0);
    }
    // glass, laid like scales: each pane stands out a little more at its foot
    m.bears = false;
    m.tint = CLEAR;
    for k in 0..rows {
        let n0 = normal3(k);
        let n1 = normal3(k + 1);
        let shrink = |p: DVec3, q: DVec3| p + (q - p).normalize_or(DVec3::X) * 0.012;
        let (a, b) = (node(k, 0.0) - base, node(k, 1.0) - base);
        let (c, d) = (node(k + 1, 1.0) - base, node(k + 1, 0.0) - base);
        let rb = DMat3::from_rotation_y(step);
        let up = (d - a).normalize_or(DVec3::Y);
        let corners = [
            shrink(a, b) + n0 * 0.10 - up * 0.14,
            shrink(b, a) + rb * n0 * 0.10 - up * 0.14,
            shrink(c, d) + rb * n1 * 0.05,
            shrink(d, c) + n1 * 0.05,
        ];
        let out = (n0 + n1 + rb * (n0 + n1)).normalize_or(DVec3::Z);
        let (mesh, mid) = pane(corners, 0.024, out);
        let sh = m.shape(mesh, Stuff::Glass);
        round_copies(m, sh, mid, base, n, 0.0);
    }
    m.bears = true;
    m.tint = 0.0;

    // floor inside the dome and out to the terrace, round the foot of the cone
    let cone_foot = s.terrace - 10.0;
    let cone_top = g.platform - 2.4;
    let cone_r = |y: f64| {
        let t = ((y - cone_foot) / (cone_top - cone_foot)).clamp(0.0, 1.0);
        1.2 + (g.diameter * 0.195 - 1.2) * t * t
    };
    let inner = cone_r(s.terrace) + 0.4;
    let radii = [
        inner,
        inner + (reach - inner) * 0.3,
        inner + (reach - inner) * 0.55,
        inner + (reach - inner) * 0.78,
        reach,
    ];
    for w in radii.windows(2) {
        let around = ((TAU * w[1]) / 3.0).round().max(8.0) as usize;
        for i in 0..around {
            let (a0, a1) = (
                TAU * i as f64 / around as f64,
                TAU * (i + 1) as f64 / around as f64,
            );
            let p = sector(w[0], w[1] - 0.004, a0, a1 - 0.002, 3);
            let p: Vec<DVec2> = p.iter().map(|q| v2(q.x, -q.y)).collect();
            let mesh = plate(&p, -0.3, 0.0, 0.004);
            // XY plan to XZ: y of the outline becomes z
            let mesh = framed(mesh, base + DVec3::Y * 0.03, DVec3::X, DVec3::Z, DVec3::Y);
            m.once(outward(mesh), Stuff::Paving);
        }
    }

    // the two ramps, of eighteen precast parts each, with glass parapets and steel handrails
    let width = 1.9;
    let clear = 1.25;
    let y0 = s.terrace + 0.35;
    let y1 = g.platform;
    let ramp_r = |y: f64| dome_radius(g, y - s.terrace) - clear - width * 0.5;
    let deck = [
        v2(-width * 0.5, -0.38),
        v2(width * 0.5, -0.38),
        v2(width * 0.5, 0.0),
        v2(-width * 0.5, 0.0),
    ];
    let parapet = |side: f64| {
        let x = side * (width * 0.5 - 0.03);
        [
            v2(x - 0.012, 0.0),
            v2(x + 0.012, 0.0),
            v2(x + 0.012, 1.05),
            v2(x - 0.012, 1.05),
        ]
    };
    for a0 in [0.0, PI] {
        let path = helix(&ramp_r, y0, y1, g.ramp, a0);
        let parts = 18usize;
        let per = (path.len() - 1) / parts;
        for q in 0..parts {
            let end = if q + 1 == parts {
                path.len() - 1
            } else {
                (q + 1) * per
            };
            let seg: Vec<DVec3> = path[q * per..=end]
                .iter()
                .step_by(4)
                .copied()
                .chain([path[end]])
                .collect();
            let mut seg = seg;
            seg.dedup_by(|a, b| a.distance(*b) < 0.05);
            // a joint of 10 mm between the parts
            let trim = |s: &mut Vec<DVec3>| {
                let n = s.len();
                if n >= 2 {
                    s[0] = s[0] + (s[1] - s[0]).normalize_or_zero() * 0.005;
                    s[n - 1] = s[n - 1] + (s[n - 2] - s[n - 1]).normalize_or_zero() * 0.005;
                }
            };
            trim(&mut seg);
            m.bears = true;
            m.once(
                outward(sweep(&deck, &seg, DVec3::Y, false)),
                Stuff::Concrete,
            );
            m.bears = false;
            for side in [-1.0, 1.0] {
                m.tint = CLEAR;
                m.once(
                    outward(sweep(&parapet(side), &seg, DVec3::Y, false)),
                    Stuff::Glass,
                );
                m.tint = 0.0;
                let rail: Vec<DVec3> = seg
                    .windows(2)
                    .map(|w| {
                        let d = (w[1] - w[0]).normalize_or(DVec3::X);
                        let right = d.cross(DVec3::Y).normalize_or(DVec3::X);
                        w[0] + right * side * (width * 0.5 - 0.03) + DVec3::Y * 1.1
                    })
                    .chain([{
                        let n = seg.len();
                        let d = (seg[n - 1] - seg[n - 2]).normalize_or(DVec3::X);
                        seg[n - 1]
                            + d.cross(DVec3::Y).normalize_or(DVec3::X) * side * (width * 0.5 - 0.03)
                            + DVec3::Y * 1.1
                    }])
                    .collect();
                m.once(tube(&rail, 0.025, 8), Stuff::Stainless);
            }
        }
        // brackets from the outer edge of the ramp to every rib it passes
        m.bears = true;
        let mut last = -1i64;
        for (j, q) in path.iter().enumerate() {
            let a = q.x.atan2(q.z).rem_euclid(TAU);
            let rib = (a / step).round() as i64;
            if (a - rib as f64 * step).abs() < 0.01 && rib != last && j > 10 {
                last = rib;
                let flat = v3(q.x, 0.0, q.z).normalize_or(DVec3::Z);
                let r_in = v2(q.x, q.z).length() + width * 0.5;
                let r_out = dome_radius(g, q.y - s.terrace) - 0.35;
                let a_ = v3(flat.x * r_in, q.y - 0.2, flat.z * r_in);
                let b_ = v3(flat.x * r_out, q.y - 0.2, flat.z * r_out);
                if r_out > r_in + 0.1 {
                    m.once(
                        bar(Rolled::Flat(0.16, 0.26), a_, b_, DVec3::Y),
                        Stuff::PaintedSteel,
                    );
                }
            }
        }
    }
    // the platform at the top of the ramps
    let pr = [g.diameter * 0.25, ramp_r(y1) + width * 0.5];
    for i in 0..n as usize {
        let (a0, a1) = (step * i as f64, step * (i + 1) as f64);
        let p: Vec<DVec2> = sector(pr[0], pr[1], a0, a1 - 0.003, 3)
            .iter()
            .map(|q| v2(q.x, -q.y))
            .collect();
        let mesh = framed(
            plate(&p, -0.4, 0.0, 0.004),
            v3(0.0, y1, 0.0),
            DVec3::X,
            DVec3::Z,
            DVec3::Y,
        );
        m.once(outward(mesh), Stuff::Concrete);
    }
    m.bears = false;
    let rim: Vec<DVec3> = (0..=96)
        .map(|i| {
            let a = TAU * f64::from(i) / 96.0;
            v3(pr[0] * a.sin(), y1 + 1.1, pr[0] * a.cos())
        })
        .collect();
    m.once(tube(&rim, 0.03, 8), Stuff::Stainless);
    let ring_glass = [
        v2(-0.012, 0.0),
        v2(0.012, 0.0),
        v2(0.012, 1.05),
        v2(-0.012, 1.05),
    ];
    for i in 0..8 {
        let pts: Vec<DVec3> = (0..=12)
            .map(|j| {
                let a = TAU * (f64::from(i) + f64::from(j) / 12.0) / 8.0;
                v3(pr[0] * a.sin(), y1, pr[0] * a.cos())
            })
            .collect();
        m.tint = CLEAR;
        m.once(
            outward(sweep(&ring_glass, &pts, DVec3::Y, false)),
            Stuff::Glass,
        );
        m.tint = 0.0;
    }

    // the light cone: mirrors on a frame of steel
    let [around, up] = g.mirrors;
    let ys: Vec<f64> = (0..=up)
        .map(|j| cone_foot + (cone_top - cone_foot) * f64::from(j) / f64::from(up))
        .collect();
    let cstep = TAU / f64::from(around);
    let cnode = |j: usize, i: f64| {
        let r = cone_r(ys[j]);
        let a = cstep * i;
        v3(r * a.sin(), ys[j], r * a.cos())
    };
    m.tint = MIRROR;
    for j in 0..up as usize {
        let (a, b, c, d) = (
            cnode(j, 0.0),
            cnode(j, 1.0),
            cnode(j + 1, 1.0),
            cnode(j + 1, 0.0),
        );
        let sh = |p: DVec3, q: DVec3| p + (q - p).normalize_or(DVec3::X) * 0.03;
        let mid_a = cstep * 0.5;
        let outn = v3(mid_a.sin(), 0.0, mid_a.cos());
        let lift = |p: DVec3| p + outn * 0.06;
        let corners = [
            lift(sh(sh(a, b), d)),
            lift(sh(sh(b, a), c)),
            lift(sh(sh(c, d), b)),
            lift(sh(sh(d, c), a)),
        ];
        let slope = (cone_r(ys[j + 1]) - cone_r(ys[j])) / (ys[j + 1] - ys[j]);
        let n = (outn - DVec3::Y * slope).normalize_or(outn);
        let (mesh, mid) = pane(corners, 0.012, n);
        let s_ = m.shape(mesh, Stuff::Glass);
        round_copies(m, s_, mid, DVec3::ZERO, around, 0.0);
    }
    m.tint = 0.0;
    m.bears = true;
    for i in 0..around {
        let pts: Vec<DVec3> = (0..=up as usize).map(|j| cnode(j, f64::from(i))).collect();
        m.once(tube(&pts, 0.045, 6), Stuff::PaintedSteel);
    }
    // the hoops in lengths from rib to rib, as they are bolted
    for j in 0..=up as usize {
        for i in 0..around {
            m.once(
                tube(
                    &[cnode(j, f64::from(i)), cnode(j, f64::from(i + 1))],
                    0.04,
                    6,
                ),
                Stuff::PaintedSteel,
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reichstag_has_the_published_sizes() {
        // 137.4 by 97.2 m (de.wikipedia "Reichstagsgebäude": 138 by 96 m); dome 40 m across,
        // 23.5 m over the 24 m terrace, top at 47 m (bundestag.de, "Die Kuppel")
        let s = ReichstagSpec::default();
        let m = reichstag(&s).unwrap();
        let mut lo = DVec3::MAX;
        let mut hi = DVec3::MIN;
        let mut dome_lo = DVec3::MAX;
        let mut dome_hi = DVec3::MIN;
        for b in m.boxes() {
            let r = b.axes[0].abs() * b.half.x
                + b.axes[1].abs() * b.half.y
                + b.axes[2].abs() * b.half.z;
            if b.center.y > 10.0 && b.center.z < s.depth * 0.5 + 0.5 {
                lo = lo.min(b.center - r);
                hi = hi.max(b.center + r);
            }
            if b.stuff == Stuff::Glass
                && b.center.y > s.terrace
                && b.center.y > 25.0
                && v2(b.center.x, b.center.z).length() > 12.0
                && v2(b.center.x, b.center.z).length() < 21.0
            {
                dome_lo = dome_lo.min(b.center - r);
                dome_hi = dome_hi.max(b.center + r);
            }
        }
        // the cornice and the tower parapets stand a little out of the wall faces
        assert!(
            (hi.x - lo.x - 138.0).abs() < 138.0 * 0.02,
            "length {}",
            hi.x - lo.x
        );
        assert!((s.depth - 96.0).abs() < 96.0 * 0.02);
        let (_, top) = m.bounds().unwrap();
        assert!((top.y - 47.0).abs() < 47.0 * 0.02, "top {}", top.y);
        // the steel is 40 m across (checked exactly on the profile); the panes lie outside it
        let span = dome_hi.x - dome_lo.x;
        assert!(span > 40.0 && span < 40.0 * 1.04, "dome {span}");
        assert!((dome_profile(&s.dome, 0.0).x * 2.0 - 40.0).abs() < 40.0 * 0.02);
        // 24 ribs and 17 rings make 17 rows of 24 panes
        let skin = |b: &crate::building_model::ModelBox| {
            b.center.y > s.terrace
                && (v2(b.center.x, b.center.z).length()
                    - dome_radius(&s.dome, b.center.y - s.terrace))
                .abs()
                    < 0.4
        };
        let panes = m
            .boxes()
            .iter()
            .filter(|b| b.stuff == Stuff::Glass && skin(b))
            .count();
        assert_eq!(panes, 17 * 24);
        let n = m.pieces.len();
        assert!(n > 10_000 && n < 40_000, "{n} pieces");
    }

    #[test]
    fn ramps_are_two_hundred_and_thirty_metres() {
        let s = ReichstagSpec::default();
        let g = &s.dome;
        let r = |y: f64| dome_radius(g, y - s.terrace) - 2.2;
        let p = helix(&r, s.terrace + 0.35, g.platform, g.ramp, 0.0);
        let len: f64 = p.windows(2).map(|w| w[0].distance(w[1])).sum();
        assert!((len - 230.0).abs() < 230.0 * 0.02, "{len}");
        assert!((p[p.len() - 1].y - 40.7).abs() < 1e-6);
        // the dome is 23.5 m high and 40 m across
        assert!((dome_profile(g, 1.0).y - 23.5).abs() < 0.01);
        assert!((dome_profile(g, 0.0).x - 20.0).abs() < 0.01);
    }

    #[test]
    fn reichstag_builds_when_sizes_change() {
        for k in [0.7, 1.4] {
            let d = ReichstagSpec::default();
            let g = d.dome;
            let dome = GlassDome {
                diameter: g.diameter * k,
                height: g.height * k,
                opening: g.opening * k,
                ramp: g.ramp * k,
                platform: d.terrace + (g.platform - d.terrace) * k,
                ..g
            };
            let s = ReichstagSpec {
                length: d.length * k,
                depth: d.depth * k,
                tower: d.tower * k,
                bay: d.bay * k.sqrt(),
                dome,
                ..d.clone()
            };
            let m = reichstag(&s).unwrap();
            assert!(m.pieces.len() < 40_000, "{k}: {}", m.pieces.len());
        }
        let wide = ReichstagSpec {
            dome: GlassDome {
                diameter: 28.0,
                height: 18.0,
                platform: 37.0,
                ..GlassDome::default()
            },
            ..ReichstagSpec::default()
        };
        reichstag(&wide).unwrap();
        assert!(
            reichstag(&ReichstagSpec {
                dome: GlassDome {
                    diameter: 90.0,
                    ..GlassDome::default()
                },
                ..ReichstagSpec::default()
            })
            .is_err()
        );
    }

    #[test]
    fn reichstag_is_the_same_every_time() {
        assert_eq!(
            reichstag(&ReichstagSpec::default()).unwrap(),
            reichstag(&ReichstagSpec::default()).unwrap()
        );
    }
}
