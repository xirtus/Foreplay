// SPDX-License-Identifier: MPL-2.0
//! San Francisco City Hall, Civic Center Plaza and United Nations Plaza
//! (`foreplay-polyamour::sf_civic`).
//!
//! Licensed under `MPL-2.0`.
//!
//! **City Hall** (Bakewell & Brown, Arthur Brown Jr. principal, 1913-1915, Beaux-Arts). Published
//! facts used here (Wikipedia "San Francisco City Hall"; National Register nomination 78000757;
//! SAH Archipedia CA-01-075-0037; SF Planning Civic Center walking tour):
//! - footprint 390 ft along Van Ness Avenue and Polk Street by 273 ft along Grove and McAllister;
//! - the dome rises 307.5 ft to the torch and is 112 ft across, after Mansart's Invalides;
//! - grey Madera County granite on a steel frame; four storeys over a partly exposed basement: a
//!   rusticated base (basement and first floor), a giant order in front of the second and third
//!   floors, and a fourth-storey attic set back behind a balustrade;
//! - long Doric colonnades on the office wings, slightly projecting corner pavilions, pedimented
//!   central porticoes on Polk (east) and Van Ness (west) with six columns: pairs at the ends and
//!   two single columns more widely spaced between, a sculpture group in the pediment, three
//!   arched entrances in the base up a steep flight of steps;
//! - Grove and McAllister fronts: angle pavilions linked by plainer walls with pilasters;
//! - the dome: steel frame sheeted with copper and coated with lead, near black today, its
//!   ornaments, lantern and torch gilded (regilded 1998-99); paired Doric columns round the drum,
//!   four taller arched bays at the cardinal points with urns over their columns; an iron
//!   balustrade round the foot of the lantern; a slender tapering spire with a torch.
//!
//! Everything else (storey heights, column diameter, the split of the dome's height between drum,
//! shell and lantern, bay counts) is estimated from photographs and from the published totals, and
//! marked EST. The NRHP text calls the portico columns Corinthian under a Doric entablature; they
//! read as Doric in photographs and are built Doric here.
//!
//! The dome is `Stuff::Lead`: the copper is sheathed and coated dark, so what shows is a lead-dark
//! skin, not green verdigris. Ribs, garlands, the lantern trim, spire and torch are `Stuff::Gilt`.
//!
//! **Frame.** X east along Fulton Street, Z south, Y up, metres. The Western Addition grid that
//! City Hall and Fulton Street follow is turned about 9.5 degrees anticlockwise from true north
//! (EST, from published coordinates), so "east" here is grid east: Fulton Street's axis. The origin
//! is the middle of City Hall's footprint on the level of Civic Center Plaza; its main (Polk Street)
//! front looks along +X over Civic Center Plaza towards United Nations Plaza.
//!
//! Tints (`ModelPiece::tint`): 0 plain, 1 gilt accent, 2 dark window or door recess, 3 lawn,
//! 4 dark stone (the obelisk).

use crate::building_model::{BuildingModel, Contact, Storey, Stuff};
use crate::building_pieces::PieceMesh;
use crate::building_trim::{join, lathe, soft_box, tube};
use crate::classical::{Frame, Order, run_profile};
use crate::classical_column::{ColumnSpec, ball, pilaster_shapes, stand_column};
use crate::classical_run::{
    BalustradeSpec, ColonnadeSpec, EntablatureSpec, PedimentSpec, Run, balustrade, colonnade,
    entablature, pediment,
};
use crate::classical_wall::{AshlarSpec, Blocks, Face, Hole, arch_cell, ashlar, flight};
use crate::landmark_set::Landmark;
use crate::roman_arch::vault_web;
use crate::suspension_bridge::{placed, prism};
use crate::us_stone::slabs;
use bevy_math::{DMat3, DVec2, DVec3};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

const FT: f64 = 0.3048;
const PLAIN: f32 = 0.0;
const GILT: f32 = 1.0;
const DARK: f32 = 2.0;
const LAWN: f32 = 3.0;
const DARK_STONE: f32 = 4.0;
/// Half the distance of the two columns of a drum pair, in diameters (EST).
const PAIR: f64 = 0.68;

fn v2(x: f64, y: f64) -> DVec2 {
    DVec2::new(x, y)
}
fn v3(x: f64, y: f64, z: f64) -> DVec3 {
    DVec3::new(x, y, z)
}

/// The landmarks of this file, for [`crate::landmark_set::SETS`].
pub const SET: &[Landmark] = &[
    Landmark {
        id: "sf_city_hall",
        name: "San Francisco City Hall",
        place: "San Francisco",
        year: 1915,
        style: "Beaux-Arts",
        build: || city_hall(&CityHallSpec::default()),
    },
    Landmark {
        id: "sf_un_plaza",
        name: "United Nations Plaza",
        place: "San Francisco",
        year: 1975,
        style: "Modernist plaza and fountain",
        build: un_plaza,
    },
];

// ---------------------------------------------------------------------------------------------
// City Hall
// ---------------------------------------------------------------------------------------------

/// Measures of City Hall in metres. `Default` is the real building.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CityHallSpec {
    /// Along Polk Street and Van Ness Avenue (Z): 390 ft.
    pub length: f64,
    /// Along Grove and McAllister Streets (X): 273 ft.
    pub width: f64,
    /// Plaza to the top of the torch: 307.5 ft.
    pub dome_top: f64,
    /// Outside of the dome where it springs from the drum's attic: 112 ft.
    pub dome_diameter: f64,
    /// Top of the rusticated base (basement and first floor). EST 32 ft.
    pub base: f64,
    /// Giant order in front of the second and third floors, base to capital. EST 40 ft.
    pub column_height: f64,
    /// Lower diameter of the giant order. EST 4.75 ft.
    pub diameter: f64,
    /// Fourth-storey attic over the cornice. EST 17 ft.
    pub attic: f64,
    /// Pairs of columns round the drum. EST 16.
    pub drum_pairs: u32,
    /// Gilt ribs on the dome. EST 16.
    pub ribs: u32,
}

impl Default for CityHallSpec {
    fn default() -> Self {
        Self {
            length: 390.0 * FT,
            width: 273.0 * FT,
            dome_top: 307.5 * FT,
            dome_diameter: 112.0 * FT,
            base: 32.0 * FT,
            column_height: 40.0 * FT,
            diameter: 4.75 * FT,
            attic: 17.0 * FT,
            drum_pairs: 16,
            ribs: 16,
        }
    }
}

/// Heights and depths worked out from a spec. Depths are along a front's outward normal from its
/// outermost plane, so negative is inside.
#[derive(Clone, Copy, Debug)]
struct Levels {
    /// Scale of the detail against the real building.
    k: f64,
    d: f64,
    /// Main floor behind the entrances.
    floor: f64,
    base: f64,
    /// Top of the belt course, foot of the giant order.
    sty: f64,
    /// Top of the capitals.
    cap: f64,
    /// Top of the main cornice.
    ent: f64,
    roof: f64,
    /// Wall thickness.
    t: f64,
    /// How far the wings' base stands back from the pavilions'.
    pj: f64,
    /// Upper wall of the corner pavilions.
    pav: f64,
    wing_col: f64,
    mid_col: f64,
    /// Wall behind the colonnades; the attic stands on this line too.
    wall: f64,
    /// Back of the belt course and of the loggia floors.
    back: f64,
}

impl Levels {
    fn of(s: &CityHallSpec) -> Self {
        let k = s.column_height / (40.0 * FT);
        let d = s.diameter;
        let sty = s.base + 0.6 * k;
        let cap = sty + s.column_height;
        let ent = cap + Order::Doric.canon().entablature() * d;
        let (t, pj) = (1.2 * k, 1.2 * k);
        let wing_col = -pj - 0.5 * d - 0.15 * k;
        let wall = wing_col - 0.5 * d - 1.4 * k;
        Self {
            k,
            d,
            floor: 2.6 * k,
            base: s.base,
            sty,
            cap,
            ent,
            roof: ent + s.attic,
            t,
            pj,
            pav: -0.4 * k,
            wing_col,
            mid_col: -0.5 * d - 0.15 * k,
            wall,
            back: wall - t,
        }
    }
}

/// Stages of the dome, from the roof up.
#[derive(Clone, Copy, Debug)]
struct DomeLevels {
    /// Outer radius of the shell at its springing.
    r: f64,
    /// Square pedestal on the roof: half side and top.
    half: f64,
    ped: f64,
    /// Floor of the drum colonnade, foot of its columns.
    drum: f64,
    /// Drum wall and the ring the columns stand on.
    r_wall: f64,
    r_col: f64,
    dd: f64,
    col_h: f64,
    /// Top of the drum's cornice.
    drum_ent: f64,
    spring: f64,
    /// Foot of the lantern, where the shell closes on the eye.
    lantern: f64,
    r_eye: f64,
    top: f64,
}

impl DomeLevels {
    fn of(s: &CityHallSpec, l: &Levels) -> Self {
        let k = l.k;
        let r = s.dome_diameter * 0.5;
        let h = s.dome_top - l.roof;
        // EST: the shares of the height over the roof, read off photographs
        let ped = l.roof + 0.095 * h;
        let drum = ped + 0.8 * k;
        let col_h = 0.17 * h;
        let dd = col_h / 8.5;
        let drum_ent = drum + col_h + Order::Doric.canon().entablature() * dd;
        let r_wall = r - 0.6 * k;
        Self {
            r,
            half: r + 2.6 * k,
            ped,
            drum,
            r_wall,
            r_col: r_wall + 0.5 * dd + 0.45 * k,
            dd,
            col_h,
            drum_ent,
            spring: drum_ent + 0.07 * h,
            lantern: l.roof + 0.76 * h,
            r_eye: 0.24 * r,
            top: s.dome_top,
        }
    }
}

impl CityHallSpec {
    fn check(&self) -> Result<(), String> {
        let pos = |what: &str, v: f64, lo: f64, hi: f64| -> Result<(), String> {
            if v.is_finite() && v >= lo && v <= hi {
                Ok(())
            } else {
                Err(format!(
                    "city hall: {what} = {v:.3} m is outside {lo:.2}..{hi:.2} m"
                ))
            }
        };
        pos("diameter", self.diameter, 0.4, 4.0)?;
        pos(
            "column_height",
            self.column_height,
            6.0 * self.diameter,
            11.0 * self.diameter,
        )?;
        pos("base", self.base, 3.0, self.column_height * 1.5)?;
        pos("attic", self.attic, 1.5, self.column_height)?;
        pos("width", self.width, 12.0 * self.diameter, 200.0)?;
        pos("length", self.length, self.width * 1.1, self.width * 3.0)?;
        pos(
            "dome_diameter",
            self.dome_diameter,
            self.width * 0.2,
            self.width * 0.6,
        )?;
        let l = Levels::of(self);
        pos(
            "dome_top",
            self.dome_top,
            l.roof + self.dome_diameter * 1.2,
            l.roof + self.dome_diameter * 3.0,
        )?;
        if !(8..=40).contains(&self.drum_pairs) || !(4..=64).contains(&self.ribs) {
            return Err("city hall: drum_pairs must be 8..=40 and ribs 4..=64".into());
        }
        Ok(())
    }
}

/// One front of the building: `c` is the middle of its outermost plane at the plaza level, `o`
/// looks out, `half` is half its length. `u` runs along it to the right seen from outside.
#[derive(Clone, Copy, Debug)]
struct Front {
    c: DVec3,
    o: DVec3,
    half: f64,
    long: bool,
}

impl Front {
    fn t(&self) -> DVec3 {
        DVec3::Y.cross(self.o)
    }
    fn p(&self, u: f64, y: f64, z: f64) -> DVec3 {
        self.c + self.t() * u + DVec3::Y * y + self.o * z
    }
    fn yaw(&self) -> f64 {
        self.o.x.atan2(self.o.z)
    }
    fn turn(&self) -> DMat3 {
        DMat3::from_rotation_y(self.yaw())
    }
    fn face(&self, z: f64) -> Face {
        Face::Flat {
            origin: self.c + self.o * z,
            out: self.o,
        }
    }
    /// A mesh drawn with X along the front, Y up and Z out, put at `(u, y, z)`.
    fn mesh(&self, mesh: PieceMesh, u: f64, y: f64, z: f64) -> PieceMesh {
        placed(mesh, self.turn(), self.p(u, y, z))
    }
    fn block(
        &self,
        m: &mut BuildingModel,
        u: [f64; 2],
        y: [f64; 2],
        z: [f64; 2],
        bevel: f64,
        stuff: Stuff,
    ) -> Option<u32> {
        let (a, b) = (self.p(u[0], y[0], z[0]), self.p(u[1], y[1], z[1]));
        m.block(a.min(b), a.max(b), bevel, stuff)
    }
}

/// The four fronts anticlockwise seen from above: Grove (south), Polk (east), McAllister (north),
/// Van Ness (west).
fn fronts(s: &CityHallSpec) -> [Front; 4] {
    let (w, l) = (s.width * 0.5, s.length * 0.5);
    [
        Front {
            c: v3(0.0, 0.0, l),
            o: DVec3::Z,
            half: w,
            long: false,
        },
        Front {
            c: v3(w, 0.0, 0.0),
            o: DVec3::X,
            half: l,
            long: true,
        },
        Front {
            c: v3(0.0, 0.0, -l),
            o: DVec3::NEG_Z,
            half: w,
            long: false,
        },
        Front {
            c: v3(-w, 0.0, 0.0),
            o: DVec3::NEG_X,
            half: l,
            long: true,
        },
    ]
}

/// Sets tint and load flag for what `f` adds.
fn tinted<R>(
    m: &mut BuildingModel,
    tint: f32,
    bears: bool,
    f: impl FnOnce(&mut BuildingModel) -> R,
) -> R {
    let (t, b) = (m.tint, m.bears);
    (m.tint, m.bears) = (tint, bears);
    let r = f(m);
    (m.tint, m.bears) = (t, b);
    r
}

/// Ashlar between `u` on the plane `z` of a front; holes outside the stretch are left out.
#[allow(clippy::too_many_arguments)]
fn wall(
    m: &mut BuildingModel,
    b: &mut Blocks,
    f: &Front,
    u: [f64; 2],
    y: [f64; 2],
    z: f64,
    holes: &[Hole],
    s: &AshlarSpec,
) {
    if u[1] - u[0] < 0.05 || y[1] - y[0] < 0.05 {
        return;
    }
    let inside: Vec<Hole> = holes
        .iter()
        .filter(|h| h.u[0] > u[0] + 0.05 && h.u[1] < u[1] - 0.05 && h.y[0] < y[1] && h.y[1] > y[0])
        .map(|h| Hole {
            u: h.u,
            y: [h.y[0].max(y[0]), h.y[1].min(y[1])],
        })
        .collect();
    ashlar(m, b, &f.face(z), u, y, &inside, s);
}

/// Side wall where a front steps back: at `u` along `f`, between the depths `z`, facing towards
/// `-u` when `toward` is -1 and `+u` when it is 1.
#[allow(clippy::too_many_arguments)]
fn side_wall(
    m: &mut BuildingModel,
    b: &mut Blocks,
    f: &Front,
    u: f64,
    toward: f64,
    z: [f64; 2],
    y: [f64; 2],
    s: &AshlarSpec,
) {
    let out = f.t() * toward;
    let face = Face::Flat {
        origin: f.p(u, 0.0, 0.0),
        out,
    };
    let k = DVec3::Y.cross(out).dot(f.o);
    let (a, c) = (k * z[0], k * z[1]);
    if (a - c).abs() > 0.05 {
        ashlar(m, b, &face, [a.min(c), a.max(c)], y, &[], s);
    }
}

/// A window in a hole of the wall whose face is at depth `z`: glass pane, dark room behind, bronze
/// sash bars and a sill.
#[allow(clippy::too_many_arguments)]
fn window(
    m: &mut BuildingModel,
    f: &Front,
    u: f64,
    y: [f64; 2],
    w: f64,
    z: f64,
    deep: f64,
    k: f64,
) {
    let pane = z - 0.3 * k;
    let (u0, u1) = (u - w * 0.5, u + w * 0.5);
    tinted(m, PLAIN, false, |m| {
        f.block(
            m,
            [u0 + 0.002, u1 - 0.002],
            [y[0] + 0.002, y[1] - 0.002],
            [pane - 0.03, pane],
            0.0,
            Stuff::Glass,
        );
        // sash: a mullion and a transom
        f.block(
            m,
            [u - 0.045 * k, u + 0.045 * k],
            [y[0] + 0.002, y[1] - 0.002],
            [pane, pane + 0.06 * k],
            0.005,
            Stuff::Bronze,
        );
        let h = y[0] + (y[1] - y[0]) * 0.72;
        f.block(
            m,
            [u0 + 0.003, u1 - 0.003],
            [h - 0.045 * k, h + 0.045 * k],
            [pane + 0.001, pane + 0.055 * k],
            0.005,
            Stuff::Bronze,
        );
        f.block(
            m,
            [u0 - 0.12 * k, u1 + 0.12 * k],
            [y[0] - 0.16 * k, y[0]],
            [z, z + 0.1 * k],
            0.01,
            Stuff::Granite,
        );
    });
    tinted(m, DARK, false, |m| {
        f.block(
            m,
            [u0, u1],
            y,
            [z - deep + 0.01, pane - 0.035],
            0.0,
            Stuff::Dark,
        );
    });
}

/// Moulding of `profile` run along `pts` in stones about `stone` long.
fn moulding(
    m: &mut BuildingModel,
    pts: Vec<DVec3>,
    closed: bool,
    profile: &[DVec2],
    stone: f64,
    stuff: Stuff,
) {
    let run = Run::new(pts, closed);
    for (a, c) in run.stones(stone, &[]) {
        let f: Vec<Frame> = run.frames(a + 0.001, c - 0.001);
        m.once(run_profile(profile, &f, false), stuff);
    }
}

/// Triglyphs about `pitch` apart over each straight stretch of a run.
fn even_triglyphs(run: &Run, pitch: f64) -> Vec<f64> {
    let mut v = Vec::new();
    for s in run.stretches() {
        let n = ((s.to - s.from) / pitch).floor().max(1.0);
        v.extend((0..n as usize).map(|i| s.from + (i as f64 + 0.5) * (s.to - s.from) / n));
    }
    v
}

/// Entablature without columns, on a wall with pilasters: `pts` on the top of the capitals.
fn wall_entablature(m: &mut BuildingModel, pts: Vec<DVec3>, l: &Levels, crown: bool) {
    let up = Run::new(pts, false);
    let e = EntablatureSpec {
        order: Order::Doric,
        diameter: l.d,
        tall: 1.0,
        face: 0.36 * l.k,
        back: l.t,
        stone: 2.2 * l.k,
        bearings: Vec::new(),
        triglyphs: even_triglyphs(&up, 1.25 * l.d),
        crown,
        stuff: Stuff::Granite,
    };
    entablature(m, &up, &e);
}

/// Balustrade on the cornice along `pts` (at the top of the cornice).
fn cornice_balustrade(m: &mut BuildingModel, pts: Vec<DVec3>, k: f64) {
    let run = Run::new(pts, false);
    let len = run.length();
    let n = (len / (3.6 * k)).round().max(1.0) as usize;
    let posts: Vec<f64> = (0..=n).map(|i| len * i as f64 / n as f64).collect();
    balustrade(
        m,
        &run,
        &posts,
        &BalustradeSpec::new(1.15 * k, Stuff::Granite),
    );
}

/// Places along a front where the windows of the bays go, and where the columns or pilasters
/// stand, for the long fronts.
struct LongBays {
    /// Corner pavilion width and half the central pavilion.
    pav: f64,
    mid: f64,
    /// Wing column axes (positive side).
    cols: Vec<f64>,
    /// Window middles: wings, pavilions, central.
    wing_win: Vec<f64>,
    pav_win: Vec<f64>,
    mid_win: Vec<f64>,
    /// Portico column axes.
    portico: Vec<f64>,
}

fn long_bays(s: &CityHallSpec, l: &Levels) -> LongBays {
    let half = s.length * 0.5;
    let pav = 0.13 * s.length;
    let mid = 0.105 * s.length;
    let wing = half - pav - mid;
    let n = (wing / (3.2 * l.d)).round().max(2.0) as usize;
    let bay = wing / n as f64;
    let cols: Vec<f64> = (0..n).map(|i| mid + bay * (i as f64 + 0.5)).collect();
    let mut wing_win = Vec::new();
    for i in 1..n {
        let u = mid + bay * i as f64;
        wing_win.extend([u, -u]);
    }
    let p0 = half - pav;
    let pav_win = vec![
        p0 + pav * 0.36,
        p0 + pav * 0.68,
        -(p0 + pav * 0.36),
        -(p0 + pav * 0.68),
    ];
    let a3 = mid - 0.55 * l.d - 0.2 * l.k;
    let a2 = a3 - 2.25 * l.d;
    let a1 = a2 * 0.55;
    let portico = vec![-a3, -a2, -a1, a1, a2, a3];
    LongBays {
        pav,
        mid,
        cols,
        wing_win,
        pav_win,
        mid_win: vec![-(a1 + a2) * 0.5, 0.0, (a1 + a2) * 0.5],
        portico,
    }
}

/// Window and pilaster places of the short fronts.
struct ShortBays {
    pav: f64,
    pilasters: Vec<f64>,
    win: Vec<f64>,
    pav_win: Vec<f64>,
}

fn short_bays(s: &CityHallSpec, l: &Levels) -> ShortBays {
    let half = s.width * 0.5;
    let pav = 0.19 * s.width;
    let mid = half - pav;
    let n = (2.0 * mid / (3.2 * l.d)).round().max(2.0) as usize;
    let bay = 2.0 * mid / n as f64;
    let pilasters = (0..=n).map(|i| -mid + bay * i as f64).collect();
    let win = (0..n).map(|i| -mid + bay * (i as f64 + 0.5)).collect();
    let inner = pav - l.t;
    let pav_win = vec![
        mid + inner * 0.36,
        mid + inner * 0.7,
        -(mid + inner * 0.36),
        -(mid + inner * 0.7),
    ];
    ShortBays {
        pav,
        pilasters,
        win,
        pav_win,
    }
}

fn rustic(l: &Levels) -> AshlarSpec {
    AshlarSpec {
        thick: l.t,
        course: 0.8 * l.k,
        length: 2.0 * l.k,
        edge: 0.055 * l.k,
        stuff: Stuff::Granite,
    }
}

fn smooth(l: &Levels) -> AshlarSpec {
    AshlarSpec {
        thick: l.t,
        course: 0.76 * l.k,
        length: 1.9 * l.k,
        edge: 0.008,
        stuff: Stuff::Granite,
    }
}

/// Belt course over the base and the floor of the loggia behind it, from `z` back to the back of
/// the upper wall, in stones.
fn belt(m: &mut BuildingModel, f: &Front, u: [f64; 2], z: f64, l: &Levels) {
    let len = u[1] - u[0];
    if len < 0.05 {
        return;
    }
    let n = (len / (2.4 * l.k)).round().max(1.0) as usize;
    for i in 0..n {
        let (a, c) = (
            u[0] + len * i as f64 / n as f64,
            u[0] + len * (i + 1) as f64 / n as f64,
        );
        f.block(
            m,
            [a + 0.0015, c - 0.0015],
            [l.base, l.sty],
            [l.back, z + 0.22 * l.k],
            0.012,
            Stuff::Granite,
        );
    }
}

/// Base, belt course and upper walls of one long front, with its columns, pilasters, windows and
/// entablatures, the central portico, its pediment and the steps.
fn long_front(m: &mut BuildingModel, b: &mut Blocks, s: &CityHallSpec, l: &Levels, f: &Front) {
    let k = l.k;
    let lb = long_bays(s, l);
    let half = f.half;
    let p0 = half - lb.pav;
    // ---- base ----
    let mut holes = Vec::new();
    let mut wins: Vec<(f64, [f64; 2], f64, f64)> = Vec::new();
    for &u in lb.wing_win.iter().chain(&lb.pav_win) {
        let z = if u.abs() > p0 { 0.0 } else { -l.pj };
        for (y, w) in [([0.8 * k, 2.0 * k], 1.3 * k), ([3.8 * k, 7.6 * k], 1.9 * k)] {
            holes.push(Hole {
                u: [u - w * 0.5, u + w * 0.5],
                y,
            });
            wins.push((u, y, w, z));
        }
    }
    // three arched entrances
    let door_w = 2.9 * k;
    let spring = l.floor + 4.4 * k;
    let cell_w = door_w + 1.4 * k;
    let cell_top = spring + door_w * 0.5 + 0.8 * k;
    for &u in &lb.mid_win {
        holes.push(Hole {
            u: [u - cell_w * 0.5, u + cell_w * 0.5],
            y: [l.floor, cell_top],
        });
    }
    let rs = rustic(l);
    for side in [-1.0, 1.0] {
        let (a, c) = (p0, half);
        let u = if side > 0.0 { [a, c] } else { [-c, -a] };
        wall(m, b, f, u, [0.0, l.base], 0.0, &holes, &rs);
        let u = if side > 0.0 {
            [lb.mid, p0]
        } else {
            [-p0, -lb.mid]
        };
        wall(m, b, f, u, [0.0, l.base], -l.pj, &holes, &rs);
    }
    wall(m, b, f, [-lb.mid, lb.mid], [0.0, l.base], 0.0, &holes, &rs);
    for (u, y, w, z) in wins {
        window(m, f, u, y, w, z, l.t, k);
    }
    for &u in &lb.mid_win {
        // jambs below the springing, the arch over the door, bronze doors and a fanlight
        for e in [-1.0, 1.0] {
            let x0 = u + e * door_w * 0.5;
            let x1 = u + e * cell_w * 0.5;
            f.block(
                m,
                [x0.min(x1) + 0.002, x0.max(x1) - 0.002],
                [l.floor, spring],
                [-l.t, 0.0],
                0.01,
                Stuff::Granite,
            );
        }
        arch_cell(
            m,
            &f.face(0.0),
            [u - cell_w * 0.5, u + cell_w * 0.5],
            [spring, cell_top],
            door_w * 0.5,
            9,
            &rs,
        );
        tinted(m, DARK, false, |m| {
            f.block(
                m,
                [u - door_w * 0.5, u + door_w * 0.5],
                [l.floor, spring],
                [-l.t + 0.01, -0.55 * k],
                0.004,
                Stuff::Bronze,
            );
        });
        let fan: Vec<DVec2> = (0..=16)
            .map(|i| {
                let a = PI * f64::from(i) / 16.0;
                v2(a.cos(), a.sin()) * (door_w * 0.5 - 0.002)
            })
            .collect();
        tinted(m, PLAIN, false, |m| {
            m.once(
                f.mesh(
                    crate::building_trim::plate(&fan, -0.6 * k, -0.57 * k, 0.0),
                    u,
                    spring,
                    0.0,
                ),
                Stuff::Glass,
            );
        });
        tinted(m, DARK, false, |m| {
            m.once(
                f.mesh(
                    crate::building_trim::plate(&fan, -l.t + 0.01, -0.61 * k, 0.0),
                    u,
                    spring,
                    0.0,
                ),
                Stuff::Dark,
            );
        });
        // gilt iron lantern sconces either side
        for e in [-1.0, 1.0] {
            let x = u + e * (cell_w * 0.5 + 0.35 * k);
            tinted(m, GILT, false, |m| {
                f.block(
                    m,
                    [x - 0.18 * k, x + 0.18 * k],
                    [spring - 0.6 * k, spring + 0.4 * k],
                    [0.0, 0.35 * k],
                    0.03,
                    Stuff::Gilt,
                );
            });
        }
    }
    // ---- belt course and loggia floors ----
    belt(m, f, [-half - 0.22 * k, -p0], 0.0, l);
    belt(m, f, [p0, half + 0.22 * k], 0.0, l);
    belt(m, f, [-p0, -lb.mid], -l.pj, l);
    belt(m, f, [lb.mid, p0], -l.pj, l);
    belt(m, f, [-lb.mid, lb.mid], 0.0, l);
    // ---- upper walls ----
    let ss = smooth(l);
    let mut holes = Vec::new();
    let mut wins = Vec::new();
    for &u in lb.wing_win.iter().chain(&lb.pav_win).chain(&lb.mid_win) {
        let z = if u.abs() > p0 { l.pav } else { l.wall };
        let french = lb.mid_win.contains(&u);
        let w = if french { 2.4 * k } else { 2.1 * k };
        let y2 = if french {
            [l.sty + 0.15 * k, l.sty + 5.4 * k]
        } else {
            [l.sty + 0.6 * k, l.sty + 5.0 * k]
        };
        for (y, w) in [(y2, w), ([l.sty + 6.8 * k, l.sty + 10.2 * k], 1.9 * k)] {
            holes.push(Hole {
                u: [u - w * 0.5, u + w * 0.5],
                y,
            });
            wins.push((u, y, w, z));
        }
    }
    let y = [l.sty, l.cap];
    let end = half - 0.4 * k;
    wall(m, b, f, [p0, end], y, l.pav, &holes, &ss);
    wall(m, b, f, [-end, -p0], y, l.pav, &holes, &ss);
    wall(m, b, f, [-p0, p0], y, l.wall, &holes, &ss);
    side_wall(m, b, f, p0, -1.0, [l.wall, l.pav - l.t], y, &ss);
    side_wall(m, b, f, -p0, 1.0, [l.wall, l.pav - l.t], y, &ss);
    for (u, y, w, z) in wins {
        window(m, f, u, y, w, z, l.t, k);
    }
    // ---- pilasters on the corner pavilions ----
    let pil = pilaster_shapes(
        m,
        &ColumnSpec {
            height: Some(s.column_height),
            fluted: false,
            ..ColumnSpec::new(Order::Doric, l.d * 0.95, Stuff::Granite)
        },
        l.d * 0.95,
        0.38 * k,
    );
    for side in [-1.0, 1.0] {
        for u in [
            p0 + 0.6 * l.d,
            p0 + 1.85 * l.d,
            end - 0.6 * l.d,
            end - 1.85 * l.d,
        ] {
            stand_column(m, &pil, f.p(side * u, l.sty, l.pav), f.yaw(), DVec3::ONE);
        }
    }
    // ---- colonnades of the wings and the portico ----
    let column = ColumnSpec {
        height: Some(s.column_height),
        ..ColumnSpec::new(Order::Doric, l.d, Stuff::Granite)
    };
    for side in [-1.0, 1.0] {
        let (a, c) = if side > 0.0 {
            (lb.mid, p0)
        } else {
            (-p0, -lb.mid)
        };
        let run = Run::new(
            vec![f.p(a, l.sty, l.wing_col), f.p(c, l.sty, l.wing_col)],
            false,
        );
        let axes = lb
            .cols
            .iter()
            .map(|x| side * x - a)
            .map(|x| x.abs())
            .collect::<Vec<_>>();
        let mut axes = axes;
        axes.sort_by(f64::total_cmp);
        colonnade(
            m,
            &run,
            &ColonnadeSpec {
                column,
                axes,
                triglyphs_between: 2,
                tall: 1.0,
                back: l.wing_col - l.back,
                stone: 2.2 * k,
                crown: true,
            },
        );
        cornice_balustrade(
            m,
            vec![f.p(a, l.ent, l.wing_col), f.p(c, l.ent, l.wing_col)],
            k,
        );
    }
    let run = Run::new(
        vec![
            f.p(-lb.mid, l.sty, l.mid_col),
            f.p(lb.mid, l.sty, l.mid_col),
        ],
        false,
    );
    colonnade(
        m,
        &run,
        &ColonnadeSpec {
            column,
            axes: lb.portico.iter().map(|u| u + lb.mid).collect(),
            triglyphs_between: 2,
            tall: 1.0,
            back: l.mid_col - l.back,
            stone: 2.2 * k,
            crown: false,
        },
    );
    // ---- pediment with its sculpture group, built facing +Z and turned onto the front ----
    let mut p = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let neck = l.d * 0.5 * Order::Doric.canon().top;
    let front = l.mid_col + neck;
    let ps = PedimentSpec {
        order: Order::Doric,
        diameter: l.d,
        half: lb.mid,
        pitch: 0.24,
        front,
        foot: l.ent,
        back: 1.2 * k,
        stone: 2.2 * k,
        stuff: Stuff::Granite,
    };
    pediment(&mut p, &ps);
    sculpture(&mut p, lb.mid * 0.86, 0.24, l.ent + 0.55 * k, front, k);
    // the wall behind the tympanum up to the attic's cornice line
    m.append(&p, f.c, f.yaw());
    // ---- the steep flight of steps to the entrances, with cheek walls ----
    let mut st = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let width = (lb.mid_win[2] - lb.mid_win[0]) + cell_w + 2.4 * k;
    let land = 3.0 * k;
    st.block(
        v3(-width * 0.5, 0.0, 0.0),
        v3(width * 0.5, l.floor, land),
        0.02,
        Stuff::Granite,
    );
    let n = (l.floor / (0.16 * k)).round().max(3.0) as u32;
    flight(
        &mut st,
        v3(0.0, l.floor, land),
        width,
        l.floor,
        n + 1,
        0.38 * k,
        Stuff::Granite,
    );
    let run_len = land + 0.38 * k * f64::from(n);
    for e in [-1.0, 1.0] {
        let x = e * (width * 0.5 + 0.7 * k);
        st.block(
            v3(x - 0.7 * k, 0.0, 0.0),
            v3(x + 0.7 * k, l.floor + 0.9 * k, run_len),
            0.03,
            Stuff::Granite,
        );
        // bronze lamp standard on the cheek wall
        tinted(&mut st, PLAIN, false, |st| {
            st.once(
                lathe(
                    &lamp_profile(k),
                    v3(x, l.floor + 0.9 * k, run_len - 0.8 * k),
                    12,
                ),
                Stuff::Bronze,
            );
        });
    }
    m.append(&st, f.c, f.yaw());
}

/// Lamp post profile: plinth, fluted-looking shaft, globe holder.
fn lamp_profile(k: f64) -> Vec<DVec2> {
    [
        (0.0, 0.0),
        (0.32, 0.0),
        (0.32, 0.5),
        (0.18, 0.62),
        (0.12, 0.7),
        (0.09, 3.3),
        (0.16, 3.45),
        (0.24, 3.6),
        (0.26, 3.9),
        (0.18, 4.2),
        (0.05, 4.35),
        (0.0, 4.35),
    ]
    .iter()
    .map(|p| v2(p.0, p.1) * k)
    .collect()
}

/// Abstract relief massing of the pediment group in the frame of [`pediment`]: a seated figure
/// group in the middle and lower, reclining masses towards the corners. No figures.
fn sculpture(m: &mut BuildingModel, half: f64, pitch: f64, foot: f64, front: f64, k: f64) {
    let n = 11;
    let w = 2.0 * half / n as f64;
    for i in 0..n {
        let x = -half + w * (i as f64 + 0.5);
        // room under the raking cornice at the inner edge of this group
        let room = (half - x.abs() - w * 0.5).max(0.0) * pitch + 0.25 * k;
        let h = (room * 0.85).max(0.35 * k);
        let r = hash(i as u32 * 17 + 3);
        // a broad low mass and a narrower upright one on it, set out from the tympanum in relief
        let lo = 0.45 + 0.2 * r;
        let mut mesh = soft_box(
            v3(x - w * 0.46, foot, front),
            v3(x + w * 0.46, foot + h * lo, front + 0.38 * k),
            0.12 * k,
        );
        let off = (r - 0.5) * w * 0.3;
        join(
            &mut mesh,
            &soft_box(
                v3(x + off - w * 0.24, foot + h * lo - 0.02, front + 0.02),
                v3(x + off + w * 0.24, foot + h, front + 0.3 * k),
                0.12 * k,
            ),
        );
        tinted(m, PLAIN, false, |m| {
            m.once(mesh, Stuff::Granite);
        });
    }
}

/// Base, upper walls, pilasters and the plain entablature of a short front.
fn short_front(m: &mut BuildingModel, b: &mut Blocks, s: &CityHallSpec, l: &Levels, f: &Front) {
    let k = l.k;
    let sb = short_bays(s, l);
    let half = f.half;
    let p0 = half - sb.pav;
    let rs = rustic(l);
    let mut holes = Vec::new();
    let mut wins = Vec::new();
    for &u in sb.win.iter().chain(&sb.pav_win) {
        let z = if u.abs() > p0 { 0.0 } else { -l.pj };
        for (y, w) in [([0.8 * k, 2.0 * k], 1.3 * k), ([3.8 * k, 7.6 * k], 1.9 * k)] {
            holes.push(Hole {
                u: [u - w * 0.5, u + w * 0.5],
                y,
            });
            wins.push((u, y, w, z));
        }
    }
    wall(m, b, f, [p0, half - l.t], [0.0, l.base], 0.0, &holes, &rs);
    wall(
        m,
        b,
        f,
        [-(half - l.t), -p0],
        [0.0, l.base],
        0.0,
        &holes,
        &rs,
    );
    wall(m, b, f, [-p0, p0], [0.0, l.base], -l.pj, &holes, &rs);
    for (u, y, w, z) in wins {
        window(m, f, u, y, w, z, l.t, k);
    }
    // the long fronts' belts cover the corners
    let corner = half + 0.22 * k - (l.back.abs() + 0.22 * k);
    belt(m, f, [p0, corner], 0.0, l);
    belt(m, f, [-corner, -p0], 0.0, l);
    belt(m, f, [-p0, p0], -l.pj, l);
    // upper walls
    let ss = smooth(l);
    let mid_z = -l.pj + l.pav;
    let mut holes = Vec::new();
    let mut wins = Vec::new();
    for &u in sb.win.iter().chain(&sb.pav_win) {
        let z = if u.abs() > p0 { l.pav } else { mid_z };
        for (y, w) in [
            ([l.sty + 0.6 * k, l.sty + 5.0 * k], 2.0 * k),
            ([l.sty + 6.8 * k, l.sty + 10.2 * k], 1.9 * k),
        ] {
            holes.push(Hole {
                u: [u - w * 0.5, u + w * 0.5],
                y,
            });
            wins.push((u, y, w, z));
        }
    }
    let y = [l.sty, l.cap];
    let end = half - 0.4 * k - l.t;
    wall(m, b, f, [p0, end], y, l.pav, &holes, &ss);
    wall(m, b, f, [-end, -p0], y, l.pav, &holes, &ss);
    wall(m, b, f, [-p0, p0], y, mid_z, &holes, &ss);
    for (u, y, w, z) in wins {
        window(m, f, u, y, w, z, l.t, k);
    }
    let pil = pilaster_shapes(
        m,
        &ColumnSpec {
            height: Some(s.column_height),
            fluted: false,
            ..ColumnSpec::new(Order::Doric, l.d * 0.85, Stuff::Granite)
        },
        l.d * 0.85,
        0.36 * k,
    );
    for &u in &sb.pilasters {
        stand_column(m, &pil, f.p(u, l.sty, mid_z), f.yaw(), DVec3::ONE);
    }
    for side in [-1.0, 1.0] {
        for u in [p0 + 0.6 * l.d, p0 + 1.85 * l.d] {
            stand_column(m, &pil, f.p(side * u, l.sty, l.pav), f.yaw(), DVec3::ONE);
        }
    }
    wall_entablature(
        m,
        vec![f.p(-p0, l.cap, mid_z), f.p(p0, l.cap, mid_z)],
        l,
        true,
    );
    cornice_balustrade(m, vec![f.p(-p0, l.ent, mid_z), f.p(p0, l.ent, mid_z)], k);
}

/// Entablature and balustrade round the corner pavilion where front `a` turns into front `b`.
fn corner(m: &mut BuildingModel, s: &CityHallSpec, l: &Levels, a: &Front, b: &Front) {
    let k = l.k;
    let start = |f: &Front| {
        if f.long {
            f.half - long_bays(s, l).pav
        } else {
            f.half - short_bays(s, l).pav
        }
    };
    let pts = |y: f64| {
        vec![
            a.p(start(a), y, l.pav),
            a.p(a.half - 0.4 * k, y, l.pav),
            b.p(-start(b), y, l.pav),
        ]
    };
    wall_entablature(m, pts(l.cap), l, true);
    cornice_balustrade(m, pts(l.ent), k);
}

/// The attic storey behind the balustrade, its cornice and the roofs.
fn attic(m: &mut BuildingModel, b: &mut Blocks, s: &CityHallSpec, l: &Levels, fr: &[Front; 4]) {
    let k = l.k;
    let ai = -l.wall;
    let top = l.roof - 0.75 * k;
    let ss = smooth(l);
    let lb = long_bays(s, l);
    let sb = short_bays(s, l);
    for f in fr {
        let end = if f.long {
            f.half - ai
        } else {
            f.half - ai - l.t
        };
        let us: Vec<f64> = if f.long {
            let mut v: Vec<f64> = lb.wing_win.iter().chain(&lb.pav_win).copied().collect();
            v.extend([-lb.mid * 0.5, lb.mid * 0.5]);
            v
        } else {
            sb.win.iter().chain(&sb.pav_win).copied().collect()
        };
        let w = 1.5 * k;
        let y = [l.ent + 1.1 * k, l.ent + 2.9 * k];
        let holes: Vec<Hole> = us
            .iter()
            .map(|u| Hole {
                u: [u - w * 0.5, u + w * 0.5],
                y,
            })
            .collect();
        wall(m, b, f, [-end, end], [l.ent, top], -ai, &holes, &ss);
        for u in us {
            if u.abs() < end - w {
                window(m, f, u, y, w, -ai, l.t, k);
            }
        }
    }
    // cornice round the attic
    let (hx, hz) = (s.width * 0.5 - ai, s.length * 0.5 - ai);
    let rect = |y: f64| {
        vec![
            v3(-hx, y, hz),
            v3(hx, y, hz),
            v3(hx, y, -hz),
            v3(-hx, y, -hz),
        ]
    };
    let mut p = crate::building_trim::cornice_profile(0.7 * k, 0.75 * k);
    p.push(v2(-1.0 * k, 0.75 * k));
    p.insert(0, v2(-1.0 * k, 0.0));
    moulding(m, rect(top), true, &p, 2.4 * k, Stuff::Granite);
    // roof inside the attic, the terrace between the balustrade and the attic
    slabs(
        m,
        v2(-hx + 0.6 * k, -hz + 0.6 * k),
        v2(hx - 0.6 * k, hz - 0.6 * k),
        [l.roof - 0.4 * k, l.roof - 0.02],
        7.0 * k,
        0.01,
        Stuff::Lead,
    );
    let o = 1.5 * k;
    let (wx, wz) = (s.width * 0.5 - o, s.length * 0.5 - o);
    let y = [l.ent - 0.35 * k, l.ent - 0.006];
    for (lo, hi) in [
        (v2(-wx, hz), v2(wx, wz)),
        (v2(-wx, -wz), v2(wx, -hz)),
        (v2(-wx, -hz), v2(-hx, hz)),
        (v2(hx, -hz), v2(wx, hz)),
    ] {
        slabs(m, lo, hi, y, 5.0 * k, 0.01, Stuff::Lead);
    }
    // the dark inside of the building, for what shows through openings
    tinted(m, DARK, false, |m| {
        let (ix, iz) = (hx - l.t - 0.02, hz - l.t - 0.02);
        m.block(
            v3(-ix, 0.0, -iz),
            v3(ix, l.roof - 0.45 * k, iz),
            0.0,
            Stuff::Dark,
        );
    });
}

/// Point at radius `r`, angle `a` (0 looks along +Z, growing towards +X) and height `y`.
fn polar(r: f64, a: f64, y: f64) -> DVec3 {
    v3(r * a.sin(), y, r * a.cos())
}

/// Ring sector from radius `r0` to `r1` and angle `a0` to `a1`, from `y0` to `y1`.
fn ring_piece(r0: f64, r1: f64, a: [f64; 2], y: [f64; 2], n: usize) -> PieceMesh {
    let mut o: Vec<DVec2> = (0..=n)
        .map(|i| {
            let t = a[0] + (a[1] - a[0]) * i as f64 / n as f64;
            v2(r1 * t.sin(), r1 * t.cos())
        })
        .collect();
    o.extend((0..=n).rev().map(|i| {
        let t = a[0] + (a[1] - a[0]) * i as f64 / n as f64;
        v2(r0 * t.sin(), r0 * t.cos())
    }));
    prism(&o, y[0], y[1], 0.006)
}

/// A whole ring from `r0` to `r1` laid in `n` stones.
fn ring(m: &mut BuildingModel, r0: f64, r1: f64, y: [f64; 2], n: usize, stuff: Stuff) -> Vec<u32> {
    let mut ids = Vec::new();
    for i in 0..n {
        let a = [
            TAU * i as f64 / n as f64 + 0.0005,
            TAU * (i + 1) as f64 / n as f64 - 0.0005,
        ];
        ids.extend(m.once(ring_piece(r0, r1, a, y, 3), stuff));
    }
    ids
}

/// Pedestal on the roof, drum with its paired columns and attic.
fn drum(m: &mut BuildingModel, b: &mut Blocks, s: &CityHallSpec, l: &Levels, dl: &DomeLevels) {
    let k = l.k;
    // ---- square pedestal, rusticated, with a cornice ----
    let h = dl.half;
    let rs = AshlarSpec {
        thick: 1.4 * k,
        ..rustic(l)
    };
    let ped_fronts = [
        Front {
            c: v3(0.0, 0.0, h),
            o: DVec3::Z,
            half: h,
            long: true,
        },
        Front {
            c: v3(h, 0.0, 0.0),
            o: DVec3::X,
            half: h,
            long: false,
        },
        Front {
            c: v3(0.0, 0.0, -h),
            o: DVec3::NEG_Z,
            half: h,
            long: true,
        },
        Front {
            c: v3(-h, 0.0, 0.0),
            o: DVec3::NEG_X,
            half: h,
            long: false,
        },
    ];
    let top = dl.ped - 0.6 * k;
    for f in &ped_fronts {
        let end = if f.long { h } else { h - rs.thick };
        wall(m, b, f, [-end, end], [l.roof - 0.4 * k, top], 0.0, &[], &rs);
    }
    let mut p = crate::building_trim::cornice_profile(0.55 * k, 0.6 * k);
    p.push(v2(-1.2 * k, 0.6 * k));
    p.insert(0, v2(-1.2 * k, 0.0));
    moulding(
        m,
        vec![
            v3(-h, top, h),
            v3(h, top, h),
            v3(h, top, -h),
            v3(-h, top, -h),
        ],
        true,
        &p,
        2.4 * k,
        Stuff::Granite,
    );
    // top of the pedestal round the drum's plinth
    let inner = dl.r_col + 0.9 * dl.dd;
    let n = ((2.0 * h) / (3.0 * k)).round().max(2.0) as usize;
    let e = 2.0 * h / n as f64;
    let slab = m.shape(
        soft_box(
            v3(-e * 0.5 + 0.002, -0.2 * k, -e * 0.5 + 0.002),
            v3(e * 0.5 - 0.002, 0.2 * k, e * 0.5 - 0.002),
            0.01,
        ),
        Stuff::Granite,
    );
    for i in 0..n {
        for j in 0..n {
            let c = v2(-h + e * (i as f64 + 0.5), -h + e * (j as f64 + 0.5));
            let far = (c.abs() + e * 0.5).length();
            if far > inner {
                m.stand(slab, v3(c.x, dl.ped - 0.2 * k, c.y), 0.0);
            }
        }
    }
    tinted(m, DARK, false, |m| {
        m.block(
            v3(-h + 1.45 * k, l.roof - 0.4 * k, -h + 1.45 * k),
            v3(h - 1.45 * k, dl.ped - 0.4 * k, h - 1.45 * k),
            0.0,
            Stuff::Dark,
        );
    });
    // ---- plinth of the drum ----
    let stones = ((TAU * dl.r_col) / (2.2 * k)).round().max(8.0) as usize;
    ring(
        m,
        dl.r_wall - 1.4 * k,
        inner,
        [dl.ped, dl.drum],
        stones,
        Stuff::Granite,
    );
    // ---- drum wall with its windows ----
    let pairs = s.drum_pairs as usize;
    let bay = TAU / pairs as f64;
    let face = Face::Arc {
        centre: DVec3::ZERO,
        radius: dl.r_wall,
        start: 0.0,
    };
    let around = TAU * dl.r_wall;
    let ws = AshlarSpec {
        thick: 1.4 * k,
        course: 0.76 * k,
        length: 1.7 * k,
        edge: 0.008,
        stuff: Stuff::Granite,
    };
    let mut holes = Vec::new();
    let mut arches = Vec::new();
    let quarter = (pairs / 4).max(1);
    let gap = bay * dl.r_wall - 2.0 * (PAIR * dl.dd + 0.5 * dl.dd);
    let win_w = (gap * 0.62).max(0.6 * k);
    for i in 0..pairs {
        let u = bay * i as f64 * dl.r_wall + 0.5 * bay * dl.r_wall;
        if i % quarter == 0 {
            // the four taller arched bays
            let w = (gap * 0.8).max(0.8 * k);
            let spring = dl.drum + dl.col_h * 0.62;
            let cell = [u - w * 0.5 - 0.5 * k, u + w * 0.5 + 0.5 * k];
            holes.push(Hole {
                u: cell,
                y: [dl.drum + 0.5 * k, spring + w * 0.5 + 0.7 * k],
            });
            arches.push((u, w, spring, cell));
        } else {
            holes.push(Hole {
                u: [u - win_w * 0.5, u + win_w * 0.5],
                y: [dl.drum + dl.col_h * 0.22, dl.drum + dl.col_h * 0.75],
            });
        }
    }
    ashlar(
        m,
        b,
        &face,
        [0.0, around],
        [dl.drum, dl.drum + dl.col_h],
        &holes,
        &ws,
    );
    for h in &holes {
        let a = (h.u[0] + h.u[1]) * 0.5 / dl.r_wall;
        let is_arch = arches
            .iter()
            .any(|q| (q.0 - (h.u[0] + h.u[1]) * 0.5).abs() < 1e-6);
        let (w, y) = if is_arch {
            let q = arches
                .iter()
                .find(|q| (q.0 - (h.u[0] + h.u[1]) * 0.5).abs() < 1e-6)
                .unwrap_or(&arches[0]);
            (q.1, [h.y[0], q.2])
        } else {
            (h.u[1] - h.u[0], h.y)
        };
        let turn = DMat3::from_rotation_y(a);
        let at = polar(dl.r_wall, a, 0.0);
        let pane = |m: &mut BuildingModel, z: [f64; 2], stuff: Stuff, tint: f32| {
            let mesh = soft_box(v3(-w * 0.5, y[0], z[0]), v3(w * 0.5, y[1], z[1]), 0.0);
            tinted(m, tint, false, |m| {
                m.once(placed(mesh, turn, at), stuff);
            });
        };
        pane(m, [-0.33 * k, -0.3 * k], Stuff::Glass, PLAIN);
        pane(m, [-1.39 * k, -0.34 * k], Stuff::Dark, DARK);
    }
    for &(u, w, spring, cell) in &arches {
        let a = u / dl.r_wall;
        let jamb = (cell[1] - cell[0] - w) * 0.5;
        for e in [-1.0, 1.0] {
            let mesh = soft_box(
                v3(-jamb * 0.5 + 0.002, dl.drum + 0.5 * k, -1.4 * k),
                v3(jamb * 0.5 - 0.002, spring, 0.0),
                0.01,
            );
            let x = e * (w * 0.5 + jamb * 0.5);
            m.once(
                placed(
                    mesh,
                    DMat3::from_rotation_y(a),
                    polar(dl.r_wall, a, 0.0) + DMat3::from_rotation_y(a) * v3(x, 0.0, 0.0),
                ),
                Stuff::Granite,
            );
        }
        // sill under the arched opening
        let cw = cell[1] - cell[0];
        let sill = soft_box(
            v3(-cw * 0.5 + 0.002, dl.drum, -1.4 * k),
            v3(cw * 0.5 - 0.002, dl.drum + 0.5 * k, 0.0),
            0.01,
        );
        m.once(
            placed(sill, DMat3::from_rotation_y(a), polar(dl.r_wall, a, 0.0)),
            Stuff::Granite,
        );
        arch_cell(
            m,
            &Face::Arc {
                centre: DVec3::ZERO,
                radius: dl.r_wall,
                start: 0.0,
            },
            cell,
            [spring, spring + w * 0.5 + 0.7 * k],
            w * 0.5,
            9,
            &ws,
        );
        // fanlight in the arch
        let fan: Vec<DVec2> = (0..=12)
            .map(|i| {
                let t = PI * f64::from(i) / 12.0;
                v2(t.cos(), t.sin()) * (w * 0.5 - 0.002)
            })
            .collect();
        let turn = DMat3::from_rotation_y(a);
        let at = polar(dl.r_wall, a, spring);
        tinted(m, PLAIN, false, |m| {
            m.once(
                placed(
                    crate::building_trim::plate(&fan, -0.33 * k, -0.3 * k, 0.0),
                    turn,
                    at,
                ),
                Stuff::Glass,
            );
        });
        tinted(m, DARK, false, |m| {
            m.once(
                placed(
                    crate::building_trim::plate(&fan, -1.39 * k, -0.34 * k, 0.0),
                    turn,
                    at,
                ),
                Stuff::Dark,
            );
        });
    }
    tinted(m, DARK, false, |m| {
        m.once(
            lathe(
                &[
                    v2(0.0, dl.drum),
                    v2(dl.r_wall - 1.42 * k, dl.drum),
                    v2(dl.r_wall - 1.42 * k, dl.spring - 0.3 * k),
                    v2(0.0, dl.spring - 0.3 * k),
                ],
                DVec3::ZERO,
                48,
            ),
            Stuff::Dark,
        );
    });
    // ---- paired columns and their entablature ----
    let pts: Vec<DVec3> = (0..160)
        .map(|i| polar(dl.r_col, TAU * f64::from(i) / 160.0, dl.drum))
        .collect();
    let run = Run::new(pts, true);
    let mut axes = Vec::new();
    for i in 0..pairs {
        let mid = bay * i as f64;
        for e in [-1.0, 1.0] {
            let a = mid + e * PAIR * dl.dd / dl.r_col;
            let a = a.rem_euclid(TAU);
            axes.push(run.nearest(polar(dl.r_col, a, dl.drum)));
        }
    }
    axes.sort_by(f64::total_cmp);
    let column = ColumnSpec {
        height: Some(dl.col_h),
        ..ColumnSpec::new(Order::Doric, dl.dd, Stuff::Granite)
    };
    colonnade(
        m,
        &run,
        &ColonnadeSpec {
            column,
            axes,
            triglyphs_between: 1,
            tall: 1.0,
            back: dl.r_col - (dl.r_wall - 1.4 * k),
            stone: 2.0 * k,
            crown: true,
        },
    );
    // urns over the columns of the four tall bays
    let urn = m.shape(lathe(&urn_profile(k), DVec3::ZERO, 20), Stuff::Granite);
    for i in (0..pairs).step_by(quarter) {
        for j in [i, (i + 1) % pairs] {
            let mid = bay * j as f64;
            for e in [-1.0, 1.0] {
                let a = mid + e * PAIR * dl.dd / dl.r_col;
                tinted(m, PLAIN, false, |m| {
                    m.stand(urn, polar(dl.r_col, a, dl.drum_ent), a)
                });
            }
        }
    }
    // ---- attic of the drum, small windows over the bays, cornice ----
    let attic_face = Face::Arc {
        centre: DVec3::ZERO,
        radius: dl.r,
        start: 0.0,
    };
    let at_top = dl.spring - 0.55 * k;
    let w = (bay * dl.r * 0.28).max(0.6 * k);
    let wy = [
        dl.drum_ent + 1.0 * k,
        dl.drum_ent + 1.0 * k + (at_top - dl.drum_ent - 1.8 * k).max(0.8 * k),
    ];
    let holes: Vec<Hole> = (0..pairs)
        .map(|i| {
            let u = (bay * i as f64 + bay * 0.5) * dl.r;
            Hole {
                u: [u - w * 0.5, u + w * 0.5],
                y: wy,
            }
        })
        .collect();
    ashlar(
        m,
        b,
        &attic_face,
        [0.0, TAU * dl.r],
        [dl.drum_ent, at_top],
        &holes,
        &ws,
    );
    for h in &holes {
        let a = (h.u[0] + h.u[1]) * 0.5 / dl.r;
        let turn = DMat3::from_rotation_y(a);
        let at = polar(dl.r, a, 0.0);
        tinted(m, PLAIN, false, |m| {
            m.once(
                placed(
                    soft_box(
                        v3(-w * 0.5, wy[0], -0.33 * k),
                        v3(w * 0.5, wy[1], -0.3 * k),
                        0.0,
                    ),
                    turn,
                    at,
                ),
                Stuff::Glass,
            );
        });
        tinted(m, DARK, false, |m| {
            m.once(
                placed(
                    soft_box(
                        v3(-w * 0.5, wy[0], -1.39 * k),
                        v3(w * 0.5, wy[1], -0.34 * k),
                        0.0,
                    ),
                    turn,
                    at,
                ),
                Stuff::Dark,
            );
        });
    }
    let pts: Vec<DVec3> = (0..128)
        .map(|i| polar(dl.r, TAU * f64::from(i) / 128.0, at_top))
        .collect();
    let mut p = crate::building_trim::cornice_profile(0.5 * k, 0.55 * k);
    p.push(v2(-1.3 * k, 0.55 * k));
    p.insert(0, v2(-1.3 * k, 0.0));
    moulding(m, pts, true, &p, 2.2 * k, Stuff::Granite);
}

fn urn_profile(k: f64) -> Vec<DVec2> {
    [
        (0.0, 0.0),
        (0.42, 0.0),
        (0.42, 0.25),
        (0.22, 0.35),
        (0.16, 0.5),
        (0.35, 0.75),
        (0.5, 1.05),
        (0.48, 1.35),
        (0.3, 1.55),
        (0.36, 1.62),
        (0.12, 1.8),
        (0.08, 2.05),
        (0.0, 2.1),
    ]
    .iter()
    .map(|p| v2(p.0, p.1) * k)
    .collect()
}

/// Outer surface of the shell at angle `u` (share of a turn) and height `v` (share of the shell
/// from the springing to the eye), moved `off` metres along its normal.
fn shell_point(dl: &DomeLevels, u: f64, v: f64, off: f64) -> DVec3 {
    let te = (dl.r_eye / dl.r).acos();
    let bz = (dl.lantern - dl.spring) / te.sin();
    let t = te * v;
    let (r, y) = (dl.r * t.cos(), bz * t.sin());
    let n = v2(bz * t.cos(), dl.r * t.sin()).normalize();
    let a = TAU * u;
    polar(r + n.x * off, a, dl.spring + y + n.y * off)
}

/// The ribbed shell, its gilt ribs, garlands and cartouches.
fn shell(m: &mut BuildingModel, s: &CityHallSpec, l: &Levels, dl: &DomeLevels) {
    let k = l.k;
    let th = 0.35 * k;
    let rings = 12u32;
    let ribs = s.ribs;
    let around = ribs * 2;
    let mut last: Option<Vec<u32>> = None;
    for j in 0..rings {
        let (v0, v1) = (
            f64::from(j) / f64::from(rings),
            f64::from(j + 1) / f64::from(rings),
        );
        let at = |u: f64, v: f64, d: f64| shell_point(dl, u, v0 + (v1 - v0) * v, d - th);
        let ids = vault_web(m, &at, [around, 1], th, None, 3, true, Stuff::Lead);
        if let Some(low) = last.as_ref().filter(|q| q.len() == ids.len()) {
            for (i, (&a, &b)) in low.iter().zip(&ids).enumerate() {
                let u = (i as f64 + 0.5) / ids.len() as f64;
                let point = shell_point(dl, u, v0, -th * 0.5);
                let up = shell_point(dl, u, v0 + 0.01, -th * 0.5) - point;
                m.contacts.push(Contact {
                    a,
                    b,
                    point,
                    normal: up.normalize_or(DVec3::Y),
                    area: th * TAU * dl.r * (1.0 - v0) / f64::from(around),
                });
            }
        }
        last = Some(ids);
        // gilt ribs over every other joint
        for r in 0..ribs {
            let uc = f64::from(r) / f64::from(ribs);
            let p = shell_point(dl, 0.0, (v0 + v1) * 0.5, 0.0);
            let flat = v2(p.x, p.z).length().max(0.5);
            let du = (0.24 * k) / (TAU * flat);
            let rib_at = |u: f64, v: f64, d: f64| {
                shell_point(dl, uc - du + 2.0 * du * u, v0 + (v1 - v0) * v, d - 0.004)
            };
            tinted(m, GILT, false, |m| {
                m.once(
                    crate::roman_arch::vault_panel(
                        &rib_at,
                        [0.0, 1.0],
                        [0.0, 1.0],
                        0.2 * k,
                        None,
                        2,
                        0.01,
                    ),
                    Stuff::Gilt,
                );
            });
        }
    }
    // gilt garlands hung between the ribs just over the springing
    for r in 0..ribs {
        let (u0, u1) = (
            f64::from(r) / f64::from(ribs),
            f64::from(r + 1) / f64::from(ribs),
        );
        let path: Vec<DVec3> = (0..=12)
            .map(|i| {
                let t = f64::from(i) / 12.0;
                let sag = 0.07 * (1.0 - (2.0 * t - 1.0).powi(2));
                shell_point(dl, u0 + (u1 - u0) * t, 0.12 - sag, 0.16 * k)
            })
            .collect();
        tinted(m, GILT, false, |m| {
            m.once(tube(&path, 0.16 * k, 8), Stuff::Gilt);
        });
        // a cartouche high on the dome between the ribs
        let um = (u0 + u1) * 0.5;
        let p = shell_point(dl, um, 0.74, 0.12 * k);
        let n = (shell_point(dl, um, 0.74, 1.0) - shell_point(dl, um, 0.74, 0.0)).normalize();
        let side = DVec3::Y.cross(n).normalize_or(DVec3::X);
        let up = n.cross(side);
        let mesh = ball(DVec3::ZERO, v3(0.55, 0.85, 0.16) * k, 8);
        tinted(m, GILT, false, |m| {
            m.once(placed(mesh, DMat3::from_cols(side, up, n), p), Stuff::Gilt);
        });
    }
    // a gilt band round the dome over the cartouches: the skullcap of ornament
    let band: Vec<DVec3> = (0..=96)
        .map(|i| shell_point(dl, f64::from(i) / 96.0, 0.86, 0.08 * k))
        .collect();
    for q in 0..8 {
        let a = q * 12;
        tinted(m, GILT, false, |m| {
            m.once(tube(&band[a..=a + 12], 0.12 * k, 8), Stuff::Gilt);
        });
    }
}

/// The lantern on the eye: platform, gilt iron railing, the lantern with its columns, cupola,
/// spire and torch. The top of the torch is the published height.
fn lantern(m: &mut BuildingModel, l: &Levels, dl: &DomeLevels) {
    let k = l.k;
    let y0 = dl.lantern;
    let h = dl.top - y0;
    let re = dl.r_eye;
    let rl = re * 0.78;
    let at = |f: f64| y0 + h * f;
    // platform on the eye
    m.once(
        lathe(
            &[
                v2(0.0, y0 - 0.3 * k),
                v2(re + 0.45 * k, y0 - 0.3 * k),
                v2(re + 0.45 * k, at(0.03)),
                v2(0.0, at(0.03)),
            ],
            DVec3::ZERO,
            40,
        ),
        Stuff::Lead,
    );
    // the gilt iron balustrade
    let rr = re + 0.25 * k;
    let posts = 24;
    let post = m.shape(
        soft_box(
            v3(-0.05 * k, 0.0, -0.05 * k),
            v3(0.05 * k, 1.0 * k, 0.05 * k),
            0.01,
        ),
        Stuff::Gilt,
    );
    tinted(m, GILT, false, |m| {
        for i in 0..posts {
            let a = TAU * f64::from(i) / f64::from(posts);
            m.stand(post, polar(rr, a, at(0.03)), a);
        }
        let torus: Vec<DVec2> = (0..=10)
            .map(|i| {
                let t = TAU * f64::from(i) / 10.0;
                v2(
                    rr + 0.07 * k * t.cos(),
                    at(0.03) + 1.0 * k + 0.07 * k * t.sin(),
                )
            })
            .collect();
        m.once(lathe(&torus, DVec3::ZERO, 40), Stuff::Gilt);
    });
    // base of four low arches
    m.once(
        lathe(
            &[
                v2(0.0, at(0.03)),
                v2(rl + 0.5 * k, at(0.03)),
                v2(rl + 0.5 * k, at(0.1)),
                v2(0.0, at(0.1)),
            ],
            DVec3::ZERO,
            32,
        ),
        Stuff::Lead,
    );
    for q in 0..4 {
        let a = FRAC_PI_2 * f64::from(q);
        let w = rl * 0.7;
        let arch: Vec<DVec2> = [v2(-w * 0.5, 0.0), v2(w * 0.5, 0.0)]
            .into_iter()
            .chain((0..=8).map(|i| {
                let t = PI * f64::from(i) / 8.0;
                v2(w * 0.5 * t.cos(), h * 0.035 + w * 0.5 * t.sin() * 0.4)
            }))
            .collect();
        tinted(m, DARK, false, |m| {
            m.once(
                placed(
                    crate::building_trim::plate(&arch, 0.0, 0.04, 0.0),
                    DMat3::from_rotation_y(a),
                    polar(rl + 0.5 * k, a, at(0.035)),
                ),
                Stuff::Dark,
            );
        });
    }
    // lantern core with dark openings and gilt columns
    m.once(
        lathe(
            &[
                v2(0.0, at(0.1)),
                v2(rl, at(0.1)),
                v2(rl, at(0.43)),
                v2(0.0, at(0.43)),
            ],
            DVec3::ZERO,
            32,
        ),
        Stuff::Lead,
    );
    let col_r = rl + 0.32 * k;
    let col_h = h * 0.33;
    let cd = col_h / 9.0;
    let column: Vec<DVec2> = [
        (0.0, 0.0),
        (0.75, 0.0),
        (0.75, 0.15),
        (0.55, 0.3),
        (0.5, 0.45),
        (0.42, 8.3),
        (0.5, 8.4),
        (0.62, 8.75),
        (0.7, 9.0),
        (0.0, 9.0),
    ]
    .iter()
    .map(|p| v2(p.0 * cd, p.1 * col_h / 9.0))
    .collect();
    let col = m.shape(lathe(&column, DVec3::ZERO, 16), Stuff::Gilt);
    tinted(m, GILT, false, |m| {
        for i in 0..8 {
            let a = TAU * (f64::from(i) + 0.5) / 8.0;
            for e in [-1.0, 1.0] {
                m.stand(col, polar(col_r, a + e * 0.75 * cd / col_r, at(0.1)), a);
            }
        }
    });
    for i in 0..8 {
        let a = TAU * f64::from(i) / 8.0;
        let w = TAU * rl / 8.0 * 0.45;
        let arch: Vec<DVec2> = [v2(-w * 0.5, 0.0), v2(w * 0.5, 0.0)]
            .into_iter()
            .chain((0..=8).map(|j| {
                let t = PI * f64::from(j) / 8.0;
                v2(w * 0.5 * t.cos(), col_h * 0.72 + w * 0.5 * t.sin())
            }))
            .collect();
        tinted(m, DARK, false, |m| {
            m.once(
                placed(
                    crate::building_trim::plate(&arch, 0.0, 0.04, 0.0),
                    DMat3::from_rotation_y(a),
                    polar(rl, a, at(0.12)),
                ),
                Stuff::Dark,
            );
        });
    }
    // cornice of the lantern (gilt edge) and the cupola
    tinted(m, GILT, false, |m| {
        m.once(
            lathe(
                &[
                    v2(0.0, at(0.43)),
                    v2(col_r + 0.5 * cd, at(0.43)),
                    v2(col_r + 0.9 * cd, at(0.46)),
                    v2(col_r + 0.9 * cd, at(0.49)),
                    v2(0.0, at(0.49)),
                ],
                DVec3::ZERO,
                40,
            ),
            Stuff::Gilt,
        );
    });
    let cup: Vec<DVec2> = (0..=10)
        .map(|i| {
            let t = FRAC_PI_2 * f64::from(i) / 10.0;
            v2((col_r + 0.2 * cd) * t.cos(), at(0.49) + h * 0.13 * t.sin())
        })
        .collect();
    m.once(lathe(&cup, DVec3::ZERO, 32), Stuff::Lead);
    // gilt ribs of the cupola
    for i in 0..8 {
        let a = TAU * f64::from(i) / 8.0;
        let path: Vec<DVec3> = cup
            .iter()
            .take(10)
            .map(|p| polar(p.x + 0.04 * k, a, p.y))
            .collect();
        tinted(m, GILT, false, |m| {
            m.once(tube(&path, 0.07 * k, 6), Stuff::Gilt);
        });
    }
    // the spire and the torch, all gilt
    let s0 = at(0.62);
    let spire: Vec<DVec2> = [
        (0.0, at(0.6)),
        (0.4 * rl, at(0.6)),
        (0.4 * rl, s0 + 0.02 * h),
        (0.3 * rl, s0 + 0.03 * h),
        (0.26 * rl, s0 + 0.06 * h),
        (0.32 * rl, s0 + 0.075 * h),
        (0.16 * rl, s0 + 0.09 * h),
        (0.08 * rl, at(0.9)),
        (0.12 * rl, at(0.91)),
        (0.0, at(0.915)),
    ]
    .iter()
    .map(|p| v2(p.0, p.1))
    .collect();
    let torch: Vec<DVec2> = [
        (0.0, at(0.912)),
        (0.1 * rl, at(0.912)),
        (0.17 * rl, at(0.935)),
        (0.15 * rl, at(0.95)),
        (0.12 * rl, at(0.965)),
        (0.06 * rl, at(0.985)),
        (0.0, dl.top),
    ]
    .iter()
    .map(|p| v2(p.0, p.1))
    .collect();
    tinted(m, GILT, true, |m| {
        m.once(lathe(&spire, DVec3::ZERO, 16), Stuff::Gilt);
        m.once(lathe(&torch, DVec3::ZERO, 16), Stuff::Gilt);
    });
}

/// Builds City Hall in the frame of this file.
pub fn city_hall(s: &CityHallSpec) -> Result<BuildingModel, String> {
    s.check()?;
    let l = Levels::of(s);
    let dl = DomeLevels::of(s, &l);
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let mut b = Blocks::default();
    let fr = fronts(s);
    for f in &fr {
        if f.long {
            long_front(&mut m, &mut b, s, &l, f);
        } else {
            short_front(&mut m, &mut b, s, &l, f);
        }
    }
    for i in 0..4 {
        corner(&mut m, s, &l, &fr[i], &fr[(i + 1) % 4]);
    }
    attic(&mut m, &mut b, s, &l, &fr);
    drum(&mut m, &mut b, s, &l, &dl);
    shell(&mut m, s, &l, &dl);
    lantern(&mut m, &l, &dl);
    // floors to plan rooms on: basement, first to fourth
    let (hx, hz) = (s.width * 0.5 + l.wall - l.t, s.length * 0.5 + l.wall - l.t);
    let outline = vec![v2(-hx, -hz), v2(hx, -hz), v2(hx, hz), v2(-hx, hz)];
    let floors = [0.0, l.floor, l.sty, l.sty + 6.6 * l.k, l.ent];
    for (i, y) in floors.iter().enumerate() {
        let next = floors.get(i + 1).copied().unwrap_or(l.roof);
        m.storeys.push(Storey {
            outline: outline.clone(),
            holes: vec![],
            elevation: *y,
            height: next - y,
        });
    }
    Ok(m)
}

// ---------------------------------------------------------------------------------------------
// The plazas
// ---------------------------------------------------------------------------------------------

/// Where the plazas lie in this file's frame (grid east along Fulton Street, Z south).
///
/// Published coordinates: City Hall 37.77919 N, 122.41914 W (Wikipedia); UN Plaza 37.78000 N,
/// 122.41389 W (Wikipedia, the plaza as a whole); the fountain about 37.7804 N, 122.4136 W. At this
/// latitude a degree of longitude is about 87,990 m and of latitude about 111,010 m, so the plaza
/// lies 462 m east and 90 m north of City Hall, and the fountain 488 m east and 135 m north. Turned
/// into the street grid (about 9.5 degrees anticlockwise from true north, EST), the plaza's middle
/// is 470 m along Fulton Street and within 13 m of its axis, and the fountain about 503 m along and
/// 52 m north of the axis, in the Leavenworth arm of the plaza.
pub const UN_FOUNTAIN: DVec2 = DVec2::new(503.0, -52.0);

/// Fulton Street arm of UN Plaza: from Hyde Street to Market Street (EST from the block grid).
const FULTON_ARM: [DVec2; 2] = [DVec2::new(376.0, -17.0), DVec2::new(560.0, 17.0)];
/// Leavenworth arm, north to McAllister Street (EST).
const LEAVENWORTH_ARM: [DVec2; 2] = [DVec2::new(476.0, -95.0), DVec2::new(532.0, -17.0)];

/// Lays flat slabs of `stuff` over a rectangle `lo..hi` (x, z) with their tops at `y`.
fn paving(m: &mut BuildingModel, lo: DVec2, hi: DVec2, y: f64, size: f64, stuff: Stuff, tint: f32) {
    tinted(m, tint, false, |m| {
        slabs(m, lo, hi, [y - 0.15, y], size, 0.006, stuff)
    });
}

/// Granite kerb round a rectangle.
fn edging(m: &mut BuildingModel, lo: DVec2, hi: DVec2, w: f64, y: f64) {
    let pieces = |m: &mut BuildingModel, a: DVec2, b: DVec2| {
        let len = (b - a).length();
        let n = (len / 1.8).round().max(1.0) as usize;
        for i in 0..n {
            let p0 = a + (b - a) * i as f64 / n as f64;
            let p1 = a + (b - a) * (i + 1) as f64 / n as f64;
            let (q0, q1) = (
                p0.min(p1) - DVec2::splat(w * 0.5),
                p0.max(p1) + DVec2::splat(w * 0.5),
            );
            let d = b - a;
            // keep the run's own ends from overlapping the next stone
            let (q0, q1) = if d.x.abs() > d.y.abs() {
                (
                    v2(p0.x.min(p1.x) + 0.002, q0.y),
                    v2(p0.x.max(p1.x) - 0.002, q1.y),
                )
            } else {
                (
                    v2(q0.x, p0.y.min(p1.y) + 0.002),
                    v2(q1.x, p0.y.max(p1.y) - 0.002),
                )
            };
            m.block(
                v3(q0.x, y - 0.3, q0.y),
                v3(q1.x, y + 0.06, q1.y),
                0.015,
                Stuff::Granite,
            );
        }
    };
    let (a, b, c, d) = (lo, v2(hi.x, lo.y), hi, v2(lo.x, hi.y));
    pieces(m, a + v2(-w * 0.5, 0.0), b + v2(w * 0.5, 0.0));
    pieces(m, d + v2(-w * 0.5, 0.0), c + v2(w * 0.5, 0.0));
    pieces(m, a + v2(0.0, w * 0.5), d - v2(0.0, w * 0.5));
    pieces(m, b + v2(0.0, w * 0.5), c - v2(0.0, w * 0.5));
}

/// Integer hash to [0, 1).
fn hash(i: u32) -> f64 {
    let mut h = i.wrapping_mul(0x9e37_79b9) ^ 0x85eb_ca6b;
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b_3c6d);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297a_2d39);
    h ^= h >> 15;
    f64::from(h) / 4_294_967_296.0
}

/// Number of granite blocks in the fountain (Wikipedia, after Halprin's design).
pub const FOUNTAIN_BLOCKS: usize = 673;

/// United Nations Plaza (1975; Warnecke, Ciampi and Lawrence Halprin; fountain by Halprin with
/// Ernest Born): 2.6 acres of herringbone brick, a sunken fountain basin 100 ft wide with 673
/// granite blocks over 165 ft, 16 light standards along the Fulton Street promenade, a 17 ft black
/// granite obelisk, granite edging and benches. Trees are in [`un_plaza_trees`]. The plaza is
/// level with City Hall's floor here; the real ground falls gently towards Market Street.
pub fn un_plaza() -> Result<BuildingModel, String> {
    let mut m = BuildingModel::default();
    let basin = v2(100.0 * FT, 165.0 * FT);
    let f = UN_FOUNTAIN;
    let (b0, b1) = (f - basin * 0.5, f + basin * 0.5);
    // ---- herringbone brick, in slabs that carry the pattern, round the basin ----
    let tile = 4.0;
    for [lo, hi] in [FULTON_ARM, LEAVENWORTH_ARM] {
        let n = ((hi - lo) / tile).round().max(DVec2::ONE);
        let e = (hi - lo) / n;
        let piece = m.shape(
            soft_box(
                v3(-e.x * 0.5 + 0.002, -0.075, -e.y * 0.5 + 0.002),
                v3(e.x * 0.5 - 0.002, 0.075, e.y * 0.5 - 0.002),
                0.004,
            ),
            Stuff::Brick,
        );
        for i in 0..n.x as usize {
            for j in 0..n.y as usize {
                let c = lo + e * v2(i as f64 + 0.5, j as f64 + 0.5);
                let inside = c.x > b0.x - 1.2 - e.x * 0.5
                    && c.x < b1.x + 1.2 + e.x * 0.5
                    && c.y > b0.y - 1.2 - e.y * 0.5
                    && c.y < b1.y + 1.2 + e.y * 0.5;
                if inside {
                    continue;
                }
                // the Leavenworth arm leaves out what the Fulton arm already covers
                if lo == LEAVENWORTH_ARM[0] && c.y > FULTON_ARM[0].y {
                    continue;
                }
                // paving lies on the ground and carries what stands on it
                tinted(&mut m, PLAIN, true, |m| {
                    m.stand(piece, v3(c.x, -0.075, c.y), 0.0)
                });
            }
        }
    }
    // ---- granite edging round the arms ----
    edging(&mut m, FULTON_ARM[0], FULTON_ARM[1], 0.6, 0.0);
    edging(
        &mut m,
        LEAVENWORTH_ARM[0],
        v2(LEAVENWORTH_ARM[1].x, FULTON_ARM[0].y - 0.6),
        0.6,
        0.0,
    );
    // the brass-inlaid granite cross of the city's coordinates, near Market Street
    let cross = v2(548.0, 11.0);
    m.block(
        v3(cross.x - 3.0, -0.05, cross.y - 0.3),
        v3(cross.x + 3.0, 0.008, cross.y + 0.3),
        0.01,
        Stuff::Granite,
    );
    m.block(
        v3(cross.x - 0.3, -0.05, cross.y - 3.0),
        v3(cross.x + 0.3, 0.007, cross.y - 0.302),
        0.01,
        Stuff::Granite,
    );
    m.block(
        v3(cross.x - 0.3, -0.05, cross.y + 0.302),
        v3(cross.x + 0.3, 0.007, cross.y + 3.0),
        0.01,
        Stuff::Granite,
    );
    tinted(&mut m, GILT, false, |m| {
        m.block(
            v3(cross.x - 2.8, 0.008, cross.y - 0.03),
            v3(cross.x + 2.8, 0.014, cross.y + 0.03),
            0.0,
            Stuff::Bronze,
        );
    });
    // ---- the sunken basin: granite rim, two steps down, floor, water ----
    let floor = -2.1;
    let water = -0.75;
    let stones = |m: &mut BuildingModel, lo: DVec2, hi: DVec2, y: [f64; 2]| {
        edging(m, lo, hi, 1.2, y[1] - 0.06);
        let _ = y[0];
    };
    stones(
        &mut m,
        b0 - DVec2::splat(0.6),
        b1 + DVec2::splat(0.6),
        [-0.3, 0.0],
    );
    for (i, d) in [1.8, 3.0].iter().enumerate() {
        let y = -0.45 * (i as f64 + 1.0);
        let (lo, hi) = (b0 + DVec2::splat(*d - 0.6), b1 - DVec2::splat(*d - 0.6));
        edging(&mut m, lo, hi, 1.2, y);
    }
    // walls under the rim and steps, down to the floor
    for (lo, hi, y) in [
        (b0, b1, 0.0),
        (b0 + DVec2::splat(1.2), b1 - DVec2::splat(1.2), -0.45),
        (b0 + DVec2::splat(2.4), b1 - DVec2::splat(2.4), -0.9),
    ] {
        for (a, c) in [
            (v2(lo.x, lo.y), v2(hi.x, lo.y + 0.5)),
            (v2(lo.x, hi.y - 0.5), v2(hi.x, hi.y)),
            (v2(lo.x, lo.y + 0.5), v2(lo.x + 0.5, hi.y - 0.5)),
            (v2(hi.x - 0.5, lo.y + 0.5), v2(hi.x, hi.y - 0.5)),
        ] {
            m.block(
                v3(a.x + 0.002, floor, a.y + 0.002),
                v3(c.x - 0.002, y - 0.36, c.y - 0.002),
                0.01,
                Stuff::Concrete,
            );
        }
    }
    slabs(
        &mut m,
        b0 + DVec2::splat(2.9),
        b1 - DVec2::splat(2.9),
        [floor - 0.3, floor],
        3.0,
        0.01,
        Stuff::Concrete,
    );
    tinted(&mut m, PLAIN, false, |m| {
        m.block(
            v3(b0.x + 2.92, water - 0.02, b0.y + 2.92),
            v3(b1.x - 2.92, water, b1.y - 2.92),
            0.0,
            Stuff::Water,
        );
    });
    // ---- 673 granite blocks in five groups, the continents, along the basin ----
    let inner = (b0 + DVec2::splat(3.3), b1 - DVec2::splat(3.3));
    let groups = [
        (0.12, 0.36, 0.22),
        (0.30, 0.62, 0.30),
        (0.52, 0.30, 0.18),
        (0.70, 0.68, 0.26),
        (0.88, 0.40, 0.2),
    ];
    let mut placed_n = 0usize;
    let mut i = 0u32;
    let cell = 0.95;
    let (nx, nz) = (
        ((inner.1.x - inner.0.x) / cell) as u32,
        ((inner.1.y - inner.0.y) / cell) as u32,
    );
    // rank every cell of a grid by how deep it lies in a group, take the 673 best
    let mut cells: Vec<(f64, u32, u32)> = Vec::new();
    for gx in 0..nx {
        for gz in 0..nz {
            let p = v2(
                (f64::from(gx) + 0.5) / f64::from(nx),
                (f64::from(gz) + 0.5) / f64::from(nz),
            );
            let mut best: f64 = 0.0;
            for (k, g) in groups.iter().enumerate() {
                let d = v2((p.x - g.1) / g.2, (p.y - g.0) / (g.2 * 0.55)).length();
                let wob = 0.25 * hash(gx * 97 + gz * 13 + k as u32 * 7);
                best = best.max(1.0 - d + wob);
            }
            cells.push((best, gx, gz));
        }
    }
    cells.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    for &(depth, gx, gz) in cells.iter().take(FOUNTAIN_BLOCKS) {
        let c = inner.0 + v2((f64::from(gx) + 0.5) * cell, (f64::from(gz) + 0.5) * cell);
        let r = hash(i * 31 + 5);
        let h = water
            + 0.15
            + (depth.clamp(0.0, 1.2) * 2.6 + r * 0.9) * if r > 0.93 { 1.6 } else { 1.0 };
        let half = v2(
            cell * 0.5 - 0.02 - 0.06 * hash(i * 7 + 1),
            cell * 0.5 - 0.02 - 0.06 * hash(i * 11 + 3),
        );
        m.bears = true;
        m.block(
            v3(c.x - half.x, floor, c.y - half.y),
            v3(c.x + half.x, h, c.y + half.y),
            0.03,
            Stuff::Granite,
        );
        placed_n += 1;
        i += 1;
    }
    m.bears = false;
    debug_assert_eq!(placed_n, FOUNTAIN_BLOCKS);
    // ---- 16 light standards along the promenade, 24 benches, the obelisk ----
    let pole = m.shape(lathe(&light_standard(), DVec3::ZERO, 12), Stuff::Steel);
    let lamp = m.shape(ball(DVec3::ZERO, v3(0.32, 0.42, 0.32), 8), Stuff::Glass);
    for side in [-1.0, 1.0] {
        for j in 0..8 {
            let x = FULTON_ARM[0].x
                + 12.0
                + (FULTON_ARM[1].x - FULTON_ARM[0].x - 24.0) * f64::from(j) / 7.0;
            let z = side * 7.5;
            m.stand(pole, v3(x, 0.0, z), 0.0);
            m.stand(lamp, v3(x, 6.3, z), 0.0);
        }
        for j in 0..12 {
            let x = FULTON_ARM[0].x
                + 8.0
                + (FULTON_ARM[1].x - FULTON_ARM[0].x - 16.0) * f64::from(j) / 11.0;
            let z = side * 15.6;
            m.block(
                v3(x - 0.3, 0.0, z - 0.25),
                v3(x - 0.1, 0.42, z + 0.25),
                0.01,
                Stuff::Concrete,
            );
            m.block(
                v3(x + 1.7, 0.0, z - 0.25),
                v3(x + 1.9, 0.42, z + 0.25),
                0.01,
                Stuff::Concrete,
            );
            m.block(
                v3(x - 0.35, 0.42, z - 0.3),
                v3(x + 1.95, 0.48, z + 0.3),
                0.01,
                Stuff::Timber,
            );
        }
    }
    let ob = v2(392.0, 0.0);
    m.block(
        v3(ob.x - 0.9, 0.0, ob.y - 0.9),
        v3(ob.x + 0.9, 0.5, ob.y + 0.9),
        0.02,
        Stuff::Granite,
    );
    let shaft = [
        v2(-0.45, -0.45),
        v2(0.45, -0.45),
        v2(0.45, 0.45),
        v2(-0.45, 0.45),
    ];
    let tip = [v2(-0.3, -0.3), v2(0.3, -0.3), v2(0.3, 0.3), v2(-0.3, 0.3)];
    tinted(&mut m, DARK_STONE, false, |m| {
        let mesh = crate::us_stone::loft_stone(&shaft, &tip, 0.5, 17.0 * FT - 0.6, 0.01);
        m.once(shifted(mesh, v3(ob.x, 0.0, ob.y)), Stuff::Granite);
        let point = crate::us_stone::loft_stone(
            &tip,
            &[
                v2(-0.01, -0.01),
                v2(0.01, -0.01),
                v2(0.01, 0.01),
                v2(-0.01, 0.01),
            ],
            17.0 * FT - 0.6,
            17.0 * FT,
            0.002,
        );
        m.once(shifted(point, v3(ob.x, 0.0, ob.y)), Stuff::Granite);
    });
    // one storey: the open plaza, from the ground up past the fountain's piers
    let lo = FULTON_ARM[0].min(LEAVENWORTH_ARM[0]);
    let hi = FULTON_ARM[1].max(LEAVENWORTH_ARM[1]);
    m.storeys.push(Storey {
        outline: vec![
            v2(lo.x, -hi.y),
            v2(hi.x, -hi.y),
            v2(hi.x, -lo.y),
            v2(lo.x, -lo.y),
        ],
        holes: Vec::new(),
        elevation: 0.0,
        height: 12.0,
    });
    Ok(m)
}

fn shifted(mesh: PieceMesh, by: DVec3) -> PieceMesh {
    crate::building_trim::shifted(mesh, by)
}

/// Pole of a light standard: base, tapered shaft, arm socket (lamp globe on top).
fn light_standard() -> Vec<DVec2> {
    [
        (0.0, 0.0),
        (0.22, 0.0),
        (0.22, 0.45),
        (0.13, 0.6),
        (0.09, 5.9),
        (0.14, 6.0),
        (0.14, 6.05),
        (0.0, 6.05),
    ]
    .iter()
    .map(|p| v2(p.0, p.1))
    .collect()
}

/// The 192 London planes and black poplars along the Fulton Street promenade, as (x, z): four
/// rows of 48.
pub fn un_plaza_trees() -> Vec<(f64, f64)> {
    let (x0, x1) = (FULTON_ARM[0].x + 3.0, FULTON_ARM[1].x - 3.0);
    let mut v = Vec::new();
    for z in [-12.6, -9.6, 9.6, 12.6] {
        for i in 0..48 {
            v.push((x0 + (x1 - x0) * f64::from(i) / 47.0, z));
        }
    }
    v
}

/// Civic Center Plaza between Polk and Larkin Streets, Grove and McAllister (about 412 by 620 ft,
/// EST): perimeter walks, a granite-edged central walk on the Fulton Street axis, four lawns and
/// two playgrounds at the north-east and south-east corners. Returns the paving and lawns, and the
/// places of the clipped London planes as (x, z).
pub fn civic_center_plaza() -> Result<(BuildingModel, Vec<(f64, f64)>), String> {
    let mut m = BuildingModel::default();
    let (x0, x1) = (82.5, 82.5 + 412.0 * FT);
    let hz = 310.0 * FT;
    let walk = 6.0;
    let mid = 10.0;
    // perimeter walks and the central walk
    paving(
        &mut m,
        v2(x0, -hz),
        v2(x1, -hz + walk),
        0.0,
        3.0,
        Stuff::Paving,
        PLAIN,
    );
    paving(
        &mut m,
        v2(x0, hz - walk),
        v2(x1, hz),
        0.0,
        3.0,
        Stuff::Paving,
        PLAIN,
    );
    paving(
        &mut m,
        v2(x0, -hz + walk),
        v2(x0 + walk, hz - walk),
        0.0,
        3.0,
        Stuff::Paving,
        PLAIN,
    );
    paving(
        &mut m,
        v2(x1 - walk, -hz + walk),
        v2(x1, hz - walk),
        0.0,
        3.0,
        Stuff::Paving,
        PLAIN,
    );
    paving(
        &mut m,
        v2(x0 + walk, -mid),
        v2(x1 - walk, mid),
        0.0,
        3.0,
        Stuff::Paving,
        PLAIN,
    );
    // lawns either side of the cross walk, playgrounds in the eastern corners
    let xm = (x0 + x1) * 0.5;
    let play = 32.0;
    for (s, z0, z1) in [(-1.0, -hz + walk, -mid), (1.0, mid, hz - walk)] {
        for (a, b) in [(x0 + walk, xm - 3.0), (xm + 3.0, x1 - walk)] {
            let (lo, hi) = (v2(a + 1.0, z0 + 1.0), v2(b - 1.0, z1 - 1.0));
            paving(&mut m, lo, hi, 0.05, 6.0, Stuff::Earth, LAWN);
            edging(&mut m, lo, hi, 0.4, 0.05);
            let _ = s;
        }
        // cross path between the lawns
        paving(
            &mut m,
            v2(xm - 3.0, z0),
            v2(xm + 3.0, z1),
            0.0,
            3.0,
            Stuff::Paving,
            PLAIN,
        );
    }
    for z in [-hz + walk + play * 0.5 + 2.0, hz - walk - play * 0.5 - 2.0] {
        paving(
            &mut m,
            v2(x1 - walk - play - 1.0, z - play * 0.5),
            v2(x1 - walk - 1.0, z + play * 0.5),
            0.07,
            4.0,
            Stuff::Concrete,
            PLAIN,
        );
    }
    let mut trees = Vec::new();
    for x in [x0 + 3.0, x0 + 9.0, x1 - 3.0] {
        let n = 24;
        for i in 0..n {
            let z = -hz + 8.0 + (2.0 * hz - 16.0) * f64::from(i) / f64::from(n - 1);
            if z.abs() > mid + 2.0 {
                trees.push((x, z));
            }
        }
    }
    Ok((m, trees))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iron_glass_landmarks::loose_contacts;

    fn near(what: &str, got: f64, want: f64) {
        let e = (got - want).abs() / want;
        assert!(
            e < 0.02,
            "{what}: built {got:.2} m, published {want:.2} m ({:.1}% off)",
            e * 100.0
        );
    }

    /// Extent of granite pieces whose middles lie in the band of the giant order.
    fn footprint(m: &BuildingModel, s: &CityHallSpec) -> DVec2 {
        let l = Levels::of(s);
        let (mut lo, mut hi) = (DVec2::MAX, DVec2::MIN);
        for b in m.boxes() {
            if b.stuff != Stuff::Granite || b.center.y < l.sty + 1.0 || b.center.y > l.cap - 1.0 {
                continue;
            }
            let r = b.axes[0].abs() * b.half.x
                + b.axes[1].abs() * b.half.y
                + b.axes[2].abs() * b.half.z;
            lo = lo.min(v2(b.center.x - r.x, b.center.z - r.z));
            hi = hi.max(v2(b.center.x + r.x, b.center.z + r.z));
        }
        hi - lo
    }

    /// Wikipedia: 390 by 273 ft; dome 307.5 ft high and 112 ft across.
    #[test]
    fn city_hall_matches_published_sizes() {
        let s = CityHallSpec::default();
        let m = city_hall(&s).unwrap();
        let f = footprint(&m, &s);
        near("east-west", f.x, 273.0 * FT);
        near("north-south", f.y, 390.0 * FT);
        near("top of the torch", m.bounds().unwrap().1.y, 307.5 * FT);
        let l = Levels::of(&s);
        let dl = DomeLevels::of(&s, &l);
        let mut w: f64 = 0.0;
        for b in m.boxes() {
            if b.stuff == Stuff::Lead && b.center.y > dl.spring && b.center.y < dl.spring + 2.0 {
                let r = b.axes[0].abs() * b.half.x
                    + b.axes[1].abs() * b.half.y
                    + b.axes[2].abs() * b.half.z;
                w = w.max(b.center.x.abs() + r.x).max(b.center.z.abs() + r.z);
            }
        }
        near("dome diameter", 2.0 * w, 112.0 * FT);
        assert!(m.pieces.len() <= 40_000, "{} pieces", m.pieces.len());
        assert!(
            loose_contacts(&m, 0.6).is_empty(),
            "{:?}",
            &loose_contacts(&m, 0.6)[..1]
        );
        println!(
            "city hall: {} pieces, {} shapes, {} triangles",
            m.pieces.len(),
            m.shapes.len(),
            m.triangles(0)
        );
    }

    #[test]
    fn city_hall_builds_forty_percent_smaller_and_larger() {
        for f in [0.6, 1.4] {
            let d = CityHallSpec::default();
            let s = CityHallSpec {
                length: d.length * f,
                width: d.width * f,
                dome_top: d.dome_top * f,
                dome_diameter: d.dome_diameter * f,
                base: d.base * f,
                column_height: d.column_height * f,
                diameter: d.diameter * f,
                attic: d.attic * f,
                ..d
            };
            let m = city_hall(&s).unwrap();
            assert!(m.pieces.len() <= 40_000, "{f}: {} pieces", m.pieces.len());
            near("top", m.bounds().unwrap().1.y, d.dome_top * f);
        }
    }

    #[test]
    fn city_hall_is_deterministic() {
        let s = CityHallSpec::default();
        assert_eq!(city_hall(&s).unwrap(), city_hall(&s).unwrap());
        assert_eq!(un_plaza().unwrap(), un_plaza().unwrap());
    }

    #[test]
    fn bad_sizes_are_refused() {
        let s = CityHallSpec {
            dome_diameter: 1.0,
            ..Default::default()
        };
        assert!(city_hall(&s).is_err());
    }

    /// Wikipedia: 2.6 acres; basin 100 ft wide; 673 granite blocks over 165 ft.
    #[test]
    fn civic_center_is_demolishable() {
        crate::demolish::demolishable(&un_plaza().unwrap()).unwrap();
    }

    #[test]
    fn un_plaza_matches_published_sizes() {
        let m = un_plaza().unwrap();
        let area = (FULTON_ARM[1] - FULTON_ARM[0]).x * (FULTON_ARM[1] - FULTON_ARM[0]).y
            + (LEAVENWORTH_ARM[1] - LEAVENWORTH_ARM[0]).x
                * (LEAVENWORTH_ARM[1] - LEAVENWORTH_ARM[0]).y;
        near("area", area, 2.6 * 4046.86);
        let blocks: Vec<_> = m
            .boxes()
            .into_iter()
            .filter(|b| b.stuff == Stuff::Granite && b.bears)
            .collect();
        assert_eq!(blocks.len(), FOUNTAIN_BLOCKS);
        let (mut lo, mut hi) = (DVec2::MAX, DVec2::MIN);
        for b in &blocks {
            lo = lo.min(v2(b.center.x - b.half.x, b.center.z - b.half.z));
            hi = hi.max(v2(b.center.x + b.half.x, b.center.z + b.half.z));
        }
        assert!(
            (hi - lo).y > 0.8 * (165.0 - 2.0 * 3.3 / FT) * FT,
            "blocks span {:.1} m",
            (hi - lo).y
        );
        assert!(m.boxes().iter().any(|b| b.stuff == Stuff::Water));
        assert_eq!(un_plaza_trees().len(), 192);
        assert!(m.pieces.len() <= 40_000);
        let (cc, trees) = civic_center_plaza().unwrap();
        assert!(!cc.pieces.is_empty() && trees.len() > 40);
    }
}
