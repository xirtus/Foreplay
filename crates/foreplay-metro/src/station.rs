// SPDX-License-Identifier: MPL-2.0
//! A shallow station in the manner of the 1910s: two tracks, a platform on each side, steel bents
//! with jack arches over them, white tile walls with mosaic, and stairs up to the pavement.
//!
//! Clearances are those published for the lines of that time: 12 ft 8 in above the rail and
//! 14 ft 3 in from the columns between the tracks to the wall ("Design of Structure and Track",
//! nycsubway.org). Platforms are 3.76 ft above the rail. Wall patterns and the station's name are
//! our own.
//!
//! X runs with the tracks, y = 0 is the top of the rail, z = 0 the row of columns between tracks.

use crate::letters::{bead, cut, frame, mosaic, set_by_hand, stones, width};
use crate::works::{Coat, Finish as F, Works, coat, extrude, luck, moved, round_rect, vert, face};
use bevy_math::{DMat3, DVec2, DVec3, Vec3};
use foreplay_polyamour::building_pieces::PieceMesh;
use foreplay_polyamour::building_trim::{join, lathe, plate, soft_box, tube};
use foreplay_polyamour::iron_glass::{Rolled, bar, plate_girder, rivets};
use std::f64::consts::{FRAC_PI_2, PI};

/// Middle of a track, from the columns between the tracks.
pub const TRACK: f64 = 1.98;
/// Underside of the roof beams.
pub const ROOF: f64 = 3.86;
/// Underside of the roof slab's fill: nothing above it belongs to the railway.
pub const COVER: f64 = 4.70;
/// Steel bents stand this far apart in the tunnel, and roof beams in the station (5 ft).
pub const BENT: f64 = 1.524;
/// Platform columns stand this far apart (15 ft).
pub const BAY: f64 = 4.572;
/// Clear from the columns between the tracks to the tunnel wall.
pub const TUNNEL_WALL: f64 = 4.343;
/// Floor under the ballast.
pub const INVERT: f64 = -0.62;

#[derive(Clone, Debug, PartialEq)]
pub struct StationSpec {
    pub name: String,
    /// Bays of 15 ft.
    pub bays: usize,
    /// Height of the pavement over the rail where the stairs come out.
    pub street: f64,
    pub platform: f64,
    /// Width of a platform.
    pub deep: f64,
    pub field: Vec3,
    pub band: Vec3,
    pub steel: Vec3,
}

impl Default for StationSpec {
    fn default() -> Self {
        Self {
            name: "MERCER STREET".into(),
            bays: 14,
            street: 6.2,
            platform: 1.136,
            deep: 4.82,
            field: Vec3::new(0.018, 0.055, 0.15),
            band: Vec3::new(0.05, 0.17, 0.12),
            steel: Vec3::new(0.035, 0.13, 0.10),
        }
    }
}

impl StationSpec {
    #[must_use]
    pub fn half_length(&self) -> f64 {
        self.bays as f64 * BAY * 0.5
    }
    /// Edge of the platform, clear of a 10 ft car.
    #[must_use]
    pub fn edge(&self) -> f64 {
        TRACK + 1.524 + 0.075
    }
    #[must_use]
    pub fn wall(&self) -> f64 {
        self.edge() + self.deep
    }
    #[must_use]
    pub fn stairs(&self) -> StairPlan {
        let up = self.street - self.platform;
        let risers = (up / 0.18).round().max(2.0) as usize;
        let foot = self.half_length() - 15.5;
        StairPlan { foot, risers, rise: up / risers as f64, run: 0.285, landing: 1.25, near: self.wall() - 1.85, far: self.wall() - 0.16 }
    }
}

/// Where the stairs on the +Z side run; the other side is the same turned by half a circle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StairPlan {
    /// First riser.
    pub foot: f64,
    pub risers: usize,
    pub rise: f64,
    pub run: f64,
    pub landing: f64,
    /// Sides of the stairway in Z.
    pub near: f64,
    pub far: f64,
}

impl StairPlan {
    #[must_use]
    pub fn top(&self) -> f64 {
        self.foot + (self.risers - 1) as f64 * self.run + self.landing
    }
    fn half(&self) -> usize {
        self.risers / 2
    }
    /// Front of riser `i`.
    fn riser(&self, i: usize) -> f64 {
        self.foot + i as f64 * self.run + if i >= self.half() { self.landing } else { 0.0 }
    }
    /// Slope line through the nosings above the platform.
    fn nosing(&self, x: f64) -> f64 {
        let (h, n) = (self.half() as f64, self.risers as f64);
        let q = (x - self.foot) / self.run;
        let level = (h - 1.0) * self.run + self.foot;
        let step = if x <= level { q + 1.0 } else if x <= level + self.run + self.landing { h + ((x - level - self.landing) / self.run).max(0.0) } else { q - self.landing / self.run + 1.0 };
        step.clamp(0.0, n) * self.rise
    }
    /// The hole in the roof: from here to the top there is headroom only without beams.
    #[must_use]
    pub fn open_from(&self) -> f64 {
        self.foot + 1.0
    }
}

fn v(x: f64, y: f64, z: f64) -> DVec3 {
    DVec3::new(x, y, z)
}
fn p2(x: f64, y: f64) -> DVec2 {
    DVec2::new(x, y)
}
fn of(finish: F, color: Vec3) -> Coat {
    Coat { finish, color }
}

const TILE: DVec2 = DVec2::new(0.1524, 0.0762);
const STONE: f64 = 0.0165;
const FRIEZE: usize = 28;
/// Tile courses between the base and the mosaic band.
const COURSES: usize = 24;
const BASE: f64 = 0.125;

/// Height of the mosaic band's foot above the platform.
fn band_foot() -> f64 {
    BASE + COURSES as f64 * TILE.y
}

/// Colours of the mosaic: ground, field, ochre, rust, green, white.
fn palette(s: &StationSpec) -> [Coat; 6] {
    [
        coat(F::Mosaic, 0.62, 0.55, 0.40),
        of(F::Mosaic, s.field),
        coat(F::Mosaic, 0.60, 0.33, 0.05),
        coat(F::Mosaic, 0.36, 0.07, 0.035),
        of(F::Mosaic, s.band),
        coat(F::Mosaic, 0.82, 0.80, 0.72),
    ]
}

/// The band's pattern for one bay: steps and lozenges between striped edges, and a plaque with the
/// station's first letter in the middle.
fn frieze(s: &StationSpec, cols: usize) -> Vec<PieceMesh> {
    let letter = stones(&s.name[..1], 14);
    let lw = letter[0].len();
    mosaic(cols, FRIEZE, STONE, 6, move |c, r| {
        let from = (c as i64 - cols as i64 / 2).unsigned_abs() as usize;
        if from <= 15 {
            let e = from.max((r as i64 * 2 + 1 - FRIEZE as i64).unsigned_abs() as usize / 2 + 1);
            let (lr, lc) = (r as i64 - 7, c as i64 - (cols as i64 - lw as i64) / 2);
            if (0..14).contains(&lr) && (0..lw as i64).contains(&lc) && letter[lr as usize][lc as usize] {
                return 5;
            }
            return match e {
                15.. => 3,
                13..=14 => 2,
                12 => 0,
                _ => 1,
            };
        }
        match r {
            0 | 27 => 4,
            1 | 26 => 0,
            2 | 3 | 24 | 25 => 1,
            4 | 23 => 2,
            5 | 22 => 0,
            _ => {
                let q = (from - 16) % 32;
                let (dx, dy) = ((q as i64 - 16).abs(), (r as i64 * 2 - 27).abs() / 2);
                match dx + dy {
                    0..=2 => 2,
                    3..=5 => 3,
                    6 => 0,
                    7..=8 => 1,
                    _ if dx >= 14 && dy < 6 => 4,
                    _ if dx >= 13 && dy < 7 => 2,
                    _ => 0,
                }
            }
        }
    })
}

/// Height of the letters of the station's name.
const NAME: f64 = 0.27;
/// Striped border round the name, in stones.
const BORDER: usize = 7;

/// The border round the station's name, with its columns and rows.
fn tablet(s: &StationSpec) -> (Vec<PieceMesh>, usize, usize) {
    let (cols, rows) = (((width(&s.name, NAME) * 1.05 + 0.20) / STONE) as usize + 2 * BORDER, 24 + 2 * BORDER);
    let m = mosaic(cols, rows, STONE, 7, move |c, r| match c.min(cols - 1 - c).min(r).min(rows - 1 - r) {
        0 => 3,
        1..=2 => 2,
        3 => 0,
        4..=5 => 4,
        6 => 0,
        _ => 6,
    });
    (m[..6].to_vec(), cols, rows)
}

/// Tiled wall. In its own frame it is in the XY plane facing +Z, from x = 0 to `long`, standing on
/// the platform; `turn` and `at` put it in place. `holes` are left free of tile.
fn tiled(w: &mut Works, s: &StationSpec, tile: u32, long: f64, courses: usize, holes: &[(DVec2, DVec2)], at: DVec3, turn: DMat3, seed: u32) {
    let white = |k: u32| {
        let q = luck(k, seed) as f32;
        coat(F::Tile, 0.80 - 0.05 * q, 0.79 - 0.06 * q, 0.73 - 0.10 * q)
    };
    let green = of(F::Tile, s.band * 1.25);
    let joint = 0.0022;
    let bed = coat(F::Grout, 0.34, 0.32, 0.28);
    let top = BASE + courses as f64 * TILE.y;
    w.block_turned(at + turn * v(long * 0.5, top * 0.5, -0.06), v(long, top, 0.12), 0.001, bed, turn);
    let cove: Vec<DVec2> = [(0.0, BASE), (0.006, BASE), (0.008, 0.06), (0.018, 0.025), (0.045, 0.004), (0.05, 0.0), (0.0, 0.0), (0.0, BASE)].map(|(z, y)| p2(z, y)).to_vec();
    w.add(moved(extrude(&cove, 0.0, long), turn, at), coat(F::Bluestone, 0.12, 0.12, 0.125));
    for r in 0..courses {
        let y = BASE + (r as f64 + 0.5) * TILE.y;
        let shift = if r % 2 == 0 { 0.0 } else { TILE.x * 0.5 };
        let n = ((long + shift) / TILE.x + 0.01).ceil() as usize;
        for c in 0..n {
            let (a, b) = ((c as f64 * TILE.x - shift).max(0.0), ((c + 1) as f64 * TILE.x - shift).min(long));
            let mid = p2((a + b) * 0.5, y);
            if b - a < 0.012 || holes.iter().any(|h| mid.x > h.0.x && mid.x < h.1.x && mid.y > h.0.y && mid.y < h.1.y) {
                continue;
            }
            let k = (r * 4096 + c) as u32;
            let (l1, l2) = (luck(k, seed + 1), luck(k, seed + 2));
            // set by hand: a hair out of true
            let lean = DMat3::from_rotation_x((l1 - 0.5) * 0.010) * DMat3::from_rotation_y((l2 - 0.5) * 0.008);
            let colour = if r == courses - 2 || r == 1 { green } else { white(k) };
            // a few are gone and have been patched with cement
            if luck(k, seed + 3) > 0.9985 {
                continue;
            }
            let p = at + turn * v(mid.x, mid.y, 0.0035 + 0.0008 * l1);
            if b - a > TILE.x - 0.001 {
                w.put(tile, colour, p, turn * lean);
            } else {
                w.block_turned(p, v(b - a - joint, TILE.y - joint, 0.008), 0.0012, colour, turn * lean);
            }
        }
    }
}

/// Built-up steel column, H shaped, with rivets, a base and brackets under the girder.
fn column(h: f64) -> (PieceMesh, PieceMesh) {
    let h_bar = Rolled::Joist(0.215, 0.215, 0.018);
    let split = 1.42;
    let cut_at = |a: f64, b: f64| {
        let mut m = bar(h_bar, v(0.0, a, 0.0), v(0.0, b, 0.0), DVec3::Z);
        for z in [-1.0, 1.0] {
            for x in [-0.055, 0.055] {
                rivets(&mut m, v(x, a, z * 0.1075), v(x, b, z * 0.1075), DVec3::Z * z, 0.115, 0.0125);
            }
        }
        m
    };
    let mut low = cut_at(0.0, split);
    join(&mut low, &soft_box(v(-0.17, 0.0, -0.17), v(0.17, 0.022, 0.17), 0.003));
    for z in [-0.115, 0.115] {
        join(&mut low, &soft_box(v(-0.15, 0.02, z - 0.008), v(0.15, 0.26, z + 0.008), 0.003));
    }
    let mut high = cut_at(split, h);
    join(&mut high, &soft_box(v(-0.19, h - 0.02, -0.15), v(0.19, h, 0.15), 0.003));
    for x in [-1.0, 1.0] {
        let mut o = vec![p2(0.0, -0.40), p2(0.42, -0.02), p2(0.42, 0.0), p2(0.0, 0.0)];
        if x < 0.0 {
            o = o.iter().rev().map(|p| p2(-p.x, p.y)).collect();
        }
        let web = plate(&o, -0.008, 0.008, 0.002);
        join(&mut high, &moved(web, DMat3::IDENTITY, v(x * 0.009, h - 0.02, 0.0)));
    }
    (low, high)
}

/// Tube lamp fitting, 1.24 m long along X, hanging with its top at y = 0.
fn fitting(w: &mut Works, at: DVec3, yaw: f64, light: Vec3) {
    let turn = DMat3::from_rotation_y(yaw);
    let body = [p2(-0.085, -0.02), p2(-0.05, 0.0), p2(0.05, 0.0), p2(0.085, -0.02), p2(0.085, -0.055), p2(-0.085, -0.055), p2(-0.085, -0.02)];
    w.add(moved(extrude(&body, -0.64, 0.64), turn, at), coat(F::Enamel, 0.70, 0.70, 0.66));
    w.lamp(at + v(0.0, -0.072, 0.0), turn * v(0.60, 0.0, 0.0), turn * v(0.0, 0.0, 0.065), light);
    for x in [-0.615, 0.615] {
        w.block_turned(at + turn * v(x, -0.065, 0.0), v(0.022, 0.035, 0.155), 0.004, coat(F::Enamel, 0.70, 0.70, 0.66), turn);
    }
}

/// Slatted oak bench with arm rests, `long` metres, facing +Z, its back at z = 0.
fn seat(long: f64) -> (PieceMesh, PieceMesh) {
    let (mut wood, mut iron) = (PieceMesh::default(), PieceMesh::default());
    let h = long * 0.5;
    for i in 0..5 {
        let z = 0.12 + f64::from(i) * 0.082;
        let y = 0.425 + (f64::from(i) - 1.6).powi(2) * 0.0035;
        join(&mut wood, &soft_box(v(-h, y, z), v(h, y + 0.030, z + 0.070), 0.007));
    }
    for i in 0..4 {
        let y = 0.52 + f64::from(i) * 0.095;
        join(&mut wood, &moved(soft_box(v(-h, 0.0, 0.0), v(h, 0.075, 0.026), 0.007), DMat3::from_rotation_x(-0.16), v(0.0, y, 0.075 - f64::from(i) * 0.015)));
    }
    let n = (long / 0.62).round().max(1.0) as usize;
    for i in 0..=n {
        let x = -h + 0.03 + (long - 0.06) * i as f64 / n as f64;
        join(&mut wood, &soft_box(v(x - 0.022, 0.0, 0.10), v(x + 0.022, 0.42, 0.155), 0.005));
        join(&mut wood, &soft_box(v(x - 0.022, 0.0, 0.45), v(x + 0.022, 0.42, 0.505), 0.005));
        join(&mut wood, &soft_box(v(x - 0.018, 0.375, 0.09), v(x + 0.018, 0.425, 0.52), 0.005));
        join(&mut iron, &tube(&[v(x, 0.44, 0.50), v(x, 0.62, 0.49), v(x, 0.655, 0.45), v(x, 0.66, 0.12)], 0.011, 8));
    }
    (wood, iron)
}

/// Litter bin of steel straps.
fn bin(w: &mut Works, at: DVec3) {
    let c = coat(F::OldPaint, 0.03, 0.09, 0.07);
    let mut m = PieceMesh::default();
    for i in 0..26 {
        let a = f64::from(i) / 26.0 * 2.0 * PI;
        let o = v(a.cos(), 0.0, a.sin());
        join(&mut m, &moved(soft_box(v(-0.010, 0.05, -0.002), v(0.010, 0.86, 0.002), 0.001), DMat3::from_rotation_y(FRAC_PI_2 - a), o * 0.27));
    }
    for (y, r) in [(0.05, 0.272), (0.45, 0.276), (0.86, 0.285)] {
        join(&mut m, &lathe(&[p2(r - 0.01, y - 0.018), p2(r + 0.006, y - 0.016), p2(r + 0.006, y + 0.016), p2(r - 0.01, y + 0.018)], DVec3::ZERO, 32));
    }
    w.add(moved(m, DMat3::IDENTITY, at), c);
    w.add(moved(lathe(&[p2(0.0, 0.03), p2(0.255, 0.03), p2(0.262, 0.90), p2(0.30, 0.93)], DVec3::ZERO, 24), DMat3::IDENTITY, at), coat(F::Cloth, 0.05, 0.05, 0.055));
}

/// Enamel sign with white letters, facing +Z.
fn plate_sign(w: &mut Works, words: &str, tall: f64, size: DVec2, at: DVec3, turn: DMat3, ground: Coat) {
    w.add(moved(plate(&round_rect(size * -0.5, size * 0.5, 0.018), -0.012, 0.0, 0.003), turn, at), ground);
    let tall = tall.min(size.x * 0.92 / width(words, 1.0));
    w.add(moved(cut(words, tall, 0.0008), turn, at + turn * v(0.0, -tall * 0.5, 0.0003)), coat(F::Enamel, 0.88, 0.88, 0.85));
}

/// Large printed sheets of our own in frames on the wall.
fn poster(w: &mut Works, at: DVec3, turn: DMat3, seed: usize) {
    let size = p2(1.15, 1.45);
    let ink = |a: [f32; 3]| of(F::Print, Vec3::from(a));
    let (ground, sun, near, words, small): ([f32; 3], [f32; 3], [f32; 3], &str, &str) = [
        ([0.03, 0.22, 0.33], [0.95, 0.72, 0.30], [0.02, 0.09, 0.10], "FERNBANK", "an island in the mist"),
        ([0.82, 0.36, 0.10], [0.98, 0.86, 0.55], [0.16, 0.04, 0.05], "BADLANDS", "by rail and by mule"),
        ([0.06, 0.05, 0.16], [0.90, 0.88, 0.80], [0.16, 0.12, 0.34], "RAINLINE", "at the Lyric nightly"),
        ([0.72, 0.80, 0.74], [0.80, 0.16, 0.10], [0.05, 0.22, 0.13], "FLORA", "the garden show"),
    ][seed % 4];
    w.add(moved(frame(size.x, size.y, 0.045, 0.022), turn, at), coat(F::Polished, 0.62, 0.62, 0.60));
    w.block_turned(at + turn * v(0.0, 0.0, 0.004), size.extend(0.004), 0.0005, ink(ground), turn);
    let disc: Vec<DVec2> = (0..48).map(|i| DVec2::from_angle(f64::from(i) / 24.0 * PI) * 0.27 + p2(0.16, 0.20)).collect();
    w.add(moved(plate(&disc, 0.0055, 0.0068, 0.0002), turn, at), ink(sun));
    // three ranges of hills, each darker than the one behind
    for k in 0..3 {
        let base = 0.02 - f64::from(k) * 0.16;
        let mut o = vec![p2(-size.x * 0.5, -size.y * 0.5 + 0.30), p2(size.x * 0.5, -size.y * 0.5 + 0.30)];
        for i in 0..=30 {
            let x = size.x * (0.5 - f64::from(i) / 30.0);
            o.push(p2(x, base + 0.09 * (x * 5.1 + f64::from(k) * 2.4 + seed as f64).sin() + 0.035 * (x * 13.0 + f64::from(k)).sin()));
        }
        let t = (k + 1) as f32 / 3.0;
        let z = 0.0070 + f64::from(k) * 0.0014;
        w.add(moved(plate(&o, z, z + 0.0012, 0.0002), turn, at), ink(Vec3::from(ground).lerp(Vec3::from(near), t).to_array()));
    }
    w.block_turned(at + turn * v(0.0, -size.y * 0.5 + 0.15, 0.007), v(size.x, 0.30, 0.006), 0.0005, ink([0.86, 0.83, 0.74]), turn);
    let tall = 0.115f64.min(size.x * 0.86 / width(words, 1.0));
    w.add(moved(cut(words, tall, 0.0006), turn, at + turn * v(0.0, -size.y * 0.5 + 0.135, 0.0102)), ink(near));
    w.add(moved(cut(small, 0.045, 0.0006), turn, at + turn * v(0.0, -size.y * 0.5 + 0.055, 0.0102)), ink(near));
}

/// Both platforms, the roof and the stairs. Tracks and trains are not in it.
#[must_use]
pub fn station(s: &StationSpec) -> Works {
    let mut half = Works::default();
    platform(&mut half, s);
    wall(&mut half, s);
    roof(&mut half, s);
    furniture(&mut half, s);
    stairway(&mut half, s);
    let mut w = Works::default();
    w.append(&half, DVec3::ZERO, 0.0);
    w.append(&half, DVec3::ZERO, PI);
    // floor under both tracks and the columns between them
    let l = s.half_length();
    w.block(v(-l, INVERT - 0.45, -s.wall() - 0.5), v(l, INVERT, s.wall() + 0.5), 0.01, coat(F::Concrete, 0.20, 0.19, 0.17));
    let (low, high) = column(ROOF - 0.30 - INVERT);
    let (low, high) = (w.shape(low, F::OldPaint), w.shape(high, F::OldPaint));
    let girder = w.shape(plate_girder(BAY, 0.42, 0.24, 0), F::OldPaint);
    for i in 0..=s.bays {
        let x = -l + i as f64 * BAY;
        w.stand(low, of(F::OldPaint, s.steel), v(x, INVERT, 0.0), 0.0);
        w.stand(high, coat(F::OldPaint, 0.42, 0.41, 0.34), v(x, INVERT, 0.0), 0.0);
        if i < s.bays {
            w.stand(girder, coat(F::OldPaint, 0.42, 0.41, 0.34), v(x, ROOF + 0.12, 0.0), 0.0);
        }
    }
    w
}

/// The station in the pieces it is built of, for when it is about to be broken: see [`crate::solid`].
#[must_use]
pub fn station_whole(s: &StationSpec) -> Works {
    let mut w = station(s);
    let (l, z) = (s.half_length(), s.wall());
    crate::solid::dismantle(&mut w, vec![p2(-l, -z), p2(l, -z), p2(l, z), p2(-l, z)], INVERT, ROOF - INVERT);
    w
}

fn platform(w: &mut Works, s: &StationSpec) {
    let (l, p, e, z1) = (s.half_length(), s.platform, s.edge(), s.wall());
    let grey = |k: u32| {
        let q = luck(k, 5) as f32 * 0.05;
        coat(F::Platform, 0.31 + q, 0.295 + q, 0.27 + q)
    };
    // flags cast in two rows, with open joints
    let n = s.bays * 3;
    for i in 0..n {
        let x = -l + i as f64 * BENT;
        let mid = e + 0.66 + (z1 - e - 0.66) * 0.5;
        for (k, (a, b)) in [(e + 0.66, mid), (mid, z1)].into_iter().enumerate() {
            let k = (i * 2 + k) as u32;
            // never quite level with its neighbour
            let y = p + (luck(k, 9) - 0.5) * 0.004;
            w.block(v(x + 0.003, p - 0.20, a + 0.003), v(x + BENT - 0.003, y, b - 0.003), 0.004, grey(k));
        }
        w.block(v(x + 0.002, p - 0.20, e + 0.04), v(x + BENT - 0.002, p - 0.001, e + 0.655), 0.004, grey(i as u32 + 900));
    }
    w.block(v(-l, p - 0.30, e + 0.03), v(l, p - 0.19, z1), 0.004, coat(F::Concrete, 0.22, 0.21, 0.19));
    // timber rubbing strip and steel angle at the edge
    w.block(v(-l, p - 0.17, e - 0.02), v(l, p - 0.05, e + 0.035), 0.008, coat(F::Creosote, 0.10, 0.07, 0.045));
    w.block(v(-l, p - 0.045, e), v(l, p, e + 0.042), 0.004, coat(F::RailHead, 0.30, 0.29, 0.28));
    // warning strip: raised domes to feel underfoot
    let mut m = soft_box(v(0.002, 0.0, 0.002), v(0.608, 0.006, 0.608), 0.002);
    for i in 0..10 {
        for j in 0..10 {
            join(&mut m, &lathe(&[p2(0.0125, 0.0), p2(0.0105, 0.0032), p2(0.006, 0.005), p2(0.0, 0.0053)], v(0.0305 + 0.061 * f64::from(i), 0.006, 0.0305 + 0.061 * f64::from(j)), 10));
        }
    }
    let warn = w.shape(m, F::Rubber);
    for i in 0..(l * 2.0 / 0.61) as usize {
        let q = luck(i as u32, 77) as f32;
        w.stand(warn, coat(F::Platform, 0.80 - 0.12 * q, 0.50 - 0.09 * q, 0.035), v(-l + i as f64 * 0.61, p - 0.001, e + 0.043), 0.0);
    }
    // the wall under the platform stands back, so a person can get out of the way of a train
    w.block(v(-l, INVERT, e + 0.55), v(l, p - 0.28, e + 0.75), 0.004, coat(F::Concrete, 0.17, 0.16, 0.14));
    let (low, high) = column(ROOF - 0.30 - p);
    let (low, high) = (w.shape(low, F::OldPaint), w.shape(high, F::OldPaint));
    let girder = w.shape(plate_girder(BAY, 0.42, 0.24, 0), F::OldPaint);
    let z = e + 1.42;
    let cream = coat(F::OldPaint, 0.60, 0.57, 0.46);
    for i in 0..=s.bays {
        let x = -l + (i as f64) * BAY;
        if i < s.bays {
            w.stand(girder, cream, v(x, ROOF + 0.12, z), 0.0);
        }
        if i == 0 || i == s.bays {
            continue;
        }
        w.stand(low, of(F::OldPaint, s.steel), v(x, p, z), 0.0);
        w.stand(high, cream, v(x, p, z), 0.0);
        let short = s.name.replace("STREET", "ST").replace("AVENUE", "AV");
        for (turn, out) in [(PI, -0.122), (0.0, 0.122)] {
            plate_sign(w, &short, 0.075, p2(0.62, 0.16), v(x, p + 1.72, z + out + if out > 0.0 { 0.012 } else { -0.012 }), DMat3::from_rotation_y(turn), coat(F::Enamel, 0.012, 0.012, 0.014));
        }
    }
    // end walls between the platform and the tunnel
    for x in [-l - 0.3, l] {
        w.block(v(x, INVERT, TUNNEL_WALL), v(x + 0.3, COVER, z1 + 0.3), 0.004, coat(F::Tile, 0.62, 0.60, 0.53));
    }
}

fn wall(w: &mut Works, s: &StationSpec) {
    let (l, p, z) = (s.half_length(), s.platform, s.wall());
    let tile = w.shape(soft_box(v(-TILE.x * 0.5 + 0.0011, -TILE.y * 0.5 + 0.0011, -0.004), v(TILE.x * 0.5 - 0.0011, TILE.y * 0.5 - 0.0011, 0.004), 0.0014), F::Tile);
    let ink = palette(s);
    let cols = (BAY / STONE) as usize;
    let band: Vec<u32> = frieze(s, cols).into_iter().map(|m| w.shape(m, F::Mosaic)).collect();
    let (words, tc, tr) = tablet(s);
    let words: Vec<u32> = words.into_iter().map(|m| w.shape(m, F::Mosaic)).collect();
    let inner = p2((tc - 2 * BORDER) as f64, (tr - 2 * BORDER) as f64) * STONE;
    let name: Vec<(u32, Coat)> = set_by_hand(&s.name, NAME, inner, STONE * 1.05).into_iter().zip([ink[5].color, s.field]).flat_map(|(shades, c)| {
        shades.into_iter().zip([0.80, 1.0, 1.25]).map(move |(m, k)| (m, of(F::Glazed, (c * k).min(Vec3::splat(0.86)))))
    }).map(|(m, c)| (w.shape(m, F::Glazed), c)).collect();
    let size = p2(tc as f64, tr as f64) * STONE;
    let foot = BASE + (COURSES as f64 - 3.0) * TILE.y - size.y;
    let turn = DMat3::from_rotation_y(PI);
    let green = of(F::Tile, s.band);
    for i in 0..s.bays {
        // seen from the platform the wall's own x runs towards -X
        let at = v(-l + (i + 1) as f64 * BAY, p, z);
        let named = i % 2 == 0;
        let mid = BAY * 0.5;
        let lo = p2(mid - size.x * 0.5, foot);
        let holes: Vec<(DVec2, DVec2)> = if named { vec![(lo - 0.05, lo + size + 0.05)] } else { vec![] };
        tiled(w, s, tile, BAY, COURSES, &holes, at, turn, i as u32 * 100);
        if named {
            let c = lo + size * 0.5;
            w.block_turned(at + turn * v(c.x, c.y, -0.002), (size + 0.10).extend(0.008), 0.001, coat(F::Grout, 0.25, 0.23, 0.20), turn);
            for (k, m) in words.iter().enumerate() {
                w.put(*m, ink[k], at + turn * lo.extend(0.003), turn);
            }
            for (m, c) in &name {
                w.put(*m, *c, at + turn * (lo + size * 0.5).extend(0.003), turn);
            }
            w.add(moved(frame(size.x + 0.004, size.y + 0.004, 0.052, 0.022), turn, at + turn * c.extend(0.0)), of(F::Tile, s.band));
        } else {
            for (k, x) in [mid - 1.0, mid + 1.0].into_iter().enumerate() {
                poster(w, at + turn * v(x, 1.16, 0.010), turn, i / 2 * 2 + k + i / 2);
            }
        }
        // the band and its bright edges
        let y = band_foot();
        let high = FRIEZE as f64 * STONE;
        w.block_turned(at + turn * v(mid, y + high * 0.5, -0.06), v(BAY, high, 0.124), 0.001, coat(F::Grout, 0.30, 0.28, 0.24), turn);
        for (k, m) in band.iter().enumerate() {
            w.put(*m, ink[k], at + turn * v((BAY - cols as f64 * STONE) * 0.5, y, 0.004), turn);
        }
        for q in 0..30 {
            let x = (f64::from(q) + 0.5) * BAY / 30.0;
            for y in [y - 0.004, y + high + 0.018] {
                w.block_turned(at + turn * v(x, y, 0.006), v(BAY / 30.0 - 0.002, 0.034, 0.026), 0.010, green, turn);
            }
        }
    }
    // plaster from the band up to the roof
    let y = p + band_foot() + FRIEZE as f64 * STONE + 0.03;
    w.block(v(-l, y, z - 0.004), v(l, COVER, z + 0.12), 0.002, coat(F::Plaster, 0.62, 0.60, 0.53));
    w.block(v(-l, INVERT, z + 0.12), v(l, COVER, z + 0.5), 0.004, coat(F::Concrete, 0.3, 0.3, 0.28));
}

/// One jack arch between two beams, seen from below, running along Z from `z0` to `z1`, middle at
/// x = 0.
fn jack(z0: f64, z1: f64) -> PieceMesh {
    let half = BENT * 0.5 - 0.012;
    let arc: Vec<DVec2> = (0..=16).rev().map(|i| {
        let t = f64::from(i) / 8.0 - 1.0;
        p2(t * half, 0.050 + 0.19 * (1.0 - t * t).sqrt().powf(1.15))
    }).collect();
    // extrude runs along X with the section in (z, y): turn it to run along Z
    moved(extrude(&arc, -z1, -z0), DMat3::from_rotation_y(FRAC_PI_2), DVec3::ZERO)
}

fn roof(w: &mut Works, s: &StationSpec) {
    let (l, z1) = (s.half_length(), s.wall());
    let st = s.stairs();
    let cream = coat(F::OldPaint, 0.60, 0.57, 0.46);
    let white = coat(F::Plaster, 0.72, 0.70, 0.62);
    let short = st.near - 0.12;
    let joist = Rolled::Joist(0.165, 0.40, 0.016);
    let whole = w.shape(bar(joist, v(0.0, 0.20, 0.0), v(0.0, 0.20, z1), DVec3::Y), F::OldPaint);
    let cut_off = w.shape(bar(joist, v(0.0, 0.20, 0.0), v(0.0, 0.20, short), DVec3::Y), F::OldPaint);
    let (arch, arch_off) = (w.shape(jack(0.0, z1), F::Plaster), w.shape(jack(0.0, short), F::Plaster));
    let open = |x: f64| x > st.open_from() && x < st.top() + 0.15;
    let n = s.bays * 3;
    for i in 0..=n {
        let x = -l + i as f64 * BENT;
        w.stand(if open(x) { cut_off } else { whole }, cream, v(x, ROOF, 0.0), 0.0);
        if i < n {
            let c = x + BENT * 0.5;
            let hit = open(x) || open(x + BENT) || open(c);
            w.stand(if hit { arch_off } else { arch }, white, v(c, ROOF, 0.0), 0.0);
        }
    }
    let grey = coat(F::Concrete, 0.3, 0.3, 0.28);
    let (a, b) = (st.open_from(), st.top());
    w.block(v(-l, ROOF + 0.41, 0.0), v(l, COVER, short), 0.004, grey);
    w.block(v(-l, ROOF + 0.41, short), v(a, COVER, z1), 0.004, grey);
    w.block(v(b + 0.12, ROOF + 0.41, short), v(l, COVER, z1), 0.004, grey);
    // beam round the hole
    w.add(moved(plate_girder(b - a + 0.6, 0.46, 0.24, 0), DMat3::IDENTITY, v(a - 0.3, ROOF + 0.42, short)), cream);
    // pipes and cables along the wall
    for (z, y, r, c) in [(z1 - 0.16, ROOF - 0.10, 0.030, [0.30, 0.29, 0.27]), (z1 - 0.26, ROOF - 0.075, 0.018, [0.30, 0.29, 0.27]), (z1 - 0.33, ROOF - 0.075, 0.018, [0.32, 0.05, 0.03])] {
        w.add(tube(&[v(-l, y, z), v(a, y, z)], r, 12), of(F::OldPaint, Vec3::from(c)));
        for i in 0..((a + l) / BENT) as usize {
            let x = -l + i as f64 * BENT;
            w.block(v(x - 0.02, y - r - 0.006, z - r - 0.01), v(x + 0.02, ROOF + 0.01, z + r + 0.01), 0.003, coat(F::Rust, 0.10, 0.07, 0.05));
        }
    }
    let light = Vec3::new(9.5, 9.6, 8.4);
    let row = s.edge() + 0.62;
    for i in 0..s.bays * 2 {
        let x = -l + (i as f64 + 0.5) * BAY * 0.5;
        fitting(w, v(x, ROOF - 0.03, row), 0.0, light);
        if i % 2 == 0 && !open(x) && !open(x - 0.7) && !open(x + 0.7) {
            fitting(w, v(x, ROOF - 0.03, z1 - 1.15), 0.0, light);
        }
    }
    w.block(v(-l, ROOF - 0.035, row - 0.03), v(l, ROOF - 0.012, row + 0.03), 0.004, coat(F::Rust, 0.16, 0.14, 0.12));
}

fn furniture(w: &mut Works, s: &StationSpec) {
    let (l, p, z) = (s.half_length(), s.platform, s.wall());
    let st = s.stairs();
    let oak = coat(F::Wood, 0.30, 0.15, 0.055);
    let iron = coat(F::CastIron, 0.05, 0.05, 0.05);
    let back = DMat3::from_rotation_y(PI);
    let (wood, arms) = seat(2.5);
    let (wood, arms) = (w.shape(wood, F::Wood), w.shape(arms, F::CastIron));
    for i in (0..s.bays).step_by(2) {
        let x = -l + (i as f64 + 0.5) * BAY;
        if x > st.foot - 6.5 {
            continue;
        }
        w.put(wood, oak, v(x, p, z - 0.03), back);
        w.put(arms, iron, v(x, p, z - 0.03), back);
        bin(w, v(x - 1.85, p, z - 0.42));
    }
    // signs hung across the platform, read by people walking along it
    let black = coat(F::Enamel, 0.012, 0.012, 0.014);
    for x in [-l * 0.62, -l * 0.08, l * 0.36] {
        let (c, y) = (z - 2.0, ROOF - 0.42);
        for a in [-1.0, 1.0] {
            let turn = DMat3::from_rotation_y(a * FRAC_PI_2);
            plate_sign(w, &s.name, 0.15, p2(2.1, 0.32), v(x + a * 0.02, y, c), turn, black);
        }
        w.block(v(x - 0.02, y - 0.17, c - 1.06), v(x + 0.02, y + 0.17, c + 1.06), 0.004, black);
        for q in [-0.8, 0.8] {
            w.add(tube(&[v(x, y + 0.16, c + q), v(x, ROOF + 0.02, c + q)], 0.012, 8), coat(F::Rust, 0.12, 0.10, 0.08));
        }
    }
    gates(w, s);
}

/// Turnstiles across the way from the stairs, and the fence that goes with them.
fn gates(w: &mut Works, s: &StationSpec) {
    let (p, st) = (s.platform, s.stairs());
    let (x, z0, z1) = (st.foot - 4.2, st.near - 0.65, s.wall());
    let steel = coat(F::Polished, 0.62, 0.62, 0.60);
    let green = of(F::OldPaint, s.steel);
    let lane = (z1 - z0 - 0.24) / 3.0;
    for i in 0..4 {
        let z = z0 + 0.12 + lane * f64::from(i);
        let body: Vec<DVec2> = [(0.0, 0.0), (0.98, 0.0), (0.98, 0.78), (0.90, 0.90), (0.40, 1.00), (0.10, 1.00), (0.0, 0.90)].map(|(x, y)| p2(x, y)).to_vec();
        w.add(moved(plate(&body, -0.11, 0.11, 0.012), DMat3::IDENTITY, v(x, p, z)), steel);
        w.block(v(x + 0.03, p, z - 0.12), v(x + 0.95, p + 0.10, z + 0.12), 0.006, coat(F::CastIron, 0.05, 0.05, 0.05));
        w.block(v(x + 0.13, p + 0.995, z - 0.045), v(x + 0.34, p + 1.006, z + 0.045), 0.003, coat(F::CastIron, 0.02, 0.02, 0.02));
        if i == 3 {
            continue;
        }
        // three arms on a slanting hub
        let hub = v(x + 0.52, p + 0.80, z + 0.11);
        let axis = v(0.0, -1.0, 1.0).normalize();
        let a0 = v(0.0, 1.0, 1.0).normalize();
        for k in 0..3 {
            let a = f64::from(k) * 2.0 * PI / 3.0;
            let out = (a0 * a.cos() + DVec3::X * a.sin()) * 0.80 + axis * 0.60;
            w.add(tube(&[hub, hub + out.normalize() * (lane - 0.30).min(0.52)], 0.018, 14), steel);
        }
        w.add(moved(lathe(&[p2(0.075, -0.03), p2(0.075, 0.04), p2(0.05, 0.07), p2(0.0, 0.075)], DVec3::ZERO, 24), DMat3::from_rotation_x(3.0 * PI / 4.0 - FRAC_PI_2), hub), steel);
        w.block(v(x + 0.60, p + 0.905, z + 0.02), v(x + 0.68, p + 0.915, z + 0.08), 0.003, coat(F::Lamp, 0.1, 1.6, 0.25));
    }
    // fence of square bars from the gates to the stairs
    let y = p + 1.55;
    for (a, b) in [(v(x, 0.0, z0), v(st.foot + 0.6, 0.0, z0))] {
        let n = (a.distance(b) / 0.125).round() as usize;
        for h in [0.12, 0.80, 1.55] {
            w.beam(a + v(0.0, p + h, 0.0), b + v(0.0, p + h, 0.0), 0.022, 0.045, DVec3::Y, green);
        }
        for i in 0..=n {
            let q = a.lerp(b, i as f64 / n as f64);
            w.block(q + v(-0.0085, p + 0.12, -0.0085), q + v(0.0085, y + if i % 2 == 0 { 0.09 } else { 0.0 }, 0.0085), 0.002, green);
            if i % 14 == 0 {
                w.block(q + v(-0.03, p, -0.03), q + v(0.03, y + 0.12, 0.03), 0.005, green);
            }
        }
    }
    plate_sign(w, "ENTRY", 0.12, p2(1.3, 0.24), v(x + 0.45, ROOF - 0.32, (z0 + z1) * 0.5), DMat3::from_rotation_y(FRAC_PI_2), coat(F::Enamel, 0.012, 0.012, 0.014));
    plate_sign(w, "EXIT TO STREET", 0.12, p2(1.7, 0.24), v(x + 0.42, ROOF - 0.32, (z0 + z1) * 0.5), DMat3::from_rotation_y(-FRAC_PI_2), coat(F::Enamel, 0.42, 0.02, 0.015));
}

fn stairway(w: &mut Works, s: &StationSpec) {
    let st = s.stairs();
    let (p, top) = (s.platform, s.street);
    let stone = |k: usize| {
        let q = luck(k as u32, 3) as f32 * 0.05;
        coat(F::Platform, 0.27 + q, 0.265 + q, 0.25 + q)
    };
    let (a, b) = (st.near + 0.06, st.far);
    for i in 0..st.risers {
        let x = st.riser(i);
        let y = p + (i + 1) as f64 * st.rise;
        let next = if i + 1 == st.risers { x + 0.10 } else { st.riser(i + 1) + 0.03 };
        w.block(v(x, y - 0.16 - st.rise * 0.2, a), v(next, y - 0.004 * luck(i as u32, 8), b), 0.012, stone(i));
        // cast nosing with grooves
        w.block(v(x - 0.004, y - 0.022, a + 0.05), v(x + 0.075, y + 0.003, b - 0.05), 0.003, coat(F::RailHead, 0.24, 0.23, 0.21));
        for g in 0..3 {
            let q = x + 0.012 + f64::from(g) * 0.021;
            w.block(v(q, y + 0.002, a + 0.06), v(q + 0.009, y + 0.006, b - 0.06), 0.001, coat(F::RailHead, 0.34, 0.33, 0.31));
        }
    }
    // tiled sides, stepped along the slope: courses run level and end on the stair
    let tile = w.shape(soft_box(v(-TILE.x * 0.5 + 0.0011, -TILE.y * 0.5 + 0.0011, -0.004), v(TILE.x * 0.5 - 0.0011, TILE.y * 0.5 - 0.0011, 0.004), 0.0014), F::Tile);
    let (x0, x1) = (st.foot - 0.05, st.top() + 0.02);
    let bed = coat(F::Grout, 0.34, 0.32, 0.28);
    let roof_at = |x: f64| if x < st.open_from() { ROOF + 0.05 } else { top - 0.06 };
    let rows = ((top - p) / TILE.y) as usize;
    for (side, z, turn, from) in [(0, st.near + 0.045, DMat3::IDENTITY, st.open_from()), (1, st.far - 0.0, DMat3::from_rotation_y(PI), st.open_from() - 0.2)] {
        let out = if side == 0 { 1.0 } else { -1.0 };
        for r in 0..rows {
            let y = p + (r as f64 + 0.5) * TILE.y;
            for c in 0..((x1 - x0) / TILE.x) as usize {
                let x = x0 + (c as f64 + if r % 2 == 0 { 0.5 } else { 1.0 }) * TILE.x;
                let above = y - p - st.nosing(x);
                // below the roof the wall behind the far side is the platform's own
                if above < -0.25 || y > roof_at(x) || (side == 1 && y < ROOF - 0.40 && x < from) {
                    continue;
                }
                let k = (r * 512 + c) as u32 + side * 100_000;
                let q = luck(k, 61) as f32;
                let colour = if (0.93..1.01).contains(&above) { of(F::Tile, s.band * 1.25) } else { coat(F::Tile, 0.80 - 0.05 * q, 0.79 - 0.06 * q, 0.73 - 0.10 * q) };
                w.put(tile, colour, v(x, y, z + out * 0.004), turn);
            }
        }
    }
    let concrete = coat(F::Concrete, 0.33, 0.32, 0.30);
    // the wall towards the platform follows the slope below the roof
    let mut o = vec![p2(st.foot, p), p2(x1 + 0.12, p), p2(x1 + 0.12, top - 0.02), p2(st.open_from(), top - 0.02), p2(st.open_from(), ROOF)];
    o.extend([p2(st.foot + 0.6, p + st.nosing(st.foot + 0.6) + 0.95), p2(st.foot, p + 1.05)]);
    let mut m = PieceMesh::default();
    let ids: Vec<u32> = o.iter().map(|q| vert(&mut m, v(q.x, q.y, st.near + 0.045), DVec3::Z, *q)).collect();
    for t in foreplay_polyamour::building_mesh::triangulate_region(&[o.clone()]) {
        face(&mut m, t.map(|i| ids[i as usize]));
    }
    w.add(m, bed);
    w.add(plate(&o, st.near - 0.06, st.near + 0.040, 0.003), coat(F::Tile, 0.66, 0.65, 0.58));
    w.block(v(st.open_from() - 0.2, ROOF - 0.4, st.far + 0.001), v(x1 + 0.12, top - 0.02, st.far + 0.20), 0.003, bed);
    w.block(v(x1 + 0.02, p, st.near), v(x1 + 0.22, top - 0.18, st.far + 0.2), 0.003, concrete);
    w.block(v(st.open_from() - 0.14, ROOF + 0.02, st.near), v(st.open_from(), top - 0.02, st.far + 0.1), 0.003, coat(F::Tile, 0.70, 0.68, 0.60));
    // hand rails on both sides, with brackets
    let bright = coat(F::Polished, 0.60, 0.60, 0.58);
    for (z, wall) in [(st.near + 0.125, st.near + 0.045), (st.far - 0.08, st.far)] {
        let h = st.half();
        let mut line = vec![v(st.foot - 0.30, p + 0.90, z)];
        for x in [st.foot, st.riser(h - 1) + st.run * 0.5, st.riser(h) - 0.05, st.riser(st.risers - 1), st.top()] {
            line.push(v(x, p + st.nosing(x) + 0.90, z));
        }
        w.add(tube(&line, 0.021, 16), bright);
        for l in line.windows(2).skip(1) {
            let c = (l[0] + l[1]) * 0.5;
            w.add(tube(&[c, c - v(0.0, 0.06, 0.0), v(c.x, c.y - 0.07, wall)], 0.008, 8), bright);
        }
    }
    // lamps on the wall down the stairs
    let l = Vec3::new(8.0, 7.9, 6.6);
    for x in [st.open_from() + 1.3, st.open_from() + 4.2] {
        let y = (p + st.nosing(x) + 2.3).min(top - 0.35);
        w.block(v(x - 0.62, y - 0.05, st.near + 0.05), v(x + 0.62, y + 0.05, st.near + 0.10), 0.008, coat(F::Enamel, 0.7, 0.7, 0.66));
        w.lamp(v(x, y, st.near + 0.113), v(0.58, 0.0, 0.0), v(0.0, 0.042, 0.0), l);
    }
    w.add(moved(bead(0.03, st.near - 0.06, st.far + 0.1), DMat3::from_rotation_y(-FRAC_PI_2), v(st.open_from(), ROOF + 0.03, 0.0)), coat(F::OldPaint, 0.60, 0.40, 0.03));
}
