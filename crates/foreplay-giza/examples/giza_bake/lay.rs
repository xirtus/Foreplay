// SPDX-License-Identifier: MPL-2.0
//! Lays every stone with its years.

use super::Res;
use super::land::{Land, ease};
use bevy_math::{DVec3, Quat, Vec3};
use foreplay_giza::history::{self, KHAFRE as KHAFRE_YEARS, KHUFU as KHUFU_YEARS, MENKAURE as MENKAURE_YEARS, QUARRIED};
use foreplay_giza::stones::{Kind, Masonry, Stone};
use foreplay_giza::{CORNER, FIELD, Mark};
use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_polyamour::giza_khafre::{PyramidSpec, khafre, menkaure};
use foreplay_polyamour::giza_khufu::{KhufuSpec, khufu};
use foreplay_polyamour::giza_plateau::{KHAFRE, KHUFU, MENKAURE, SPHINX};
use foreplay_polyamour::giza_pyramid::{Age, Detail, kind};
use foreplay_polyamour::giza_sphinx::{SphinxSpec, sphinx};
use std::collections::{HashMap, HashSet};

/// It is still there.
const STAYS: f32 = 4100.0;

pub struct Built {
    pub masonry: Masonry,
    /// The Sphinx when new and as it is today.
    pub statues: [(Vec<Mark>, Vec<u32>); 2],
    /// Top of whatever stands on each cell of the field above the land, 0 where nothing does.
    pub tops: Vec<f32>,
}

fn dice(a: u64, b: u64) -> f32 {
    let mut x = a.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ b.wrapping_mul(0xc2b2_ae3d_27d4_eb4f);
    x = (x ^ (x >> 31)).wrapping_mul(0xd6e8_feb8_6659_fd93);
    ((x ^ (x >> 32)) & 0xff_ffff) as f32 / 16_777_216.0
}

/// The way side `q` looks (0 south, 1 east, 2 north, 3 west) and its turn.
fn side(q: usize) -> (Vec3, Quat) {
    let turn = Quat::from_rotation_y(q as f32 * std::f32::consts::FRAC_PI_2);
    (turn * Vec3::Z, turn)
}

struct Row {
    q: usize,
    u: f32,
    y: [f32; 2],
    stone: Stone,
}

/// Clumps of one pyramid: a dozen courses high, a third of a side wide.
fn heap(m: &mut Masonry, rows: &[Row], far: impl Fn(usize, [f32; 2], [f32; 2]) -> Vec<Stone>, half: f32) {
    let band = 9.0;
    let top = rows.iter().fold(0.0f32, |a, r| a.max(r.y[1]));
    for q in 0..4 {
        for b in 0..(top / band).ceil() as i32 {
            for part in 0..3 {
                let wide = half * 2.0 / 3.0;
                let near: Vec<Stone> = rows
                    .iter()
                    .filter(|r| r.q == q && (r.y[0] / band).floor() as i32 == b && (((r.u + half) / wide).floor() as i32).clamp(0, 2) == part)
                    .map(|r| r.stone)
                    .collect();
                let from = -half + wide * part as f32;
                m.add(&near, &far(q, [b as f32 * band, (b + 1) as f32 * band], [from, from + wide]), side(q).0);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn pyramid(m: &mut Masonry, new: &BuildingModel, today: &BuildingModel, at: Vec3, base: f32, tall: f32, casing: f32, years: [f32; 2]) {
    let lean = base / tall;
    let face = |y: f32| base * (1.0 - y / tall);
    let when = |y: f32| history::laid(years, y / tall);
    let place = |c: DVec3| c.as_vec3();
    let spot = |c: Vec3, q: usize| {
        let (o, t) = side(q);
        (c.dot(t * Vec3::X), c.dot(o))
    };
    let of = |c: Vec3| if c.z.abs() >= c.x.abs() { if c.z > 0.0 { 0 } else { 2 } } else if c.x > 0.0 { 1 } else { 3 };
    // ---- the white skin ----
    let mut kept: HashSet<(i32, usize, i32)> = HashSet::new();
    for (p, b) in today.pieces.iter().zip(today.boxes()) {
        if p.tint == kind::CASING {
            let c = place(b.center);
            let q = of(c);
            let u = spot(c, q).0;
            for d in -1..=1 {
                kept.insert(((c.y * 4.0).round() as i32, q, u.round() as i32 + d));
            }
        }
    }
    let mut courses: Vec<(f32, f32, Kind)> = Vec::new();
    let mut skin = Vec::new();
    for (p, b) in new.pieces.iter().zip(new.boxes()) {
        if p.tint != kind::CASING {
            continue;
        }
        let c = place(b.center);
        let e = {
            let r = |k: usize| (0..3).map(|a| (b.axes[a][k] * b.half[a]).abs()).sum::<f64>() as f32;
            Vec3::new(r(0), r(1), r(2))
        };
        let (y0, y1) = (c.y - e.y, c.y + e.y);
        if y0 < -0.5 {
            continue;
        }
        let stuff = if b.stuff == Stuff::Granite { Kind::Granite } else { Kind::Casing };
        if !courses.iter().any(|k| (k.0 - y0).abs() < 0.02) {
            courses.push((y0, y1, stuff));
        }
        let whole = c.x.abs() < 0.05 && c.z.abs() < 0.05;
        let corner = !whole && (c.x.abs() - c.z.abs()).abs() < 0.05;
        let sides: Vec<usize> = if whole {
            vec![0, 1, 2, 3]
        } else if corner {
            // named after the side at whose right end it stands
            vec![match (c.x > 0.0, c.z > 0.0) { (true, true) => 0, (true, false) => 1, (false, false) => 2, _ => 3 }]
        } else {
            vec![of(c)]
        };
        for q in sides {
            let (out, turn) = side(q);
            let along = turn * Vec3::X;
            let foot = face(y0);
            let (u, back) = if whole { (0.0, 0.0) } else { (c.dot(along), c.dot(out) - (along.cross(Vec3::Y).abs() * e).element_sum()) };
            let wide = if whole { foot } else { (along.abs() * e).element_sum() };
            let deep = (foot - back) * 0.5;
            let seed = (c.x * 100.0) as i64 as u64 ^ ((c.z * 100.0) as i64 as u64) << 20 ^ ((y0 * 50.0) as u64) << 40 ^ q as u64;
            let stay = kept.contains(&((c.y * 4.0).round() as i32, q, u.round() as i32));
            // from the top down, for a century
            let taken = if stay { STAYS } else { QUARRIED[0] + (QUARRIED[1] - QUARRIED[0]) * (0.86 * (1.0 - y0 / tall).powf(1.3) + 0.14 * dice(seed, 1)) };
            let flags = u8::from(whole) | u8::from(whole || corner) << 1;
            let mid = along * u + out * (back + deep) + Vec3::Y * (y0 + y1) * 0.5;
            let tilt = Quat::from_rotation_y((dice(seed, 2) - 0.5) * 0.004);
            let s = Stone::new(at + mid, Vec3::new(wide - 0.002, (y1 - y0) * 0.5 - 0.001, deep), lean, turn * tilt, [when(y0) + 0.2 + 0.2 * dice(seed, 3), taken], stuff, flags, (dice(seed, 4) * 65535.0) as u16);
            skin.push(Row { q, u, y: [y0, y1], stone: s });
        }
    }
    courses.sort_by(|a, b| a.0.total_cmp(&b.0));
    let edge = |y: f32| QUARRIED[0] + (QUARRIED[1] - QUARRIED[0]) * (0.86 * (1.0 - y / tall).powf(1.3) + 0.07);
    let whole_skin = |q: usize, y0: f32| skin.iter().filter(|r| r.q == q && (r.y[0] - y0).abs() < 0.02).all(|r| r.stone.years()[1] > 3000.0);
    let long_skin = |q: usize, band: [f32; 2], part: [f32; 2]| {
        let (out, turn) = side(q);
        courses
            .iter()
            .filter(|c| c.0 >= band[0] && c.0 < band[1])
            .filter_map(|&(y0, y1, k)| {
                let foot = face(y0);
                let (l, r) = (part[0].max(-foot), part[1].min(foot));
                if r - l < 0.02 {
                    return None;
                }
                let deep = (casing * 0.5 + 0.2).min(foot * 0.5);
                let ends = u8::from(l <= -foot) | u8::from(r >= foot) << 1;
                Some(Stone::new(at + out * (foot - deep) + turn * Vec3::X * (l + r) * 0.5 + Vec3::Y * (y0 + y1) * 0.5, Vec3::new((r - l) * 0.5, (y1 - y0) * 0.5, deep), lean, turn, [when(y0) + 0.2, if whole_skin(q, y0) { STAYS } else { edge(y0) }], k, ends | 4, (dice(y0.to_bits().into(), q as u64) * 65535.0) as u16))
            })
            .collect()
    };
    heap(m, &skin, long_skin, base);
    // ---- the rough stone behind it ----
    let mut core = Vec::new();
    let high = today.pieces.iter().zip(today.boxes()).filter(|(p, _)| p.tint == kind::CORE).map(|(_, b)| (b.center.y + b.half.y) as f32).fold(0.0, f32::max);
    for (i, (p, b)) in today.pieces.iter().zip(today.boxes()).enumerate() {
        if p.tint != kind::CORE && p.tint != kind::RUBBLE {
            continue;
        }
        let c = place(b.center);
        let q = of(c);
        let (out, _) = side(q);
        let (u, v) = spot(c, q);
        // only what can be seen
        if c.y < 0.0 || v + 1.2 < face(c.y) - casing - 2.3 {
            continue;
        }
        // its axes, sorted: along the side, up, out
        let pick = |d: Vec3| (0..3).max_by(|&a, &k| b.axes[a].as_vec3().dot(d).abs().total_cmp(&b.axes[k].as_vec3().dot(d).abs())).unwrap_or(0);
        let (kz, ky) = (pick(out), pick(Vec3::Y));
        if kz == ky {
            continue;
        }
        let kx = 3 - kz - ky;
        let ax = |k: usize, d: Vec3| b.axes[k].as_vec3() * b.axes[k].as_vec3().dot(d).signum();
        let (z, y) = (ax(kz, out), ax(ky, Vec3::Y));
        let turn = Quat::from_mat3(&bevy_math::Mat3::from_cols(y.cross(z), y, z)).normalize();
        let h = Vec3::new(b.half[kx] as f32, b.half[ky] as f32, b.half[kz] as f32);
        let y0 = c.y - h.y;
        let rubble = p.tint == kind::RUBBLE;
        let from = if rubble { edge(c.y) } else { when(y0.max(0.0)) + 0.1 * dice(i as u64, 7) };
        core.push(Row { q, u, y: [c.y, c.y], stone: Stone::new(at + c, h, 0.0, turn, [from, STAYS], Kind::Core, 0, (dice(i as u64, 8) * 65535.0) as u16) });
    }
    let long_core = |q: usize, band: [f32; 2], part: [f32; 2]| {
        let (out, turn) = side(q);
        courses
            .iter()
            .filter(|c| c.0 >= band[0] && c.0 < band[1] && c.1 < high + 0.1)
            .filter_map(|&(y0, y1, _)| {
                let foot = (face(y1) - casing - 0.35).max(0.5);
                let (l, r) = (part[0].max(-foot), part[1].min(foot));
                if r - l < 0.02 {
                    return None;
                }
                let deep = 1.4f32.min(foot * 0.5);
                Some(Stone::new(at + out * (foot - deep) + turn * Vec3::X * (l + r) * 0.5 + Vec3::Y * (y0 + y1) * 0.5, Vec3::new((r - l) * 0.5, (y1 - y0) * 0.5, deep), 0.0, turn, [when(y0), STAYS], Kind::Core, 4, (dice(y0.to_bits().into(), 9 + q as u64) * 65535.0) as u16))
            })
            .collect()
    };
    // ---- the flat top while it grows, and today's ----
    let mut floors = Vec::new();
    for (k, &(y0, y1, _)) in courses.iter().enumerate() {
        let half = face(y1) - casing - 0.6;
        if half < 0.6 {
            continue;
        }
        let last = y1 < high + 0.1 && courses.get(k + 1).is_none_or(|c| c.1 >= high + 0.1);
        let gone = if last { STAYS } else { courses.get(k + 2).map_or(years[1] + 0.5, |c| when(c.0) + 0.2) };
        floors.push(Stone::new(at + Vec3::Y * (y0 + y1) * 0.5, Vec3::new(half, (y1 - y0) * 0.5, half), 0.0, Quat::IDENTITY, [when(y0), gone], Kind::Floor, 0, 0));
    }
    m.add(&floors, &[], Vec3::ZERO);
    heap(m, &core, long_core, base);
}

/// A plain battered building of blocks: a tomb, a pyramid of a queen, a wall.
struct Pile {
    at: Vec3,
    yaw: f32,
    half: [f32; 2],
    tall: f32,
    /// How far each face leans back for a metre up, height of a course, length of a stone.
    lean: f32,
    course: f32,
    long: f32,
    kind: Kind,
    years: [f32; 2],
    /// Share of the skin that was carried off, and between which years.
    robbed: f32,
    robbers: [f32; 2],
}

/// What stands where, for the sand: middle, turn, half sides, foot, height, lean.
type Block = (Vec3, f32, [f32; 2], f32, f32);

fn pile(m: &mut Masonry, solid: &mut Vec<Block>, p: &Pile) {
    solid.push((p.at, p.yaw, p.half, p.tall, p.lean));
    let turn = Quat::from_rotation_y(p.yaw);
    let n = (p.tall / p.course).round().max(1.0) as usize;
    let h = p.tall / n as f32;
    let key = (p.at.x * 7.0) as i64 as u64 ^ ((p.at.z * 11.0) as i64 as u64) << 24;
    let per = (h / p.tall) * (p.years[1] - p.years[0]);
    let when = |k: usize| p.years[0] + k as f32 * per;
    let (mut near, mut far) = (Vec::new(), Vec::new());
    // people carry a wall off from the top down, here more and there less: what is left at the end,
    // as a share of its height, along the wall
    let left = |q: usize, u: f32| {
        let at = |i: f32| dice(key ^ 0x77 ^ (q as u64) << 40, (i + 500.0) as u64);
        let soft = |s: f32| {
            let v = u / s;
            at(v.floor()) + (at(v.floor() + 1.0) - at(v.floor())) * ease(0.0, 1.0, v - v.floor())
        };
        1.0 - p.robbed * (0.30 + 0.75 * soft(5.3) + 0.25 * soft(1.7))
    };
    let mean = ((1.0 - p.robbed * 0.8).max(0.0) * n as f32) as usize;
    let fell = p.robbers[0] + (p.robbers[1] - p.robbers[0]) * 0.55;
    // the year a stone at share `s` of the height goes, if `keep` is left there
    let goes = |s: f32, keep: f32, r: f32| if s <= keep { STAYS } else { p.robbers[0] + (p.robbers[1] - p.robbers[0]) * ((1.0 - s) / (1.0 - keep).max(0.05) * 0.85 + 0.15 * r) };
    for k in 0..n {
        let y = k as f32 * h;
        let shrink = p.lean * y;
        let (hx, hz) = (p.half[0] - shrink, p.half[1] - shrink);
        if hx.min(hz) < 0.3 {
            break;
        }
        let thick = 1.1f32.min(hx.min(hz));
        for q in 0..4 {
            let (_, t) = side(q);
            let (run, reach) = if q % 2 == 0 { (hx, hz) } else { (hz, hx) };
            let t = turn * t;
            let mid = |u: f32, d: f32| p.at + t * Vec3::new(u, y + h * 0.5, reach - d);
            far.push(Stone::new(mid(0.0, thick * 0.5), Vec3::new(run, h * 0.5, thick * 0.5), p.lean, t, [when(k), if p.robbed > 0.6 { p.robbers[0].midpoint(p.robbers[1]) } else { STAYS }], p.kind, 7, (dice(key, (k * 4 + q) as u64) * 65535.0) as u16));
            let mut u = -run;
            let mut j = 0u64;
            while u < run - 0.05 {
                let r = |i: u64| dice(key ^ (k as u64) << 48 ^ (q as u64) << 56, j * 16 + i);
                let mut l = p.long * (0.65 + 0.7 * r(0));
                if run - u - l < p.long * 0.5 {
                    l = run - u;
                }
                let (first, last) = (j == 0, u + l > run - 0.01);
                let share = (k as f32 + 0.35 + 0.5 * r(1)) / n as f32;
                let taken = goes(share, left(q, u + l * 0.5), r(2));
                let sit = t * Quat::from_euler(bevy_math::EulerRot::YXZ, (r(3) - 0.5) * 0.012, (r(4) - 0.5) * 0.01, (r(5) - 0.5) * 0.008);
                near.push(Stone::new(mid(u + l * 0.5, thick * 0.5 + 0.02 * r(6)), Vec3::new(l * 0.5 - 0.004, h * 0.5 - 0.003 - 0.014 * (q % 2) as f32, thick * 0.5), p.lean, sit, [when(k) + per * r(7), taken], p.kind, u8::from(first) | u8::from(last) << 1, (r(8) * 65535.0) as u16));
                u += l;
                j += 1;
            }
            // what lies behind: rubble and rough stone, in lumps
            let (run, reach) = (run - 0.9, reach - 0.95 - 0.35 * dice(key, 900 + (k * 4 + q) as u64));
            let mut u = -run;
            while run > 0.2 && u < run - 0.05 {
                let r = |i: u64| dice(key ^ 0xabcd ^ (k as u64) << 48 ^ (q as u64) << 56, j * 16 + i);
                let l = (p.long * 1.2 * (0.6 + 0.9 * r(0))).min(run - u);
                let d = 0.8f32.min(reach * 0.5).max(0.1);
                let s = Stone::new(p.at + t * Vec3::new(u + l * 0.5, y + h * 0.5, reach - d - 0.4 * r(1)), Vec3::new(l * 0.5, h * 0.5 - 0.035 - 0.03 * r(6) - 0.02 * (q % 2) as f32, d), 0.0, t * Quat::from_rotation_y((r(3) - 0.5) * 0.08), [when(k), goes((k as f32 + 0.5 * r(1)) / n as f32, left(q, u) + 0.08, r(2))], Kind::Core, 0, (r(8) * 65535.0) as u16);
                near.push(s);
                u += l;
                j += 1;
            }
        }
        // the top of what is done
        let floor = Stone::new(p.at + Vec3::Y * (y + h * 0.5), Vec3::new((hx - 1.6).max(0.2), h * 0.5 - 0.10, (hz - 1.6).max(0.2)), 0.0, turn, [when(k), if k + 1 == n { if p.robbed > 0.2 { fell } else { STAYS } } else { when(k + 1) + per }], Kind::Floor, 0, 0);
        if p.robbed > 0.2 && k == mean {
            let s = Stone::new(p.at + Vec3::Y * (y + h * 0.5), Vec3::new((hx - 1.6).max(0.2), h * 0.5 - 0.10, (hz - 1.6).max(0.2)), 0.0, turn, [fell, STAYS], Kind::Core, 0, 5);
            near.push(s);
            far.push(s);
        }
        near.push(floor);
        far.push(floor);
    }
    m.add(&near, &far, Vec3::ZERO);
}

/// A door for the soul on the face that looks along `out`: jambs set back one behind the other.
fn false_door(m: &mut Masonry, foot: Vec3, yaw: f32, lean: f32, tall: f32, years: [f32; 2]) {
    let t = Quat::from_rotation_y(yaw) * Quat::from_rotation_x(-lean.atan());
    let one = |x: f32, y: f32, z: f32, h: [f32; 3], k: u16| Stone::new(foot + t * Vec3::new(x, y, z), Vec3::from(h), 0.0, t, years, Kind::Wall, 0, 4000 + k);
    let w = tall * 0.30;
    let mut v = vec![
        one(-w, tall * 0.5, 0.05, [0.24, tall * 0.5, 0.22], 1),
        one(w, tall * 0.5, 0.05, [0.24, tall * 0.5, 0.22], 2),
        one(-w * 0.55, tall * 0.42, 0.0, [0.16, tall * 0.42, 0.16], 3),
        one(w * 0.55, tall * 0.42, 0.0, [0.16, tall * 0.42, 0.16], 4),
        one(0.0, tall * 0.88, 0.02, [w * 0.95, tall * 0.055, 0.18], 5),
        one(0.0, tall + 0.10, 0.12, [w * 1.35, 0.13, 0.34], 6),
        one(0.0, 0.08, 0.35, [w * 0.9, 0.12, 0.42], 7),
    ];
    // the round beam under the lintel
    v.extend((0..4).map(|k| Stone::new(foot + t * Vec3::new(0.0, tall * 0.76, 0.0), Vec3::new(w * 0.36, 0.09, 0.09), 0.0, t * Quat::from_rotation_x(k as f32 * 0.39), years, Kind::Wall, 0, 4010)));
    m.add(&v, &[], Vec3::ZERO);
}

fn tombs(m: &mut Masonry, solid: &mut Vec<Block>, land: &Land) {
    let ground = |x: f32, z: f32, hx: f32, hz: f32| [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0), (0.0, 0.0)].iter().map(|(a, b)| land.at(x + a * hx, z + b * hz)).fold(f32::MAX, f32::min) - 0.4;
    let mut mastaba = |x: f32, z: f32, half: [f32; 2], tall: f32, from: f32, seed: u64| {
        let r = |i: u64| dice(seed, i + 100);
        let y = ground(x, z, half[0], half[1]);
        let robbed = 0.25 + 0.65 * r(0);
        pile(m, solid, &Pile { at: Vec3::new(x, y, z), yaw: (r(1) - 0.5) * 0.012, half, tall, lean: 0.12 + 0.06 * r(2), course: 0.55 + 0.2 * r(3), long: 1.15 + 0.5 * r(4), kind: Kind::Wall, years: [from, from + 3.0], robbed, robbers: [-2150.0 + 900.0 * r(5), 1850.0] });
        // in the east face, near its south end
        let lean: f32 = 0.12 + 0.06 * r(2);
        false_door(m, Vec3::new(x + half[0] - lean * 0.5 + 0.02, y + 0.45, z + half[1] * 0.62), std::f32::consts::FRAC_PI_2, lean, (tall * 0.62).min(3.4), [from + 4.0, STAYS]);
    };
    // west of the Great Pyramid: streets of tombs for the court
    for i in 0..13 {
        for j in 0..7 {
            let s = (i * 31 + j) as u64;
            let r = |k: u64| dice(s, k);
            if r(0) < 0.14 {
                continue;
            }
            let (x, z) = (-474.0 + 23.5 * i as f32 + 3.0 * (r(1) - 0.5), -174.0 + 34.0 * j as f32 + 3.0 * (r(2) - 0.5));
            let big = r(3) > 0.88;
            mastaba(x, z, [5.2 + 1.8 * r(4) + if big { 1.6 } else { 0.0 }, 10.5 + 3.4 * r(5)], 3.6 + 2.1 * r(6) + if big { 1.6 } else { 0.0 }, -2570.0 + 80.0 * r(7), s + 1000);
        }
    }
    // east of it, for the king's children: long double tombs
    for i in 0..4 {
        for j in 0..2 {
            let s = (700 + i * 9 + j) as u64;
            mastaba(262.0 + 30.0 * i as f32, -42.0 + 96.0 * j as f32, [8.4, 37.0 + 4.0 * dice(s, 1)], 6.4 + 1.2 * dice(s, 2), -2566.0 + 9.0 * dice(s, 3), s + 2000);
        }
    }
    // the queens: three beside Khufu, three beside Menkaure
    let queens = [(197.0, -14.0, 23.7, 30.2, -2568.0), (197.0, 39.0, 23.9, 30.0, -2565.0), (197.0, 91.0, 23.1, 29.6, -2563.0), (-545.0, 836.0, 22.0, 28.4, -2514.0), (-595.0, 836.0, 15.6, 21.0, -2511.0), (-640.0, 836.0, 15.6, 21.0, -2509.0)];
    for (i, (x, z, h, tall, from)) in queens.into_iter().enumerate() {
        let y = ground(x, z, h, h);
        pile(m, solid, &Pile { at: Vec3::new(x, y, z), yaw: 0.003, half: [h, h], tall, lean: h / tall, course: if i < 4 { 0.86 } else { 0.95 }, long: 1.35, kind: Kind::Casing, years: [from, from + 6.0], robbed: 0.97, robbers: [1300.0, 1420.0] });
    }
    // Khafre's covered way, from the temple at his pyramid down to the one in the valley
    let (top, foot) = ([-196.0, 372.0], [322.0, 486.0]);
    let mut site = Site { m, solid, land };
    for s in [-2.6, 2.6] {
        site.wall([top[0], top[1] + s], [foot[0], foot[1] + s], &Course { thick: 2.0, tall: 4.2, long: 2.2, robbed: 0.96, years: [-2538.0, -2533.0] });
    }
    // his temples and that of the Sphinx: walls of huge blocks round a hall of granite pillars
    site.court([393.0, 487.0], [22.0, 22.0], 11.5, 6.0, 0.35, [-2548.0, -2538.0]);
    site.court([397.0, 430.0], [22.0, 24.0], 6.0, 5.0, 0.75, [-2543.0, -2534.0]);
    site.court([-206.0, 354.0], [18.0, 28.0], 9.0, 4.5, 0.90, [-2540.0, -2533.0]);
    site.court([147.0, 0.0], [20.0, 26.0], 7.0, 3.0, 0.98, [-2564.0, -2560.0]);
    site.court([-500.0, 739.0], [15.0, 24.0], 8.0, 4.0, 0.80, [-2512.0, -2506.0]);
    // the Wall of the Crow, south of the Sphinx: 200 m long and 10 high, with the builders' town behind it
    site.wall([330.0, 822.0], [530.0, 846.0], &Course { thick: 10.0, tall: 9.6, long: 1.9, robbed: 0.25, years: [-2572.0, -2566.0] });
}

struct Course {
    thick: f32,
    tall: f32,
    long: f32,
    robbed: f32,
    years: [f32; 2],
}

struct Site<'a> {
    m: &'a mut Masonry,
    solid: &'a mut Vec<Block>,
    land: &'a Land,
}

impl Site<'_> {
    /// A wall along a line, in lengths that each stand level.
    fn wall(&mut self, a: [f32; 2], b: [f32; 2], c: &Course) {
        let d = [b[0] - a[0], b[1] - a[1]];
        let run = d[0].hypot(d[1]);
        // one length where the ground is level
        let level = (0..=8).map(|k| self.land.at(a[0] + d[0] * k as f32 / 8.0, a[1] + d[1] * k as f32 / 8.0)).fold((f32::MAX, f32::MIN), |m, h| (m.0.min(h), m.1.max(h)));
        let n = if level.1 - level.0 < 1.1 { 1.0 } else { (run / 11.0).ceil().max(1.0) };
        for k in 0..n as usize {
            let at = |f: f32| self.land.at(a[0] + d[0] * f, a[1] + d[1] * f);
            let f = |o: f32| (k as f32 + 0.5 + o) / n;
            let y = at(f(0.0)).min(at(f(-0.45))).min(at(f(0.45))) - 0.4;
            let p = Pile {
                at: Vec3::new(a[0] + d[0] * f(0.0), y, a[1] + d[1] * f(0.0)),
                yaw: (-d[1]).atan2(d[0]),
                half: [run / n * 0.5, c.thick * 0.5],
                tall: c.tall,
                lean: 0.0,
                course: 0.95,
                long: c.long,
                kind: Kind::Wall,
                years: c.years,
                robbed: c.robbed,
                robbers: [-2100.0, 1700.0],
            };
            pile(self.m, self.solid, &p);
        }
    }

    fn court(&mut self, [x, z]: [f32; 2], [hx, hz]: [f32; 2], tall: f32, thick: f32, robbed: f32, years: [f32; 2]) {
        let c = Course { thick, tall, long: 2.9, robbed, years };
        for s in [-1.0, 1.0] {
            self.wall([x - hx, z + s * hz], [x + hx, z + s * hz], &c);
        }
        let (z0, z1) = (z - hz + thick * 0.5, z + hz - thick * 0.5);
        self.wall([x - hx, z0], [x - hx, z1], &c);
        // two doors look to the valley
        let door = [z - hz * 0.42, z + hz * 0.42];
        for (a, b) in [(z0, door[0] - 1.5), (door[0] + 1.5, door[1] - 1.5), (door[1] + 1.5, z1)] {
            if b - a > 0.8 {
                self.wall([x + hx, a], [x + hx, b], &c);
            }
        }
        let mut v = Vec::new();
        let high = (tall * 0.62).min(4.8);
        for i in 0..3 {
            for j in 0..4 {
                let p = [x + (i as f32 - 1.0) * hx * 0.42, z + (j as f32 - 1.5) * hz * 0.34];
                let y = self.land.at(p[0], p[1]) - 0.3;
                let k = (i * 4 + j) as u16;
                let gone = if dice(u64::from(k), (x * 3.0) as i64 as u64) < robbed * 0.8 { -900.0 + 1500.0 * dice(u64::from(k), 5) } else { STAYS };
                let one = |y: f32, h: Vec3, n: u16| Stone::new(Vec3::new(p[0], y, p[1]), h, 0.0, Quat::from_rotation_y(0.006 * f32::from(k % 5)), [years[0] + 1.0, gone], Kind::Granite, 0, 9000 + k + n);
                v.push(one(y + high * 0.5, Vec3::new(0.52, high * 0.5, 0.52), 0));
                v.push(one(y + high + 0.44, Vec3::new(0.5, 0.44, hz * 0.168), 40));
            }
        }
        self.m.add(&v, &[], Vec3::ZERO);
    }
}

/// The same shape with one corner in each `cell` metres.
fn plainer(v: &[Mark], idx: &[u32], cell: f32) -> (Vec<Mark>, Vec<u32>) {
    let mut cells: HashMap<[i32; 3], u32> = HashMap::new();
    let mut sums: Vec<(Vec3, Vec3, f32, f32)> = Vec::new();
    let of: Vec<u32> = v
        .iter()
        .map(|m| {
            let p = m.place();
            let k = *cells.entry((p / cell).round().to_array().map(|v| v as i32)).or_insert_with(|| {
                sums.push((Vec3::ZERO, Vec3::ZERO, 0.0, m.what()));
                sums.len() as u32 - 1
            });
            let s = &mut sums[k as usize];
            (s.0, s.1, s.2) = (s.0 + p, s.1 + m.way(), s.2 + 1.0);
            k
        })
        .collect();
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for t in idx.chunks_exact(3) {
        let t = [of[t[0] as usize], of[t[1] as usize], of[t[2] as usize]];
        let mut key = t;
        key.sort_unstable();
        if t[0] != t[1] && t[1] != t[2] && t[2] != t[0] && seen.insert(key) {
            out.extend(t);
        }
    }
    (sums.iter().map(|s| Mark::new(s.0 / s.2, s.1.normalize_or(Vec3::Y), s.3)).collect(), out)
}

fn statue(age: Age) -> Res<(Vec<Mark>, Vec<u32>)> {
    let model = sphinx(&SphinxSpec { age, detail: Detail::Near, ..Default::default() })?;
    let (mut v, mut idx) = (Vec::new(), Vec::new());
    for p in &model.pieces {
        let shape = &model.shapes[p.shape as usize];
        let mesh = &shape.lods[0].mesh;
        let base = v.len() as u32;
        let row = |r: usize, a: [f32; 3], w: f32| p.m[r][0] * a[0] + p.m[r][1] * a[1] + p.m[r][2] * a[2] + p.m[r][3] * w;
        for q in &mesh.vertices {
            let at = Vec3::new(row(0, q.pos, 1.0), row(1, q.pos, 1.0), row(2, q.pos, 1.0));
            let n = Vec3::new(row(0, q.normal, 0.0), row(1, q.normal, 0.0), row(2, q.normal, 0.0)).normalize_or(Vec3::Y);
            v.push(Mark::new(at, n, p.tint));
        }
        idx.extend(mesh.indices.iter().map(|i| i + base));
    }
    Ok(plainer(&v, &idx, 0.15))
}

pub fn build(land: &Land) -> Res<Built> {
    let (mut m, mut solid) = (Masonry::default(), Vec::new());
    let full = Detail::Full;
    let t = std::time::Instant::now();
    let two = |f: &dyn Fn(Age) -> Res<BuildingModel>| -> Res<[BuildingModel; 2]> { Ok([f(Age::New)?, f(Age::Today)?]) };
    let [a, b] = two(&|age| Ok(khufu(&KhufuSpec { age, detail: full, solid: true, ..Default::default() })?))?;
    pyramid(&mut m, &a, &b, KHUFU.at.as_vec3(), 115.165, 146.6, 1.25, KHUFU_YEARS);
    println!("  khufu {:.1} s, {} stones", t.elapsed().as_secs_f32(), m.stones.len());
    let [a, b] = two(&|age| Ok(khafre(&PyramidSpec { age, detail: full, solid: true, ..PyramidSpec::khafre() })?))?;
    pyramid(&mut m, &a, &b, KHAFRE.at.as_vec3(), 107.625, 143.5, 1.1, KHAFRE_YEARS);
    let [a, b] = two(&|age| Ok(menkaure(&PyramidSpec { age, detail: full, solid: true, ..PyramidSpec::menkaure() })?))?;
    pyramid(&mut m, &a, &b, MENKAURE.at.as_vec3(), 52.3, 65.5, 0.95, MENKAURE_YEARS);
    println!("  three pyramids {:.1} s, {} stones", t.elapsed().as_secs_f32(), m.stones.len());
    tombs(&mut m, &mut solid, land);
    let statues = [statue(Age::New)?, statue(Age::Today)?];

    // what the wind has to go round
    let n = FIELD.0;
    let mut tops = vec![0.0f32; n * n];
    let spot = |i: usize| [CORNER[0] + ((i % n) as f32 + 0.5) * FIELD.1, CORNER[1] + ((i / n) as f32 + 0.5) * FIELD.1];
    for (i, top) in tops.iter_mut().enumerate() {
        let [x, z] = spot(i);
        let ground = land.field[i];
        for (p, half, tall) in [(KHUFU, 114.0, 138.0), (KHAFRE, 106.6, 137.0), (MENKAURE, 51.4, 61.0)] {
            let d = (x - p.at.x as f32).abs().max((z - p.at.z as f32).abs());
            *top = top.max(p.at.y as f32 + tall * (1.0 - d / half) - ground);
        }
        for (at, yaw, half, tall, lean) in &solid {
            let d = Quat::from_rotation_y(-yaw) * Vec3::new(x - at.x, 0.0, z - at.z);
            let into = (half[0] - d.x.abs()).min(half[1] - d.z.abs());
            // cells whose middle lies just outside still hold some of it
            if into > -0.6 {
                *top = top.max(at.y + (into.max(0.0) / lean.max(0.05)).min(*tall) - ground);
            }
        }
    }
    let lion = SPHINX.at.as_vec3();
    for v in &statues[1].0 {
        let p = v.place() + lion;
        let (i, j) = (((p.x - CORNER[0]) / FIELD.1) as usize, ((p.z - CORNER[1]) / FIELD.1) as usize);
        let k = j * n + i;
        tops[k] = tops[k].max(p.y - land.field[k]);
    }
    Ok(Built { masonry: m, statues, tops })
}
