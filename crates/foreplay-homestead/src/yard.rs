// SPDX-License-Identifier: MPL-2.0
//! What lies around a house: lawn, drive, path, entrance porch, back patio, bushes and a tree.

use crate::dress::{WHITE, scheme};
use crate::look::{Look, fbm, noise};
use crate::masonry;
use crate::mesh::{HouseMesh, Pen, PlantKind, PlantSpot};
use crate::roof::gable;
use crate::things::leaf;
use crate::victorian;
use bevy_math::{Quat, Vec3};
use foreplay_hometown::model::*;
use foreplay_hometown::parts::Owner;
use std::f32::consts::{PI, TAU};

/// Outside doors with the way out of the house.
fn doors(b: &Building, style: OpeningStyle) -> Vec<(P2, P2, f64)> {
    let mut v = Vec::new();
    if let Some(st) = b.storeys.first() {
        for w in st.walls.iter().filter(|w| w.is_exterior()) {
            let l = w.length();
            let out = [(w.b[1] - w.a[1]) / l, -(w.b[0] - w.a[0]) / l];
            for o in w.openings.iter().filter(|o| o.style == style) {
                v.push((w.at(o.along, 0.0), out, o.width));
            }
        }
    }
    v
}

/// The lie of the land: nothing around a house is flat. It falls away from the walls so rain
/// runs off, rolls gently, and has the small bumps of an old lawn.
#[derive(Clone, Debug)]
pub struct Ground {
    outlines: Vec<Vec<P2>>,
    /// Slabs lie in the lawn: centre line x, half width, from y to y.
    slabs: Vec<[f32; 4]>,
    street: f32,
    seed: u32,
}

impl Ground {
    #[must_use]
    pub fn new(b: &Building) -> Self {
        let (lo, _, _) = b.extent();
        Self {
            outlines: b
                .storeys
                .first()
                .map_or_else(Vec::new, |s| s.outlines.clone()),
            slabs: Vec::new(),
            street: lo[1] as f32 - 11.0,
            seed: b.seed as u32,
        }
    }

    /// Height of the soil without the slabs pressed into it.
    #[must_use]
    pub fn natural(&self, x: f32, y: f32) -> f32 {
        let near = self
            .outlines
            .iter()
            .map(|o| {
                if o.len() > 4 {
                    return off(o, x, y);
                }
                let (lo, hi) = bounds(o);
                let dx = (lo[0] as f32 - x).max(x - hi[0] as f32).max(0.0);
                let dy = (lo[1] as f32 - y).max(y - hi[1] as f32).max(0.0);
                dx.hypot(dy)
            })
            .fold(f32::MAX, f32::min);
        let ease = |v: f32| {
            let t = v.clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let away = ease(near / 7.0);
        let kerb = ease((y - self.street) / 5.0);
        let roll = (fbm(Vec3::new(x * 0.075, y * 0.075, 3.0), self.seed, 3) - 0.5) * 1.5;
        let hump = (fbm(Vec3::new(x * 0.24, y * 0.24, 9.0), self.seed ^ 77, 3) - 0.42) * 0.75
            + (fbm(Vec3::new(x * 0.9, y * 0.9, 2.0), self.seed ^ 55, 3) - 0.5) * 0.16;
        let tuft = (fbm(Vec3::new(x * 3.4, y * 3.4, 1.0), self.seed ^ 99, 2) - 0.5) * 0.045;
        // soil banked against the foundation, then a slope away from it
        let bank = 0.06 * (1.0 - ease(near / 0.8)) - 0.10 * away;
        bank + kerb * (away * roll + ease(near / 2.6) * hump)
            + tuft * ease(near / 0.5)
            + 0.10 * (1.0 - kerb)
    }

    /// Ground along a path that was levelled by the people who laid it: no humps, only the rise.
    fn graded(&self, x: f32, y: f32) -> f32 {
        let n = 8;
        (-n..=n)
            .map(|k| self.natural(x, y + 0.32 * k as f32))
            .sum::<f32>()
            / (2 * n + 1) as f32
    }

    #[must_use]
    pub fn height(&self, x: f32, y: f32) -> f32 {
        let mut z = self.natural(x, y);
        for s in &self.slabs {
            let d = ((x - s[0]).abs() - s[1]).max(s[2] - y).max(y - s[3]);
            if d < 0.5 {
                // level with the slab beside it, not with the hump it was dug into
                let t = (d / 0.5).clamp(0.0, 1.0);
                let k = 1.0 - t * t * (3.0 - 2.0 * t);
                z += (self.graded(s[0], y) - 0.012 - z) * k;
            }
        }
        z
    }
}

/// How far a point lies outside an outline with corners of any kind; 0 inside.
fn off(o: &[P2], x: f32, y: f32) -> f32 {
    if inside(o, [f64::from(x), f64::from(y)]) {
        0.0
    } else {
        edge(o, x, y)
    }
}

/// Distance to the nearest side of an outline.
fn edge(o: &[P2], x: f32, y: f32) -> f32 {
    let p = Vec3::new(x, y, 0.0);
    let at = |q: P2| Vec3::new(q[0] as f32, q[1] as f32, 0.0);
    (0..o.len())
        .map(|i| {
            let (a, b) = (at(o[i]), at(o[(i + 1) % o.len()]));
            let t = ((p - a).dot(b - a) / (b - a).length_squared()).clamp(0.0, 1.0);
            p.distance(a.lerp(b, t))
        })
        .fold(f32::MAX, f32::min)
}

/// Lawn as one sheet of soil and turf that follows the ground.
fn lawn(p: &mut Pen, g: &Ground, x: [f32; 2], y: [f32; 2], skip: &dyn Fn(f32, f32) -> f32) {
    let step = |a: f32, b: f32, fine: [f32; 2]| {
        let mut v = vec![a];
        while v[v.len() - 1] < b {
            let u = v[v.len() - 1];
            let off = (fine[0] - u).max(u - fine[1]).max(0.0);
            v.push((u + 0.14 + off * 0.10).min(b));
        }
        v
    };
    let (xs, ys) = (
        step(x[0], x[1], [x[0] + 45.0, x[1] - 45.0]),
        step(y[0], y[1], [y[0], y[1] - 40.0]),
    );
    let rows: Vec<Vec<Vec3>> = xs
        .iter()
        .map(|&u| {
            ys.iter()
                .map(|&v| Vec3::new(u, v, g.height(u, v) - skip(u, v) - 0.05))
                .collect()
        })
        .collect();
    p.cloth(Look::Lawn, [0.105, 0.165, 0.045], &rows, 0.10);
}

/// Bare ground that knows how deep every point lies, so the right layer of soil shows.
fn ground_sheet(p: &mut Pen, g: &Ground, rows: &[Vec<Vec3>], t: f32) {
    let first = p.mesh.positions.len();
    p.cloth(Look::Ground, [0.23, 0.145, 0.082], rows, t);
    for k in first..p.mesh.positions.len() {
        let q = p.mesh.positions[k];
        p.mesh.local[k].z = q.z - g.natural(q.x, q.y);
    }
}

/// What a saw through the garden along `y` shows: turf on dark topsoil, subsoil and clay with
/// stones in them, gravel and footings under the house. Down to `deep`, seen from the front.
pub fn earth(b: &Building, y: f32, deep: f32, m: &mut HouseMesh) {
    let Some(st) = b.storeys.first() else { return };
    let g = Ground::new(b);
    let (lo, hi, _) = b.extent();
    let (x0, x1) = (lo[0] as f32 - 40.0, hi[0] as f32 + 40.0);
    let seed = b.seed as u32 ^ 0x51;
    let mut pen = Pen::new(m, Vec3::ZERO, 0.0, Owner::default(), seed);
    let house = |x: f32| {
        st.outlines.iter().any(|o| {
            let (a, z) = bounds(o);
            let y = f64::from(y);
            let x = f64::from(x);
            x > a[0] + 0.1 && x < z[0] - 0.1 && y > a[1] && y < z[1]
        })
    };
    let wave =
        |x: f32, k: u32, size: f32| (fbm(Vec3::new(x * 0.8, 0.0, 1.0), seed ^ k, 4) - 0.5) * size;
    // where the ground was dug out for the house the topsoil is gone
    let top = |x: f32| g.height(x, y) - if house(x) { 0.52 } else { 0.07 };
    let edges = |x: f32| {
        let h = g.natural(x, y);
        let t = top(x);
        let topsoil = t.min(h - 0.30 + wave(x, 1, 0.14));
        let subsoil = topsoil.min(h - 0.78 + wave(x, 2, 0.34));
        [t, topsoil, subsoil, deep.min(subsoil)]
    };
    let xs: Vec<f32> = (0..=((x1 - x0) / 0.11) as u32)
        .map(|i| x0 + 0.11 * i as f32)
        .collect();
    let rows: Vec<Vec<Vec3>> = xs
        .iter()
        .map(|&x| {
            let t = top(x);
            (0..=24)
                .map(|j| {
                    let z = t + (deep.min(t) - t) * j as f32 / 24.0;
                    // crumbs and spade marks
                    let rough = 0.07 * fbm(Vec3::new(x, z, 0.0) * 5.0, seed ^ 7, 4);
                    Vec3::new(x, y + 0.03 + rough, z)
                })
                .collect()
        })
        .collect();
    ground_sheet(&mut pen, &g, &rows, 0.04);
    let mut stone = |at: Vec3, r: f32, k: u32| {
        let c = |i: u32| noise(Vec3::new(k as f32 * 1.7, i as f32 * 3.1, 0.5), seed ^ 21);
        let grey = 0.22 + 0.25 * c(1);
        let half = Vec3::new(r * (0.8 + 0.7 * c(2)), r, r * (0.5 + 0.4 * c(3)));
        let turn = Quat::from_euler(bevy_math::EulerRot::XYZ, c(4) - 0.5, c(5) - 0.5, c(6) * 2.0);
        pen.within(at, turn).cushion(
            Look::Stone,
            [grey * 1.06, grey, grey * 0.90],
            [-half.x, -half.y, -half.z],
            [half.x, half.y, half.z],
            0.85,
        );
    };
    let count = ((x1 - x0) * 14.0) as u32;
    for k in 0..count {
        let r = |i: u32| noise(Vec3::new(k as f32 * 2.3, i as f32 * 5.7, 9.5), seed ^ 33);
        let x = x0 + (x1 - x0) * (k as f32 + r(1)) / count as f32;
        let e = edges(x);
        let z = e[0] - 0.1 - (e[0] - 0.1 - deep) * r(2).powf(0.7);
        stone(Vec3::new(x, y + 0.045, z), 0.012 + 0.07 * r(3).powi(3), k);
    }
    // a bed of gravel keeps the damp from the floor
    let mut k = 50_000;
    let mut x = lo[0] as f32;
    while x < hi[0] as f32 {
        x += 0.016;
        k += 1;
        if house(x) {
            let r = |i: u32| noise(Vec3::new(k as f32 * 2.9, i as f32 * 4.3, 2.5), seed ^ 35);
            let at = Vec3::new(x, y + 0.01 + 0.05 * r(1), top(x) + 0.05 - 0.10 * r(2));
            stone(at, 0.014 + 0.014 * r(3), k);
        }
    }
    // footings carry the foundation walls
    for w in st.walls.iter().filter(|w| w.load_bearing) {
        let (a, z) = (w.a[1].min(w.b[1]) as f32, w.a[1].max(w.b[1]) as f32);
        if z - a < 0.5 || y < a - 0.2 || y > z + 0.2 {
            continue;
        }
        let x = w.a[0] as f32;
        pen.block(
            Look::Concrete,
            [0.42, 0.41, 0.385],
            [x - 0.24, y - 0.004, -0.72],
            [x + 0.24, y + 0.3, -0.49],
            0.006,
        );
    }
}

/// Hash keys for the three independent random draws (yaw tilt, pitch tilt, settle height) of a
/// pavement flag at world coordinate `x`. `x` sweeps across zero from negative coordinates, so the
/// signed-to-unsigned key wraps through `u32::MAX` instead of overflowing.
#[inline]
fn pavement_flag_keys(x: f32) -> [u32; 3] {
    let k = (x * 10.0) as i32 as u32;
    [k, k.wrapping_add(1), k.wrapping_add(2)]
}

#[allow(clippy::too_many_lines)]
pub(crate) fn yard(b: &Building, grass: f32, m: &mut HouseMesh) {
    if crate::mainstreet::is_shop(b) {
        crate::mainstreet::pavement(b, m);
        return;
    }
    let Some(st) = b.storeys.first() else { return };
    let sch = scheme(b);
    let (lo, hi, _) = b.extent();
    let up = st.elevation as f32;
    let own = Owner::default();
    let mut ground = Ground::new(b);
    let street = lo[1] - 11.0;
    let mut pen = Pen::new(m, Vec3::ZERO, 0.0, own, b.seed as u32 ^ 0x9a4d);
    // pavement flags, each settled its own way
    let mut x = lo[0] as f32 - 40.0;
    while x < hi[0] as f32 + 40.0 {
        let [ky, kx, kz] = pavement_flag_keys(x);
        let t = Quat::from_rotation_y((pen.chance(ky) - 0.5) * 0.016)
            * Quat::from_rotation_x((pen.chance(kx) - 0.5) * 0.014);
        let z = 0.03 + 0.02 * pen.chance(kz);
        pen.within(Vec3::new(x, street as f32 - 0.75, z), t).block(
            Look::Concrete,
            [0.44, 0.43, 0.40],
            [0.004, -0.745, -0.4],
            [1.50, 0.745, 0.0],
            0.008,
        );
        x += 1.506;
    }
    pen.block(
        Look::Concrete,
        [0.42, 0.41, 0.39],
        [lo[0] as f32 - 60.0, street as f32 - 1.68, -0.4],
        [hi[0] as f32 + 60.0, street as f32 - 1.505, 0.03],
        0.02,
    );
    // the road is crowned and patched
    let rows: Vec<Vec<Vec3>> = (0..=260)
        .map(|i| {
            let x = lo[0] as f32 - 40.0 + (hi[0] - lo[0] + 80.0) as f32 * i as f32 / 260.0;
            (0..=50)
                .map(|j| {
                    let d = 9.0 * j as f32 / 50.0;
                    let crown = 0.11 * (1.0 - ((d - 4.5) / 4.5).powi(2));
                    let wear = (fbm(Vec3::new(x * 0.7, d * 0.7, 0.0), 41, 3) - 0.5) * 0.045;
                    Vec3::new(x, street as f32 - 1.68 - d, -0.13 + crown + wear)
                })
                .collect()
        })
        .collect();
    pen.cloth(Look::Asphalt, [0.085, 0.085, 0.088], &rows, 0.10);
    // what must stay clear of plants: (x0, x1) along the front
    let mut clear: Vec<(f32, f32)> = Vec::new();

    let mut drive: Vec<(f32, f32, f32, f32, f32)> = Vec::new();
    let mut path: Option<(f32, f32, f32)> = None;
    // the drive climbs to the garage floor
    for (p, out, w) in doors(b, OpeningStyle::GarageDoor) {
        if out[1] > -0.9 {
            continue;
        }
        let (x, y) = (p[0] as f32, p[1] as f32 - 0.10);
        let half = w as f32 / 2.0 + 0.35;
        clear.push((x - half, x + half));
        let run = y - street as f32;
        drive.push((x, half, y, run, up));
        let n = (run / 3.0).ceil() as usize;
        for k in 0..n {
            let (a, z) = (run * k as f32 / n as f32, run * (k + 1) as f32 / n as f32);
            let level = |t: f32| up * (1.0 - (t / run)).powf(1.3) - 0.015 + 0.055 * t / run;
            let slope = (level(a) - level(z)).atan2(z - a);
            for s in [-1.0f32, 1.0] {
                let mut q = pen.within(
                    Vec3::new(x, y - a, level(a)),
                    Quat::from_rotation_x(slope + (pen.chance(k as u32 * 2 + 7) - 0.5) * 0.010)
                        * Quat::from_rotation_y(s * 0.006 * pen.chance(k as u32 + 60)),
                );
                let l = (z - a) / slope.cos();
                q.block(
                    Look::Concrete,
                    [0.45, 0.44, 0.415],
                    [(s * 0.004).min(s * half), -l + 0.006, -0.35],
                    [(s * 0.004).max(s * half), 0.0, 0.0],
                    0.006,
                );
            }
        }
    }

    // front porch: deck, steps, two columns, a small gable
    for (p, out, _) in doors(b, OpeningStyle::ExteriorDoor) {
        let front = out[1] < -0.9;
        let (x, y) = (p[0] as f32, p[1] as f32 + out[1] as f32 * 0.09);
        let s = out[1] as f32;
        let (half, deep) = if front { (1.45, 1.75) } else { (0.75, 1.1) };
        if out[1].abs() < 0.9 {
            continue;
        }
        if let (true, Some((way, n))) = (front, victorian::way_down(b)) {
            // the porch belongs to the house; only the path is laid here
            clear.push((
                way.x - victorian::STEPS / 2.0 - 0.3,
                way.x + victorian::STEPS / 2.0 + 0.3,
            ));
            let from = way.y - victorian::GO * (n - 1) as f32 - 0.10;
            path = Some((way.x, from, street as f32));
            let mut q = pen.within(Vec3::new(way.x, 0.0, 0.0), Quat::IDENTITY);
            let slabs = ((from - street as f32) / 1.05).floor().max(1.0);
            let l = (from - street as f32) / slabs;
            for k in 0..slabs as usize {
                let v = from - l * k as f32;
                let z = ground.graded(way.x, v - l / 2.0) + 0.030;
                let fall = ((ground.graded(way.x, v) - ground.graded(way.x, v - l)) / l).atan();
                let tilt = Quat::from_rotation_y((q.chance(k as u32 + 5) - 0.5) * 0.026)
                    * Quat::from_rotation_x(fall + (q.chance(k as u32 + 45) - 0.5) * 0.022);
                let tone = 0.80 + 0.22 * q.chance(k as u32 + 85);
                q.within(Vec3::new(0.0, v - l / 2.0, z), tilt).block(
                    Look::Stone,
                    masonry::LIMESTONE.map(|c| c * tone),
                    [-0.62, -l / 2.0 + 0.008, -0.2],
                    [0.62, l / 2.0, 0.0],
                    0.009,
                );
            }
            continue;
        }
        if front {
            clear.push((x - half - 0.3, x + half + 0.3));
        }
        // everything is drawn as if the door faced -Y
        let mut q = pen.within(
            Vec3::new(x, y, 0.0),
            Quat::from_rotation_z(if s < 0.0 { 0.0 } else { PI }),
        );
        let top = up - 0.04;
        let clay = sch.clay;
        let n = (top / 0.17).ceil().max(1.0) as usize;
        let go = 0.32;
        q.block(
            Look::Concrete,
            clay.mortar,
            [-half + 0.07, -deep + 0.07, -0.3],
            [half - 0.07, 0.0, top - 0.055],
            0.0,
        );
        masonry::panel(
            &mut q,
            &clay,
            [-half + 0.02, half - 0.02],
            -deep + 0.03,
            [-0.10, top - 0.055],
            [Some(true), Some(false)],
            71,
        );
        for e in [-1.0f32, 1.0] {
            let mut r = q.within(
                Vec3::new(e * (half - 0.02), 0.0, 0.0),
                Quat::from_rotation_z(e * std::f32::consts::FRAC_PI_2),
            );
            let (a, z, own) = if e > 0.0 {
                (-deep + 0.03, 0.0, [Some(true), None])
            } else {
                (0.0, deep - 0.03, [None, Some(false)])
            };
            masonry::panel(&mut r, &clay, [a, z], 0.0, [-0.10, top - 0.055], own, 73);
        }
        // paving stones on the deck, the front row worn like the steps
        let rows = ((deep - 0.36) / 0.45).round().max(1.0) as usize;
        for r in 0..rows {
            let l = (deep - 0.36) / rows as f32;
            let (a, z) = (
                -deep + 0.36 + l * r as f32,
                -deep + 0.36 + l * (r + 1) as f32 - 0.005,
            );
            let cols = 4 + r % 2;
            for c in 0..cols {
                let w = 2.0 * half / cols as f32;
                let tone = masonry::LIMESTONE
                    .map(|v| v * (0.78 + 0.24 * q.chance((r * 9 + c) as u32 + 300)));
                let tip = Quat::from_rotation_x((q.chance((r * 9 + c) as u32 + 340) - 0.5) * 0.008);
                q.within(
                    Vec3::new(-half + w * (c as f32 + 0.5), (a + z) / 2.0, top),
                    tip,
                )
                .block(
                    Look::Stone,
                    tone,
                    [-w / 2.0 + 0.002, -(z - a) / 2.0, -0.055],
                    [w / 2.0 - 0.002, (z - a) / 2.0, 0.0],
                    0.005,
                );
            }
        }
        let t = 0.050;
        masonry::worn_tread(
            &mut q.within(Vec3::Z * (top - t / 2.0), Quat::IDENTITY),
            half + 0.012,
            -deep - 0.015,
            -deep + 0.355,
            t,
            50,
        );
        let w = if front { half - 0.15 } else { half - 0.05 };
        for k in 1..n {
            let z = top - top * k as f32 / n as f32;
            let d = deep + go * k as f32;
            q.block(
                Look::Concrete,
                clay.mortar,
                [-w + 0.06, -d + 0.06, -0.2],
                [w - 0.06, -d + 0.40, z - t],
                0.0,
            );
            masonry::panel(
                &mut q,
                &clay,
                [-w + 0.02, w - 0.02],
                -d + 0.025,
                [-0.10, z - t],
                [Some(k % 2 == 0), Some(k % 2 == 1)],
                80 + k as u64,
            );
            for e in [-1.0f32, 1.0] {
                let mut r = q.within(
                    Vec3::new(e * (w - 0.02), 0.0, 0.0),
                    Quat::from_rotation_z(e * std::f32::consts::FRAC_PI_2),
                );
                let (a, y1) = if e > 0.0 {
                    (-d + 0.025, -d + go + 0.02)
                } else {
                    (d - go - 0.02, d - 0.025)
                };
                let own = if e > 0.0 {
                    [Some(k % 2 == 0), None]
                } else {
                    [None, Some(k % 2 == 1)]
                };
                masonry::panel(
                    &mut r,
                    &clay,
                    [a, y1],
                    0.0,
                    [-0.10, z - t],
                    own,
                    90 + k as u64,
                );
            }
            masonry::worn_tread(
                &mut q.within(Vec3::Z * (z - t / 2.0), Quat::IDENTITY),
                w + 0.012,
                -d - 0.015,
                -d + go + 0.02,
                t,
                60 + k as u32,
            );
        }
        if front {
            // iron railings from the bottom step up to the columns
            let floor = |p: Vec3| {
                let k = ((-p.y - deep) / go).ceil().max(0.0).min((n - 1) as f32);
                top - top * k / n as f32
            };
            let low = -deep - go * (n - 1) as f32 + 0.12;
            for e in [-1.0f32, 1.0] {
                let x = e * (w - 0.11);
                let line = [
                    Vec3::new(x, low, top / n as f32 + 0.03),
                    Vec3::new(
                        x,
                        (low - deep) / 2.0 + 0.03,
                        (top + top / n as f32) / 2.0 + 0.03,
                    ),
                    Vec3::new(x, -deep + 0.11, top),
                ];
                masonry::railing(&mut q, &line, &floor, true);
                // short level run back to the wall
                let side = [
                    Vec3::new(e * (half - 0.10), -deep + 0.42, top),
                    Vec3::new(e * (half - 0.10), -0.14, top),
                ];
                masonry::railing(&mut q, &side, &|_| top, false);
            }
        }
        if front {
            let head = up + 2.62;
            for e in [-1.0f32, 1.0] {
                column(&mut q, [e * (half - 0.22), -deep + 0.22, top], head - top);
                // half column against the wall
                q.block(
                    Look::Paint,
                    WHITE,
                    [e * (half - 0.22) - 0.09, -0.05, top],
                    [e * (half - 0.22) + 0.09, 0.0, head],
                    0.003,
                );
            }
            let (a, z) = (half - 0.06, deep - 0.06);
            for (l, h) in [
                ([-a, -z, head], [a, -z + 0.30, head + 0.26]),
                ([-a, -z + 0.30, head], [-a + 0.30, 0.0, head + 0.26]),
                ([a - 0.30, -z + 0.30, head], [a, 0.0, head + 0.26]),
            ] {
                q.block(Look::Paint, WHITE, l, h, 0.004);
            }
            q.block(
                Look::Paint,
                WHITE,
                [-a + 0.28, -z + 0.28, head + 0.20],
                [a - 0.28, 0.0, head + 0.22],
                0.0,
            );
            q.block(
                Look::Paint,
                WHITE,
                [-a - 0.05, -z - 0.05, head + 0.26],
                [a + 0.05, 0.0, head + 0.30],
                0.008,
            );
            // gable towards the street: its ridge runs into the wall
            let len = z - 0.07;
            let mut g = q.within(
                Vec3::new(a - 0.07, -z + 0.0, head + 0.35),
                Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
            );
            gable(
                &mut g,
                len,
                2.0 * a - 0.14,
                0.55,
                0.14,
                [0.15, -0.0],
                sch.roof,
                None,
                [false; 2],
            );
            // tympanum
            let rise = (a) * 0.55;
            crate::dress::plate(
                &mut q,
                Look::Paint,
                WHITE,
                &[
                    [-a, head + 0.30],
                    [a, head + 0.30],
                    [0.0, head + 0.30 + rise],
                ],
                -z + 0.02,
                -z + 0.07,
            );
            // boards under the edge of the porch roof, and a moulding along the gable
            let tip = (a * a + (a * 0.55) * (a * 0.55)).sqrt();
            for e in [-1.0f32, 1.0] {
                let lean = (0.55f32).atan();
                let mut r = q.within(
                    Vec3::new(-e * (a + 0.06), -z, head + 0.30),
                    if e > 0.0 {
                        Quat::from_rotation_y(-lean)
                    } else {
                        Quat::from_rotation_z(PI) * Quat::from_rotation_y(-lean)
                    },
                );
                let (y0, y1) = (-0.165f32 * e, 0.10 * e);
                r.block(
                    Look::Paint,
                    WHITE,
                    [0.02, y0.min(y1), 0.012],
                    [tip + 0.05, y0.max(y1), 0.030],
                    0.0,
                );
                let (y0, y1) = (0.0 * e, 0.045 * e);
                r.block(
                    Look::Paint,
                    WHITE,
                    [0.02, y0.min(y1), -0.085],
                    [tip + 0.05, y0.max(y1), 0.012],
                    0.006,
                );
            }
            // lantern beside the door
            for e in [-1.0f32, 1.0] {
                lantern(&mut q, Vec3::new(e * 0.86, -0.025, up + 1.75));
            }
            // mat
            q.block(
                Look::Carpet,
                [0.16, 0.10, 0.055],
                [-0.42, -0.62, top],
                [0.42, -0.12, top + 0.014],
                0.003,
            );
            // path to the pavement
            let from = -deep - 0.32 * (n - 1) as f32 - 0.02;
            let to = street as f32 - y;
            path = Some((x, y + from, street as f32));
            let slabs = ((from - to) / 1.05).floor().max(1.0);
            let l = (from - to) / slabs;
            for k in 0..slabs as usize {
                let v = from - l * k as f32;
                let z = ground.graded(x, y + v - l / 2.0) + 0.030;
                let fall = ((ground.graded(x, y + v) - ground.graded(x, y + v - l)) / l).atan();
                let tilt = Quat::from_rotation_y((q.chance(k as u32 + 5) - 0.5) * 0.026)
                    * Quat::from_rotation_x(fall + (q.chance(k as u32 + 45) - 0.5) * 0.022);
                q.within(Vec3::new(0.0, v - l / 2.0, z), tilt).block(
                    Look::Concrete,
                    [0.46, 0.45, 0.42],
                    [-0.62, -l / 2.0 + 0.008, -0.2],
                    [0.62, l / 2.0, 0.0],
                    0.007,
                );
            }
        }
    }
    // patio behind the sliding door
    for (p, out, _) in doors(b, OpeningStyle::SlidingGlassDoor) {
        let (x, y) = (p[0] as f32, p[1] as f32);
        let s = out[1] as f32;
        let mut q = pen.within(
            Vec3::new(x, y + s * 0.10, 0.0),
            Quat::from_rotation_z(if s > 0.0 { 0.0 } else { PI }),
        );
        let top = up - 0.05;
        let n = 26;
        for k in 0..n {
            let a = 0.14 * k as f32;
            q.block(
                Look::Wood,
                [0.38, 0.25, 0.15],
                [-2.4, a, top - 0.028],
                [2.4, a + 0.135, top],
                0.003,
            );
        }
        q.block(
            Look::Wood,
            [0.38, 0.25, 0.15],
            [-2.42, 0.14 * n as f32 - 0.01, top - 0.25],
            [2.42, 0.14 * n as f32 + 0.03, top - 0.03],
            0.003,
        );
        for e in [-2.4f32, 2.36] {
            q.block(
                Look::Wood,
                [0.38, 0.25, 0.15],
                [e, 0.0, top - 0.25],
                [e + 0.04, 0.14 * n as f32, top - 0.03],
                0.003,
            );
        }
        q.block(
            Look::Wood,
            [0.38, 0.25, 0.15],
            [-0.8, 0.14 * n as f32 + 0.03, 0.0],
            [0.8, 0.14 * n as f32 + 0.36, top / 2.0],
            0.004,
        );
    }
    // bushes along the front, mulch under them
    for o in &st.outlines {
        let (a, z) = bounds(o);
        let y = a[1] as f32 - 0.09;
        let n = ((z[0] - a[0]) / 0.98) as usize;
        for k in 0..n {
            let x =
                a[0] as f32 + 0.5 + (z[0] - a[0] - 1.0) as f32 * k as f32 / (n.max(2) - 1) as f32;
            if clear.iter().any(|c| x > c.0 - 0.55 && x < c.1 + 0.55) {
                continue;
            }
            // another part of the house stands in front
            if st
                .outlines
                .iter()
                .any(|q| inside(q, [f64::from(x), f64::from(y) - 0.6]))
            {
                continue;
            }
            let c = pen.chance(
                (k as u32)
                    .wrapping_add(900)
                    .wrapping_add((x * 10.0) as i32 as u32),
            );
            let gz = ground.height(x, y - 0.6);
            let bed: Vec<Vec<Vec3>> = (0..=12)
                .map(|i| {
                    (0..=12)
                        .map(|j| {
                            let (u, v) = (i as f32 / 6.0 - 1.0, j as f32 / 6.0 - 1.0);
                            let (px, py) = (x + u * 0.60, y - 0.60 + v * 0.62);
                            let dome = 0.11 * (1.0 - (u * u + v * v) * 0.62)
                                + 0.035 * (fbm(Vec3::new(px, py, 0.0) * 9.0, 5, 3) - 0.5);
                            Vec3::new(px, py, ground.height(px, py) + dome - 0.02)
                        })
                        .collect()
                })
                .collect();
            pen.cloth(Look::Bed, [0.105, 0.060, 0.034], &bed, 0.05);
            let r = 0.40 + 0.13 * c;
            let mut q = pen.within(
                Vec3::new(x, y - 0.60, gz + 0.05),
                Quat::from_rotation_z(c * 6.0),
            );
            let green = if c > 0.7 {
                [0.115, 0.19, 0.045]
            } else {
                [0.050, 0.105, 0.035]
            };
            let _ = green;
            q.plant(
                PlantKind::Shrub,
                Vec3::ZERO,
                0.62 + 0.35 * c,
                2.0 * r,
                k as u32,
            );
            for j in 0..3u32 {
                let u = (j as f32 - 1.0) * 0.36 + 0.16 * q.chance(j + 700);
                let v = y - 1.02 - 0.12 * q.chance(j + 710);
                pen.plant(
                    PlantKind::Flowers,
                    Vec3::new(x + u, v, ground.height(x + u, v) + 0.03),
                    0.38,
                    0.35,
                    k as u32 * 8 + j,
                );
                q = pen.within(Vec3::ZERO, Quat::IDENTITY);
            }
        }
    }
    // turf last: it lies under every slab and is cut away under the house
    if let Some(p) = path {
        ground.slabs.push([p.0, 0.62, p.2, p.1]);
    }
    let sink = |x: f32, y: f32| -> f32 {
        let house = st.outlines.iter().any(|o| {
            if o.len() > 4 {
                let q = [f64::from(x), f64::from(y)];
                return inside(o, q) && edge(o, x, y) > 0.1;
            }
            let (a, z) = bounds(o);
            x > a[0] as f32 + 0.1
                && x < z[0] as f32 - 0.1
                && y > a[1] as f32 + 0.1
                && y < z[1] as f32 - 0.1
        });
        if house { 0.45 } else { 0.0 }
    };
    let raise = |x: f32, y: f32| -> f32 {
        // the lawn comes up to the edge of the drive and passes under it
        let mut add = 0.0f32;
        for d in &drive {
            let t = ((d.2 - y) / d.3).clamp(0.0, 1.0);
            let level = d.4 * (1.0 - t).powf(1.3) + 0.055 * t;
            let off = ((x - d.0).abs() - d.1).max(0.0);
            if y < d.2 + 0.3 {
                let k = (1.0 - off / 1.8).clamp(0.0, 1.0);
                let k = k * k * (3.0 - 2.0 * k);
                add = add.max(0.0) + k * (level - 0.055 - ground.height(x, y));
            }
        }
        add
    };
    lawn(
        &mut pen,
        &ground,
        [lo[0] as f32 - 55.0, hi[0] as f32 + 55.0],
        [street as f32, hi[1] as f32 + 50.0],
        &|x, y| sink(x, y) - raise(x, y),
    );
    // bare soil in the crawl space
    for (k, o) in st.outlines.iter().enumerate() {
        let (a, z) = bounds(o);
        let (w, d) = ((z[0] - a[0]) as f32, (z[1] - a[1]) as f32);
        let (n, r) = ((w / 0.15) as u32, (d / 0.15) as u32);
        let rows: Vec<Vec<Vec3>> = (0..=n)
            .map(|i| {
                (0..=r)
                    .map(|j| {
                        let x = a[0] as f32 + w * i as f32 / n as f32;
                        let y = a[1] as f32 + d * j as f32 / r as f32;
                        let clod = 0.09 * fbm(Vec3::new(x, y, k as f32) * 2.2, 71, 4);
                        Vec3::new(x, y, ground.natural(x, y) - 0.44 + clod)
                    })
                    .collect()
            })
            .collect();
        ground_sheet(&mut pen, &ground, &rows, 0.03);
    }
    if grass > 0.0 {
        let on_slab = |x: f32, y: f32| {
            sink(x, y) > 0.0
                || ground
                    .slabs
                    .iter()
                    .any(|s| (x - s[0]).abs() < s[1] - 0.01 && y > s[2] && y < s[3] + 1.6)
                || drive
                    .iter()
                    .any(|d| (x - d.0).abs() < d.1 - 0.01 && y < d.2)
        };
        let (x0, x1, y0, y1) = (
            lo[0] as f32 - 7.0,
            hi[0] as f32 + 9.0,
            street as f32,
            hi[1] as f32 + 4.0,
        );
        let n = ((x1 - x0) * (y1 - y0) * grass) as u32;
        for k in 0..n {
            let x = x0 + (x1 - x0) * pen.chance(k.wrapping_mul(3) + 5_000_000);
            let y = y0 + (y1 - y0) * pen.chance(k.wrapping_mul(3) + 5_000_001);
            let r = pen.chance(k.wrapping_mul(3) + 5_000_002);
            if on_slab(x, y) || fbm(Vec3::new(x * 2.1, y * 2.1, 4.0), 6, 2) + 0.35 * r < 0.38 {
                continue;
            }
            // tufts stand higher where the ground is damp
            let tall = 0.035 + 0.075 * fbm(Vec3::new(x * 0.8, y * 0.8, 0.0), 12, 3) * (0.5 + r);
            let a = r * 97.0;
            let dry = if (r * 53.0).fract() > 0.93 {
                [0.30, 0.26, 0.10]
            } else {
                [0.095, 0.190, 0.036]
            };
            let base = Vec3::new(x, y, ground.height(x, y) + raise(x, y) - 0.004);
            if k % 230 == 0 {
                // a leaf blown off the street tree, lying as it fell
                let c = [[0.36, 0.13, 0.025], [0.42, 0.26, 0.05], [0.24, 0.095, 0.03]]
                    [k as usize / 230 % 3];
                let d = Vec3::new(a.cos(), a.sin(), 0.35 * (r - 0.4));
                leaf(
                    &mut pen,
                    c,
                    base + Vec3::Z * 0.045,
                    d,
                    Vec3::Z,
                    0.075 + 0.05 * r,
                    0.055,
                );
            }
            let d = Vec3::new(a.cos() * 0.45, a.sin() * 0.45, 1.0);
            leaf(
                &mut pen,
                dry,
                base,
                d,
                Vec3::new(-a.sin(), a.cos(), 0.2),
                tall,
                0.0065,
            );
        }
    }
    // the street tree stands beyond the drive
    let side = if clear.first().is_some_and(|c| c.0 < 0.0) {
        lo[0] as f32 - 3.4
    } else {
        hi[0] as f32 + 3.4
    };
    let on = |x: f32, y: f32| Vec3::new(x, y, ground.height(x, y));
    pen.plant(
        PlantKind::StreetTree,
        on(side, street as f32 + 3.4),
        8.5,
        6.0,
        1,
    );
    pen.plant(
        PlantKind::GardenTree,
        on((lo[0] + hi[0]) as f32 / 2.0 + 5.0, hi[1] as f32 + 8.0),
        11.0,
        6.0,
        2,
    );
    pen.plant(
        PlantKind::GardenTree,
        on(lo[0] as f32 - 1.0, hi[1] as f32 + 7.0),
        10.0,
        6.0,
        3,
    );
    mailbox(&mut pen.within(
        Vec3::new(
            (lo[0] + hi[0]) as f32 / 2.0 + 4.0,
            street as f32 - 1.35,
            0.0,
        ),
        Quat::IDENTITY,
    ));
}

fn column(p: &mut Pen, at: [f32; 3], h: f32) {
    let r = 0.105;
    p.block(
        Look::Paint,
        WHITE,
        [at[0] - 0.155, at[1] - 0.155, at[2]],
        [at[0] + 0.155, at[1] + 0.155, at[2] + 0.06],
        0.004,
    );
    p.lathe(
        Look::Paint,
        WHITE,
        [at[0], at[1], at[2] + 0.06],
        &[
            [0.145, 0.0],
            [0.152, 0.018],
            [0.145, 0.036],
            [0.120, 0.044],
            [0.126, 0.062],
            [0.118, 0.074],
            [r, 0.095],
            [r, h * 0.33],
            [r * 0.84, h - 0.22],
            [r * 0.84, h - 0.21],
            [0.100, h - 0.20],
            [0.100, h - 0.185],
            [r * 0.86, h - 0.175],
            [0.112, h - 0.14],
            [0.135, h - 0.12],
        ],
        36,
    );
    p.block(
        Look::Paint,
        WHITE,
        [at[0] - 0.150, at[1] - 0.150, at[2] + h - 0.06],
        [at[0] + 0.150, at[1] + 0.150, at[2] + h],
        0.004,
    );
}

fn lantern(p: &mut Pen, c: Vec3) {
    let k = [0.03, 0.03, 0.032];
    let mut q = p.within(c, Quat::IDENTITY);
    q.block(
        Look::BlackMetal,
        k,
        [-0.055, -0.012, -0.10],
        [0.055, 0.0, 0.10],
        0.004,
    );
    q.bar(
        Look::BlackMetal,
        k,
        [0.0, 0.0, 0.05],
        [0.0, -0.10, 0.12],
        0.008,
        8,
    );
    for (x, y) in [
        (-0.055f32, -0.155f32),
        (0.055, -0.155),
        (-0.055, -0.045),
        (0.055, -0.045),
    ] {
        q.block(
            Look::BlackMetal,
            k,
            [x - 0.005, y - 0.005, -0.12],
            [x + 0.005, y + 0.005, 0.08],
            0.0,
        );
    }
    q.block(
        Look::BlackMetal,
        k,
        [-0.064, -0.164, -0.135],
        [0.064, -0.036, -0.12],
        0.003,
    );
    q.lathe(
        Look::BlackMetal,
        k,
        [0.0, -0.10, 0.08],
        &[[0.092, 0.0], [0.085, 0.012], [0.02, 0.07], [0.008, 0.09]],
        4,
    );
    q.lathe(
        Look::Glow,
        [1.0, 0.80, 0.50],
        [0.0, -0.10, -0.10],
        &[[0.015, 0.0], [0.028, 0.05], [0.018, 0.09], [0.0, 0.10]],
        14,
    );
}

/// Draws a plant without Flora.
pub fn simple_plant(m: &mut HouseMesh, s: &PlantSpot) {
    let mut p = Pen::new(m, s.at, s.yaw, s.owner, s.seed);
    match s.kind {
        PlantKind::StreetTree | PlantKind::GardenTree => tree(&mut p, s.height),
        PlantKind::Shrub => {
            let green = if p.chance(1) > 0.7 {
                [0.115, 0.19, 0.045]
            } else {
                [0.050, 0.105, 0.035]
            };
            bush(&mut p, s.width / 2.0, s.height, green, 1500);
        }
        PlantKind::Flowers => {}
        PlantKind::Potted => potted(&mut p, s.width, s.height),
    }
}

fn potted(p: &mut Pen, w: f32, h: f32) {
    let tall = h > 0.55;
    let green = [
        [0.055, 0.155, 0.040],
        [0.085, 0.20, 0.050],
        [0.045, 0.125, 0.055],
    ][(p.chance(2) * 2.99) as usize];
    let n = if tall { 9 } else { 16 };
    for k in 0..n {
        let a = k as f32 * 2.399 + p.chance(k + 10);
        let q = p.chance(k + 40);
        if tall {
            // broad leaves on arching stalks
            let reach = w * (0.30 + 0.40 * q);
            let high = h * (0.45 + 0.50 * p.chance(k + 80));
            let mut last = Vec3::new(a.cos() * 0.02, a.sin() * 0.02, 0.0);
            for i in 1..=6 {
                let t = i as f32 / 6.0;
                let o = Vec3::new(
                    a.cos() * reach * t.powf(1.6),
                    a.sin() * reach * t.powf(1.6),
                    high * (t * 1.25 - 0.25 * t * t),
                );
                p.bar(
                    Look::Leaf,
                    [0.10, 0.16, 0.05],
                    last.to_array(),
                    o.to_array(),
                    0.0065 * (1.15 - t * 0.5),
                    6,
                );
                if i >= 3 {
                    for s in [-1.0f32, 1.0] {
                        let d = Vec3::new((a + s * 0.95).cos(), (a + s * 0.95).sin(), 0.25);
                        leaf(p, green, o, d, Vec3::Z, 0.17 + 0.10 * q, 0.085);
                    }
                }
                last = o;
            }
            leaf(
                p,
                green,
                last,
                Vec3::new(a.cos(), a.sin(), 0.5),
                Vec3::Z,
                0.24,
                0.10,
            );
        } else {
            for i in 0..3 {
                let t = 0.5 + 0.22 * i as f32;
                let d = Vec3::new(a.cos(), a.sin(), 1.6 - 0.6 * i as f32);
                leaf(
                    p,
                    green,
                    Vec3::new(a.cos() * 0.02, a.sin() * 0.02, 0.0),
                    d,
                    Vec3::Z,
                    h * t * (0.8 + 0.4 * q),
                    0.05,
                );
            }
        }
    }
}

/// Clipped box: twigs that fork off stems inside the bush and carry pairs of small oval leaves,
/// young and pale at the tips, old and dark further in.
fn bush(p: &mut Pen, r: f32, h: f32, green: [f32; 3], twigs: u32) {
    let seed = p.chance(5).to_bits();
    let wood = [0.17, 0.135, 0.095];
    let heart = Vec3::new(0.0, 0.0, h * 0.40);
    // where the shears went, never quite round
    let skin = |d: Vec3| {
        let lump = 0.88 + 0.30 * fbm(d * 2.3 + Vec3::splat(4.0), seed, 3);
        Vec3::new(d.x * r, d.y * r, d.z * h * 0.58) * lump
    };
    for k in 0..9 {
        let a = k as f32 * 2.4 + p.chance(k + 60);
        let d = Vec3::new(a.cos(), a.sin(), 0.35 + 0.9 * p.chance(k + 70)).normalize();
        let to = heart + skin(d) * 0.62;
        p.bar(
            Look::Soil,
            wood,
            [a.cos() * 0.03, a.sin() * 0.03, -0.02],
            to.to_array(),
            0.007,
            6,
        );
    }
    // a small shaded middle, so that no daylight shows through; well behind the leaves
    p.cushion(
        Look::Fabric,
        green.map(|c| c * 0.10),
        [-r * 0.46, -r * 0.46, 0.05],
        [r * 0.46, r * 0.46, h * 0.62],
        0.9,
    );
    for k in 0..twigs {
        let c = |i: u32| hashed(seed, k, i);
        // every third twig ends deeper inside and closes the gaps
        let inner = k % 3 == 2;
        let z = 1.0 - 1.62 * (k as f32 + 0.5) / twigs as f32;
        let ring = (1.0 - z * z).max(0.0).sqrt();
        let a = k as f32 * 2.399_963;
        let d = (Vec3::new(ring * a.cos(), ring * a.sin(), z)
            + Vec3::new(c(1) - 0.5, c(2) - 0.5, c(3) - 0.5) * 0.12)
            .normalize_or(Vec3::Z);
        let end = heart + skin(d) * if inner { 0.80 } else { 0.95 + 0.09 * c(4) };
        if end.z < 0.04 {
            continue;
        }
        // twigs grow outwards and turn up to the light
        let way = (d + Vec3::new(c(5) - 0.5, c(6) - 0.5, 0.25 + 0.5 * c(7)) * 0.9).normalize();
        let long = 0.075 + 0.045 * c(8);
        let start = end - way * long;
        p.bar(
            Look::Soil,
            wood,
            start.to_array(),
            end.to_array(),
            0.0011,
            3,
        );
        let (u, v) = way.any_orthonormal_pair();
        let spin = c(9) * TAU;
        const PAIRS: u32 = 5;
        for i in 0..PAIRS {
            let t = (i as f32 + 1.0) / PAIRS as f32;
            let young = if inner { 0.0 } else { t * t };
            let tone = (0.55 + 0.55 * t) * if inner { 0.55 } else { 1.0 };
            let color = [
                green[0] * tone * (1.0 + 0.95 * young),
                green[1] * tone * (1.0 + 0.55 * young),
                green[2] * tone * (1.0 + 0.10 * young),
            ];
            // each pair stands across the one below it
            let turn = spin + i as f32 * PI * 0.5;
            for s in [0.0, PI] {
                let q = i * 2 + u32::from(s > 0.0) + 20;
                let out = u * (turn + s).cos() + v * (turn + s).sin();
                let dir = out + way * (0.55 + 0.6 * t + 0.4 * (c(q) - 0.5));
                let size = (0.030 + 0.012 * c(q + 20)) * (1.0 - 0.35 * young);
                oval(p, color, start + way * long * t, dir, way, size);
            }
        }
    }
}

/// Small rounded leaf, folded a little along its middle and bent back at the tip.
fn oval(p: &mut Pen, c: [f32; 3], base: Vec3, dir: Vec3, up: Vec3, len: f32) {
    let d = dir.normalize_or(Vec3::Z);
    let side = d.cross(up).normalize_or(Vec3::X);
    let n = side.cross(d);
    let piece = p.begin(Look::Leaf, c);
    let first = p.mesh.positions.len() as u32;
    // along, half width
    const EDGE: [[f32; 2]; 5] = [
        [0.0, 0.03],
        [0.26, 0.24],
        [0.56, 0.29],
        [0.84, 0.18],
        [1.0, 0.03],
    ];
    for [a, w] in EDGE {
        let mid = d * a * len - n * a * a * 0.16 * len;
        for s in [-1.0f32, 0.0, 1.0] {
            let q = mid + side * s * w * len + n * s.abs() * w * 0.30 * len;
            p.vertex(base + q, (n - side * s * 0.35).normalize(), q);
        }
    }
    for i in 0..EDGE.len() as u32 - 1 {
        for s in 0..2 {
            let v = first + i * 3 + s;
            p.quad(piece, [v, v + 3, v + 4, v + 1]);
        }
    }
}

/// Evenly spread chance in 0..1.
fn hashed(seed: u32, k: u32, i: u32) -> f32 {
    let mut h = seed ^ k.wrapping_mul(0x9e37_79b9) ^ i.wrapping_mul(0x85eb_ca6b);
    h = (h ^ (h >> 15)).wrapping_mul(0x2c1b_3c6d);
    h = (h ^ (h >> 12)).wrapping_mul(0x297a_2d39);
    ((h ^ (h >> 15)) >> 8) as f32 / (1u32 << 24) as f32
}

/// Broadleaf street tree: a trunk that forks, twigs, and leaves at the twig ends.
fn tree(p: &mut Pen, h: f32) {
    let bark = [0.15, 0.115, 0.085];
    let green = [0.075, 0.150, 0.040];
    // (start, direction, length, radius, level)
    let mut todo = vec![(
        Vec3::new(0.0, 0.0, -0.1),
        Vec3::new(0.03, 0.02, 1.0).normalize(),
        h * 0.27,
        h * 0.0165,
        0u32,
    )];
    let mut k = 0;
    while let Some((a, d, l, r, level)) = todo.pop() {
        k += 1;
        let bend = Vec3::new(p.chance(k * 5) - 0.5, p.chance(k * 5 + 1) - 0.5, 0.15) * 0.30;
        let mid = a + d * l * 0.5;
        let d2 = (d + bend).normalize();
        let b = mid + d2 * l * 0.5;
        let sides = [14, 10, 7, 5, 4][level.min(4) as usize];
        for (u, v, r0, r1) in [(a, mid, r, r * 0.86), (mid, b, r * 0.86, r * 0.70)] {
            let len = u.distance(v);
            let turn = Quat::from_rotation_arc(Vec3::Z, (v - u) / len);
            p.within(u, turn).lathe(
                Look::Soil,
                bark,
                [0.0; 3],
                &[[r0, 0.0], [r1, len + r1 * 0.4]],
                sides,
            );
        }
        if level >= 4 {
            for j in 0..26u32 {
                let q = p.chance(k * 40 + j);
                let c = a.lerp(b, 0.15 + 0.85 * p.chance(k * 40 + j + 1_000_000));
                let o = Vec3::new(
                    p.chance(k * 40 + j + 2_000_000) - 0.5,
                    p.chance(k * 40 + j + 3_000_000) - 0.5,
                    p.chance(k * 40 + j + 4_000_000) - 0.6,
                );
                leaf(
                    p,
                    green,
                    c + o * 0.34,
                    d2 * 0.4 + o * 2.0,
                    Vec3::Z + o,
                    0.125 + 0.06 * q,
                    0.085,
                );
            }
            continue;
        }
        let n = if level == 0 { 5 } else { 4 };
        for j in 0..n {
            let spin = TAU * (j as f32 / n as f32) + 2.0 * p.chance(k * 9 + j);
            let open = if j == 0 {
                0.18
            } else {
                0.52 + 0.38 * p.chance(k * 9 + j + 77)
            };
            let side = d2.any_orthonormal_vector();
            let s = Quat::from_axis_angle(d2, spin) * side;
            let mut e = (d2 * open.cos() + s * open.sin()).normalize();
            e.z += 0.10;
            todo.push((
                b - d2 * l * 0.10 * j as f32,
                e.normalize(),
                l * (0.64 + 0.18 * p.chance(k * 9 + j + 300)),
                r * if j == 0 { 0.68 } else { 0.46 },
                level + 1,
            ));
        }
    }
}

fn mailbox(p: &mut Pen) {
    p.block(
        Look::Wood,
        [0.40, 0.29, 0.19],
        [-0.05, -0.05, -0.3],
        [0.05, 0.05, 1.02],
        0.004,
    );
    p.block(
        Look::BlackMetal,
        [0.03; 3],
        [-0.085, -0.25, 1.02],
        [0.085, 0.25, 1.15],
        0.004,
    );
    p.bar(
        Look::BlackMetal,
        [0.03; 3],
        [0.0, -0.25, 1.15],
        [0.0, 0.25, 1.15],
        0.085,
        24,
    );
    p.block(
        Look::Paint,
        [0.42, 0.03, 0.02],
        [0.088, -0.05, 1.10],
        [0.092, -0.02, 1.30],
        0.0,
    );
}

#[cfg(test)]
mod tests {
    use super::pavement_flag_keys;

    #[test]
    fn pavement_flag_keys_wrap_across_negative_zero_boundary() {
        assert_eq!(pavement_flag_keys(-0.2), [u32::MAX - 1, u32::MAX, 0]);
        assert_eq!(pavement_flag_keys(-0.1), [u32::MAX, 0, 1]);
        assert_eq!(pavement_flag_keys(0.0), [0, 1, 2]);
    }
}
