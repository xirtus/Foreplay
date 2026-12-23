// SPDX-License-Identifier: MPL-2.0
//! The other end of the film: a wrecking ball brings the main house down. Reads what the example
//! `townhouse_smash` of `foreplay-hometown` worked out, and adds the ball on its cable, crumbs,
//! shards, barriers and the dust.

use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use bevy_math::{DVec2, DVec3, Mat3, Quat, Vec3};
use foreplay_polyamour::building_trim::{lathe, soft_box, tube};
use foreplay_tessera_scatter::{ScatterInstance, ScatterPrototype};

use crate::dust::{self, Air, Load, Puff};
use crate::house::{Scene, mat};
use crate::render::{Haze, Renderer, Res};
use crate::stage::{earth_height, lie, own};
use crate::timeline::{hide, ramp};

pub const PLASTER: u32 = 30;
pub const BOARD: u32 = 31;
pub const RUBBLE: u32 = 32;
pub const STEEL: u32 = 33;
pub const WALL: u32 = 34;
pub const STRIPES: u32 = 35;

/// Film seconds of the street before the cut.
pub const BEFORE: f32 = 1.25;
/// Film time of the build film at which this film starts.
pub const FROM: f32 = 13.25;
/// Pictures a second.
const FPS: f32 = 24.0;

type Place = [f32; 12];

/// Something small that flies and comes to rest.
struct Crumb {
    start: f32,
    at: Vec3,
    v: Vec3,
    spin: Vec3,
    /// When it lands, where it lies in the end, and the hop in between.
    lands: f32,
    hop: Vec3,
    rests: f32,
    size: Vec3,
    home: ScatterInstance,
}

pub struct Smash {
    dir: PathBuf,
    pieces: File,
    inside: File,
    own: usize,
    parts: usize,
    frames: usize,
    fps: f32,
    pub length: f32,
    /// Hook and ball for each picture of the physics.
    swing: Vec<[Vec3; 2]>,
    /// Seconds at which the ball goes through the front.
    pub hits: Vec<f32>,
    events: Vec<[f32; 10]>,
    crumbs: Vec<Crumb>,
    within: Vec<ScatterInstance>,
    ball: ScatterInstance,
    cable: ScatterInstance,
    link: ScatterInstance,
    plots: Vec<(f32, f32)>,
    volume: Vec<f32>,
    size: Vec<Vec3>,
    middle: Vec<Vec3>,
    glass: Vec<bool>,
    /// Blocks that only fill the house, gone with the first blow.
    core: Vec<usize>,
    lift: f32,
    /// Pieces that the physics left asleep in the air, and since when: they fall from there.
    asleep: Vec<(usize, f32)>,
    /// Fixed things that only this film has.
    pub props: Vec<ScatterInstance>,
}

fn row(p: Vec3, axes: Mat3, proto: u32, seed: u32) -> ScatterInstance {
    let (a, b, c) = (axes.x_axis, axes.y_axis, axes.z_axis);
    ScatterInstance { m: [[a.x, b.x, c.x, p.x], [a.y, b.y, c.y, p.y], [a.z, b.z, c.z, p.z]], proto, seed, a: 0.0, sat: 0.0 }
}
fn at(m: &Place, p: Vec3) -> Vec3 {
    let r = |k: usize| m[k] * p.x + m[k + 1] * p.y + m[k + 2] * p.z + m[k + 3];
    Vec3::new(r(0), r(4), r(8))
}
fn away(m: &Place) -> bool {
    m[..3].iter().chain(&m[4..7]).chain(&m[8..11]).all(|x| *x == 0.0)
}

/// What a crumb or a puff comes to lie on.
fn floor(x: f32, z: f32, plots: &[(f32, f32)]) -> f32 {
    if (4.49..10.55).contains(&z) {
        return lie(x) - 0.14 + 0.05 * (1.0 - ((z - 7.5) / 3.1).powi(2));
    }
    if (1.63..4.49).contains(&z) {
        return lie(x);
    }
    earth_height(x, z, plots)
}

/// The place that something which flies too far gets instead.
fn short_of(p: Vec3, plots: &[(f32, f32)]) -> Vec3 {
    let short = |x: f32, from: f32, room: f32| if x > from { from + room * (1.0 - (-(x - from) / room).exp()) } else { x };
    let mut q = Vec3::new(-short(-short(p.x, 9.0, 4.5), 2.0, 5.5), p.y, short(p.z, 6.0, 4.4));
    if q != p && p.z > 1.7 {
        q.y += floor(q.x, q.z, plots) - floor(p.x, p.z, plots);
    }
    q
}

impl Smash {
    #[allow(clippy::too_many_lines)]
    pub fn load(dir: &Path, s: &mut Scene, own_count: usize, plots: &[(f32, f32)]) -> Res<Self> {
        let note: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("smash.json"))?)?;
        let num = |k: &str| note[k].as_f64().ok_or_else(|| format!("smash.json: no {k}"));
        let (frames, fps, count, parts) = (num("frames")? as usize, num("fps")? as f32, num("pieces")? as usize, num("inside")? as usize);
        if count != own_count {
            return Err(format!("the smash was worked out for a house of {count} pieces, this one has {own_count}: run townhouse_smash again").into());
        }
        let v3 = |v: &serde_json::Value| Vec3::from_array([0, 1, 2].map(|k| v[k].as_f64().unwrap_or(0.0) as f32));
        let lift = lie((plots[0].0 + plots[0].1) * 0.5);
        let up = Vec3::Y * lift;
        let swing: Vec<[Vec3; 2]> = note["hook_and_ball"].as_array().ok_or("smash.json: no hook_and_ball")?.iter().map(|p| [v3(&p[0]) + up, v3(&p[1]) + up]).collect();
        let radius = num("ball_radius")? as f32;
        let hits = (1..swing.len()).filter(|&k| swing[k - 1][1].z - radius > 0.1 && swing[k][1].z - radius <= 0.1 && swing[k][1].y < 12.0).map(|k| k as f32 / fps).collect();
        let mut events: Vec<[f32; 10]> = std::fs::read(dir.join("events.bin"))?
            .chunks_exact(40)
            .map(|c| std::array::from_fn(|k| f32::from_le_bytes([c[4 * k], c[4 * k + 1], c[4 * k + 2], c[4 * k + 3]]) + if k == 3 { lift } else { 0.0 }))
            .collect();

        for e in &mut events {
            [e[2], e[3], e[4]] = short_of(Vec3::new(e[2], e[3], e[4]), plots).to_array();
        }

        // ---- shapes ----
        let cube = |s: &mut Scene, m: u32| s.proto(&soft_box(DVec3::splat(-0.5), DVec3::splat(0.5), 0.0001), m);
        let sorts = [PLASTER, BOARD, RUBBLE, STEEL, WALL].map(|m| (m, cube(s, m)));
        let of = |m: u32| sorts.iter().find(|x| x.0 == m).map_or(0, |x| x.1);
        let mut within = Vec::with_capacity(parts);
        let (mut volume, mut size, mut middle, mut glass) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for i in &s.instances[..own_count] {
            let p = &s.protos[i.proto as usize];
            let (lo, hi) = p.lods[0].vertices.iter().fold((Vec3::MAX, Vec3::MIN), |(l, h), v| (l.min(v.pos.into()), h.max(v.pos.into())));
            let scale = Vec3::from_array([0, 1, 2].map(|c| Vec3::new(i.m[0][c], i.m[1][c], i.m[2][c]).length()));
            let e = ((hi - lo) * scale).max(Vec3::splat(0.01));
            // window frames are mostly holes
            let share = if matches!(p.material, mat::JOINERY | mat::IRON) { 0.25 } else { 1.0 };
            volume.push(if p.material == mat::DARK { 0.0 } else { e.x * e.y * e.z * share });
            size.push(hi - lo);
            middle.push((lo + hi) * 0.5);
            glass.push(p.material == mat::GLASS);
        }
        for (k, p) in note["inside_parts"].as_array().ok_or("smash.json: no inside_parts")?.iter().enumerate() {
            let e = v3(&p["size"]);
            let paint = p["paint"].as_array().map(|_| v3(&p["paint"]));
            let (stuff, kind) = (p["material"].as_str().unwrap_or(""), p["kind"].as_str().unwrap_or(""));
            let (m, base) = match stuff {
                "Brick" => (WALL, Vec3::new(0.16, 0.07, 0.052)),
                "Drywall" | "CeilingTile" => (PLASTER, Vec3::splat(0.6)),
                "Concrete" | "Tile" | "Ceramic" => (RUBBLE, Vec3::new(0.36, 0.34, 0.30)),
                "Timber" => (BOARD, Vec3::new(0.225, 0.155, 0.095)),
                "Oak" | "Osb" | "Laminate" => (BOARD, Vec3::new(0.205, 0.140, 0.085)),
                "Copper" | "Steel" | "Pipe" | "PaintedMetal" => (STEEL, Vec3::new(0.06, 0.055, 0.05)),
                _ => (PLASTER, Vec3::new(0.4, 0.38, 0.34)),
            };
            // walls of each room get their paper: strong old colours
            let colour = match (kind, paint) {
                ("Drywall", Some(c)) => {
                    let room = own((c.x * 977.0) as u32 ^ (c.y * 3301.0) as u32);
                    let papers = [Vec3::new(0.10, 0.20, 0.17), Vec3::new(0.42, 0.33, 0.17), Vec3::new(0.12, 0.19, 0.31), Vec3::new(0.38, 0.14, 0.12)];
                    papers[(room * 3.99) as usize]
                }
                (_, Some(c)) => (c * 0.72).min(Vec3::splat(0.8)),
                _ => base,
            };
            let c = (colour.clamp(Vec3::ZERO, Vec3::ONE) * 255.0).round();
            let pack = |x: f32| ((x * 500.0).round() as u32).min(1023);
            // size in 2 mm steps, colour, and whether it has paper on it
            within.push(ScatterInstance {
                m: [[0.0; 4]; 3],
                proto: of(m),
                seed: pack(e.x) | pack(e.y) << 10 | pack(e.z) << 20,
                a: c.x * 65536.0 + c.y * 256.0 + c.z,
                sat: if kind == "Drywall" && paint.is_some() { 1.0 } else { own(k as u32 * 31 + 5) * 0.9 },
            });
            let share = if kind == "Item" || kind == "Wire" { 0.3 } else { 1.0 };
            volume.push(e.x * e.y * e.z * share);
            size.push(Vec3::ONE);
            middle.push(Vec3::ZERO);
            glass.push(stuff == "Glass");
        }

        let core = note["whole"].as_array().into_iter().flatten().filter_map(|k| k.as_u64()).map(|k| k as usize).filter(|&k| k < own_count && s.protos[s.instances[k].proto as usize].material != mat::PAVING).collect();

        // ball with its neck and shackle, cable and chain
        let r = f64::from(radius);
        let mut profile = vec![DVec2::new(0.0, -r)];
        profile.extend((1..=30).map(|k| {
            let a = -1.5708 + 2.9 * f64::from(k) / 30.0;
            DVec2::new(r * a.cos(), r * a.sin())
        }));
        profile.extend([DVec2::new(0.19, r * 0.985), DVec2::new(0.19, r + 0.10), DVec2::new(0.15, r + 0.14), DVec2::new(0.0, r + 0.14)]);
        let ball = s.proto(&lathe(&profile, DVec3::ZERO, 48), STEEL);
        let shackle: Vec<DVec3> = (0..=16)
            .map(|k| {
                let a = std::f64::consts::PI * f64::from(k) / 16.0;
                DVec3::new(0.105 * a.cos(), r + 0.12 + if (1..16).contains(&k) { 0.10 + 0.13 * a.sin() } else { 0.0 }, 0.0)
            })
            .collect();
        let shackle = s.proto(&tube(&shackle, 0.032, 10), STEEL);
        let ring: Vec<DVec3> = (0..=24)
            .map(|k| {
                let a = std::f64::consts::TAU * f64::from(k) / 24.0;
                DVec3::new(0.062 * a.cos(), 0.075 * a.sin() + 0.055 * a.sin().signum() * f64::from(a.sin().abs() > 0.01), 0.0)
            })
            .collect();
        let link = s.proto(&tube(&ring, 0.021, 8), STEEL);
        let cable = s.proto(&tube(&[DVec3::ZERO, DVec3::Y], 0.030, 10), STEEL);
        let bare = |proto: u32| ScatterInstance { proto, seed: 0, a: -1.0, sat: 0.5, ..Default::default() };

        // ---- barriers across the street, on both sides ----
        let mut props = Vec::new();
        let board = s.proto(&soft_box(DVec3::new(-0.95, -0.11, -0.014), DVec3::new(0.95, 0.11, 0.014), 0.004), STRIPES);
        let leg = s.proto(&soft_box(DVec3::new(-0.022, 0.0, -0.022), DVec3::new(0.022, 1.08, 0.022), 0.004), STEEL);
        let foot = s.proto(&soft_box(DVec3::new(-0.03, 0.0, -0.32), DVec3::new(0.03, 0.045, 0.32), 0.006), STEEL);
        for (k, (x, z)) in [(15.4, 2.6), (15.55, 4.75), (15.3, 6.85), (15.5, 8.95), (-13.6, 2.7), (-13.4, 4.9), (-13.6, 7.0)].into_iter().enumerate() {
            let turn = Mat3::from_rotation_y(std::f32::consts::FRAC_PI_2 + (own(k as u32 + 60) - 0.5) * 0.16);
            let base = Vec3::new(x, floor(x, z, plots), z);
            for y in [0.93, 0.52] {
                props.push(row(base + Vec3::Y * y + turn * Vec3::Z * 0.03, turn, board, k as u32));
            }
            for e in [-0.8, 0.8] {
                let p = base + turn * Vec3::X * e;
                let p = Vec3::new(p.x, floor(p.x, p.z, plots), p.z);
                for q in [leg, foot] {
                    props.push(ScatterInstance { a: -1.0, sat: 0.2, ..row(p, turn, q, 1) });
                }
            }
        }
        props.push(ScatterInstance { proto: shackle, ..bare(shackle) });

        // ---- crumbs of brick and mortar, shards of glass ----
        let chip = |s: &mut Scene, k: u32, m: u32| {
            let mut b = soft_box(DVec3::new(-0.5, -0.5, -0.5), DVec3::new(0.5, 0.5, 0.5), 0.12);
            for v in &mut b.vertices {
                for a in 0..3 {
                    let q = (v.pos[0] * 3.0 + 9.0) as u32 * 7 + (v.pos[1] * 3.0 + 9.0) as u32 * 31 + (v.pos[2] * 3.0 + 9.0) as u32 * 101;
                    v.pos[a] *= 0.65 + 0.7 * own(q + k * 977 + a as u32);
                }
            }
            s.proto(&b, m)
        };
        let chips = [0, 1, 2].map(|k| chip(s, k, mat::BRICK));
        let lime = [3, 4].map(|k| chip(s, k, mat::STONE));
        let shard = {
            let mut m = foreplay_polyamour::building_trim::plate(&[DVec2::new(-0.5, -0.4), DVec2::new(0.45, -0.5), DVec2::new(0.1, 0.5)], -0.5, 0.5, 0.0);
            m.vertices.iter_mut().for_each(|v| v.uv = [0.0; 2]);
            s.proto(&m, mat::GLASS)
        };
        let mut crumbs = Vec::new();
        let mut n = 0u32;
        let wanted = |e: &[f32; 10]| match (e[1] as u32, e[9] as u32) {
            (1, _) => 6,
            (2, _) | (0, 1) => 2,
            (0 | 3, 2) | (3, 1) => 1,
            _ => 0,
        };
        // a fair share from the whole fall
        let share = 14_000.0 / events.iter().map(wanted).sum::<u32>().max(1) as f32;
        for (j, e) in events.iter().enumerate() {
            let [t, kind, x, y, z, vx, vy, vz, _, stuff] = *e;
            let (at, v) = (Vec3::new(x, y, z), Vec3::new(vx, vy, vz));
            let count = if kind == 1.0 || own(j as u32 ^ 0x5a5a) < share { wanted(e) } else { 0 };
            for _ in 0..count {
                n += 1;
                let r = |k: u32| own(n * 13 + k + 70_000);
                let ball = Vec3::new(r(0), r(1), r(2)) * 2.0 - 1.0;
                let glass = kind == 1.0;
                let from = at + ball * if glass { 0.28 } else { 0.10 };
                // what flies out of the front flies towards the street
                let out = if z > -0.8 { Vec3::Z * 1.6 * r(6) } else { Vec3::ZERO };
                let v = v * 0.7 + (Vec3::new(r(3), r(4), r(5)) * 2.0 - 1.0) * Vec3::new(2.0, 1.8, 1.6) + out;
                // falls until it meets the ground
                let (mut p, mut u, mut lands) = (from, v, 0.0f32);
                let step = 1.0 / 60.0;
                while p.y > floor(p.x, p.z, plots) && lands < 4.0 {
                    u.y -= 9.81 * step;
                    p += u * step;
                    lands += step;
                }
                let hop = Vec3::new(v.x * 0.25, 1.1 * r(7), v.z.abs() * 0.25);
                if p.x > 14.0 || p.x < -9.0 || p.z > 11.8 {
                    continue;
                }
                let rests = lands + 2.0 * hop.y / 9.81;
                let size = if glass {
                    Vec3::new(0.04 + 0.13 * r(8) * r(9), 0.05 + 0.12 * r(9), 0.004)
                } else {
                    Vec3::new(1.0, 0.75, 0.85) * (0.010 + 0.045 * r(8) * r(8) * r(9))
                };
                let proto = if glass { shard } else if stuff == 1.0 { chips[(r(10) * 2.99) as usize] } else { lime[(r(10) * 1.99) as usize] };
                crumbs.push(Crumb {
                    start: t,
                    at: from,
                    v,
                    spin: ball * 14.0,
                    lands,
                    hop,
                    rests,
                    size,
                    home: ScatterInstance { m: [[0.0; 4]; 3], proto, seed: (r(11) * 4e9) as u32, a: 0.0, sat: if glass { 0.7 } else { 0.0 } },
                });
            }
        }
        println!("smash: {frames} pictures of {fps} a second, {parts} parts inside, {} events, {} crumbs", events.len(), crumbs.len());
        let mut o = Self {
            dir: dir.to_owned(),
            pieces: File::open(dir.join("pieces.bin"))?,
            inside: File::open(dir.join("inside.bin"))?,
            own: own_count,
            parts,
            frames,
            fps,
            length: frames as f32 / fps,
            swing,
            hits,
            events,
            crumbs,
            within,
            ball: bare(ball),
            cable: bare(cable),
            link: bare(link),
            plots: plots.to_vec(),
            volume,
            size,
            middle,
            glass,
            core,
            lift,
            asleep: Vec::new(),
            props,
        };
        o.asleep = o.sleepers()?;
        println!("{} pieces hang asleep in the air at the end and are let go", o.asleep.len());
        Ok(o)
    }

    fn sleepers(&self) -> Res<Vec<(usize, f32)>> {
        let last = self.places((self.frames - 1) as f32 / self.fps)?;
        let first = self.places(0.0)?;
        let apart = |a: &Place, b: &Place| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        // the physics now and then forgets a few loose bricks in the air; the heap is left alone
        let cell = |k: usize| (at(&last[k], self.middle[k]) / 0.9).floor().as_ivec3();
        let mut crowd = std::collections::HashMap::<_, usize>::new();
        for k in (0..last.len()).filter(|&k| !away(&last[k])) {
            *crowd.entry(cell(k)).or_default() += 1;
        }
        let alone = |k: usize| {
            let c = cell(k);
            (0..27).map(|n| crowd.get(&(c + bevy_math::IVec3::new(n % 3 - 1, n / 3 % 3 - 1, n / 9 - 1))).copied().unwrap_or(0)).sum::<usize>() < 25
        };
        let mut open: Vec<usize> = (0..last.len()).filter(|&k| !away(&last[k]) && at(&last[k], self.middle[k]).y > 0.6 && apart(&last[k], &first[k]) > 0.3 && (alone(k) || at(&last[k], self.middle[k]).y > 5.2)).collect();
        let creeps: Vec<bool> = (0..last.len()).map(alone).collect();
        let mut out = Vec::new();
        for f in (0..self.frames - 1).rev() {
            let now = self.places(f as f32 / self.fps)?;
            open.retain(|&k| {
                // they creep a little
                let same = at(&now[k], self.middle[k]).distance(at(&last[k], self.middle[k])) < if creeps[k] { 0.05 + 0.4 * (self.length - f as f32 / self.fps) } else { 0.10 };
                let since = (f + 1) as f32 / self.fps;
                if !same && self.length - since > 0.35 {
                    out.push((k, since));
                }
                same
            });
            if open.is_empty() {
                break;
            }
        }
        Ok(out)
    }

    /// Second of the smash at film second `t`: half speed around the first blow.
    pub fn when(&self, t: f32) -> f32 {
        let t = t - BEFORE;
        let hit = self.hits.first().copied().unwrap_or(1.0);
        // where it slows down, for how long, and how slow
        let (a, long, slow) = (hit - 0.10, 0.95, 0.5);
        let ease = |x: f32| {
            // time won while the pace goes from 1 to `slow` and back, each in 0.15 s
            let r = 0.15f32;
            let x = x.clamp(0.0, long);
            let down = x.min(r);
            let hold = (x - r).clamp(0.0, long - 2.0 * r);
            let up = (x - (long - r)).max(0.0);
            (1.0 - slow) * (down * down / (2.0 * r) + hold + up - up * up / (2.0 * r))
        };
        (t - ease(t - a)).clamp(0.0, self.length - 1.001 / self.fps)
    }

    fn read(&self, f: &File, n: usize, k: usize) -> Res<Vec<Place>> {
        let mut b = vec![0u8; n * 48];
        f.read_exact_at(&mut b, (k * n * 48) as u64)?;
        let mut v = vec![[0.0f32; 12]; n];
        bytemuck::cast_slice_mut::<_, u8>(&mut v).copy_from_slice(&b);
        v.iter_mut().filter(|m| !away(m)).for_each(|m| m[7] += self.lift);
        Ok(v)
    }

    /// Every piece and every part inside at second `t`.
    fn places(&self, t: f32) -> Res<Vec<Place>> {
        let f = (t * self.fps).clamp(0.0, self.frames as f32 - 1.0);
        let k = f as usize;
        let u = f - k as f32;
        let all = |k: usize| -> Res<Vec<Place>> {
            let mut v = self.read(&self.pieces, self.own, k)?;
            v.extend(self.read(&self.inside, self.parts, k)?);
            Ok(v)
        };
        let mut a = all(k)?;
        if u > 1e-3 && k + 1 < self.frames {
            for (a, b) in a.iter_mut().zip(all(k + 1)?).filter(|(a, b)| !away(a) && !away(b)) {
                for (x, y) in a.iter_mut().zip(b) {
                    *x += (y - *x) * u;
                }
            }
        }
        for &(k, since) in self.asleep.iter().filter(|s| t > s.1) {
            let p = at(&a[k], self.middle[k]);
            a[k][7] -= (4.905 * (t - since).powi(2)).min(p.y - floor(p.x, p.z, &self.plots) - 0.05).max(0.0);
        }
        // the street is closed off: what would fly to the people or into the camera drops short of them
        for (k, m) in a.iter_mut().enumerate().filter(|(_, m)| !away(m)) {
            let p = at(m, self.middle[k]);
            let d = short_of(p, &self.plots) - p;
            (0..3).for_each(|r| m[4 * r + 3] += d[r]);
        }
        Ok(a)
    }

    /// How many instances [`Self::draw`] adds after the pieces of the house.
    pub fn extra(&self) -> Vec<ScatterInstance> {
        let mut v = self.within.clone();
        v.extend(self.crumbs.iter().map(|c| c.home));
        v.extend([self.ball, self.cable]);
        v.extend([self.link; 9]);
        v.extend(&self.props);
        v
    }

    /// Places the pieces of the house in `house`, and in `extra` what else there is.
    pub fn draw(&self, t: f32, house: &mut [ScatterInstance], extra: &mut Vec<ScatterInstance>) -> Res<()> {
        let places = self.places(t)?;
        let still = self.places(0.0)?;
        let grid = |m: &Place| [0, 1, 2].map(|r| [m[4 * r], m[4 * r + 1], m[4 * r + 2], m[4 * r + 3]]);
        for (k, (o, m)) in house.iter_mut().zip(&places).enumerate() {
            o.m = grid(m);
            if away(m) {
                hide(o);
            }
            if self.glass[k] {
                // a pane out of its place shows what is behind it
                let gone = at(m, self.middle[k]).distance(at(&still[k], self.middle[k]));
                o.sat = (gone * 12.0).min(0.75);
            }
        }
        if self.hits.first().is_some_and(|h| t > *h - 0.03) {
            self.core.iter().for_each(|&k| hide(&mut house[k]));
        }
        extra.clear();
        extra.extend(self.within.iter().zip(&places[self.own..]).zip(&self.glass[self.own..]).map(|((i, m), glass)| {
            let mut o = ScatterInstance { m: grid(m), ..*i };
            if *glass || away(m) {
                hide(&mut o);
            }
            o
        }));
        extra.extend(self.crumbs.iter().map(|c| {
            let u = t - c.start;
            let mut o = c.home;
            if u < 0.0 {
                hide(&mut o);
                return o;
            }
            let fall = u.min(c.lands);
            let mut p = c.at + c.v * fall - Vec3::Y * (4.905 * fall * fall);
            let mut turn = u;
            if u >= c.lands {
                let w = (u - c.lands).min(c.rests - c.lands);
                p += c.hop * w;
                p.y = floor(p.x, p.z, &self.plots) + (c.hop.y * w - 4.905 * w * w).max(0.0) + c.size.y * 0.35;
                turn = c.lands + w;
            }
            let mut q = Quat::from_scaled_axis(c.spin * turn);
            if u >= c.rests && c.home.sat > 0.0 {
                // shards end flat
                q = Quat::from_rotation_y(c.spin.y) * Quat::from_rotation_x(1.5);
            }
            let a = Mat3::from_quat(q) * Mat3::from_diagonal(c.size);
            o.m = row(p, a, 0, 0).m;
            o
        }));
        let f = (t * self.fps).clamp(0.0, self.frames as f32 - 1.001);
        let (k, u) = (f as usize, f.fract());
        let [hook, ball] = [0, 1].map(|i| self.swing[k][i].lerp(self.swing[k + 1][i], u));
        let turn = Mat3::from_quat(Quat::from_rotation_arc(Vec3::Y, (hook - ball).normalize_or(Vec3::Y)));
        let way = turn * Vec3::Y;
        let put = |i: &ScatterInstance, p: Vec3, a: Mat3| ScatterInstance { m: row(p, a, 0, 0).m, ..*i };
        extra.push(put(&self.ball, ball, turn));
        let first = ball + way * 1.10;
        let chain = first + way * (0.215 * 9.0 - 0.05);
        let long = hook.distance(chain);
        extra.push(put(&self.cable, chain, turn * Mat3::from_diagonal(Vec3::new(1.0, long, 1.0))));
        for n in 0..9 {
            let a = turn * Mat3::from_rotation_y(if n % 2 == 0 { 1.5708 } else { 0.0 });
            extra.push(put(&self.link, first + way * (0.215 * n as f32), a));
        }
        extra.extend(&self.props);
        if let Some(l) = extra.last_mut() {
            *l = put(&self.props[self.props.len() - 1], ball, turn);
        }
        Ok(())
    }

    /// How hard the ground shakes at second `t`.
    pub fn shake(&self, t: f32) -> f32 {
        self.hits.iter().map(|h| if t > *h { (-(t - h) * 5.0).exp() } else { 0.0 }).sum()
    }

    /// Works the dust out for every picture and keeps it in files, unless that is done.
    pub fn blow(&self, pictures: usize, sun: Vec3) -> Res<()> {
        let dir = self.dir.join("dust");
        if dir.join(format!("d{:04}.bin", pictures.max(1) - 1)).exists() {
            return Ok(());
        }
        std::fs::create_dir_all(&dir)?;
        let clock = std::time::Instant::now();
        let plots = &self.plots;
        let mut air = Air::new(|p| {
            let next_door = plots[1..].iter().any(|&(a, b)| p.x > a && p.x < b) && p.z < 0.0 && p.z > -8.0 && p.y < 12.5;
            next_door || p.y < floor(p.x, p.z, plots)
        });
        let mut load = Load::new();
        let mut seen = 0usize;
        let mut last = 0.0f32;
        let mut before = self.places(0.0)?;
        let first = (BEFORE * FPS).ceil() as usize;
        for f in first..pictures {
            let now = self.when(f as f32 / FPS);
            let steps = ((now - last) / 0.045).ceil().max(1.0) as usize;
            let span = now - last;
            if span > 0.0 {
                let places = self.places(now)?;
                load.clear();
                let mut puffs = Vec::new();
                for (k, (a, b)) in before.iter().zip(&places).enumerate() {
                    if away(b) || away(a) {
                        continue;
                    }
                    let (lo, e) = (self.middle[k] - self.size[k] * 0.5, self.size[k]);
                    // long parts reach into several cells
                    let n = [0, 1, 2].map(|c| ((Vec3::new(b[c], b[4 + c], b[8 + c]).length() * e[c] / dust::H).ceil().clamp(1.0, 12.0)) as usize);
                    let share = self.volume[k] / (n[0] * n[1] * n[2]) as f32;
                    for x in 0..n[0] {
                        for y in 0..n[1] {
                            for z in 0..n[2] {
                                let q = lo + e * Vec3::new((x as f32 + 0.5) / n[0] as f32, (y as f32 + 0.5) / n[1] as f32, (z as f32 + 0.5) / n[2] as f32);
                                let (p, o) = (at(b, q), at(a, q));
                                load.add(p, share, (p - o) / span);
                            }
                        }
                    }
                    let mid = at(b, self.middle[k]);
                    let v = (mid - at(a, self.middle[k])) / span;
                    // what falls sheds dust on its way
                    if v.length_squared() > 4.0 && own(k as u32 ^ (f as u32) << 16) < 0.12 && !self.glass[k] {
                        let much = (self.volume[k] * 40.0).min(0.35) * v.length() * 0.10 * span * 24.0;
                        puffs.push(Puff { at: mid, v: v * 0.6, radius: 0.35, much, red: if k < self.own { 0.55 } else { 0.1 } });
                    }
                }
                while seen < self.events.len() && self.events[seen][0] <= now {
                    let [_, kind, x, y, z, vx, vy, vz, much, stuff] = self.events[seen];
                    seen += 1;
                    let red = if stuff == 1.0 { 0.75 } else if stuff == 3.0 { 0.25 } else { 0.0 };
                    let much = match kind as u32 {
                        0 if stuff == 1.0 || stuff == 2.0 => 0.055 + (much * 0.7).min(0.18),
                        2 => 0.55,
                        3 if stuff != 4.0 => 0.02 + (much / 60_000.0).min(1.0) * 0.75,
                        _ => 0.0,
                    };
                    if much > 0.0 {
                        let r = |k: u32| own(seen as u32 * 7 + k) * 2.0 - 1.0;
                        let v = Vec3::new(vx, vy, vz) * 0.5 + Vec3::new(r(1), r(2).abs() * 0.6, r(3)) * 2.2;
                        puffs.push(Puff { at: Vec3::new(x, y, z), v, radius: 0.35, much, red });
                    }
                }
                let part = 1.0 / steps as f32;
                // when the air is full, more rubble adds little
                let there = air.dust.iter().sum::<f32>() * dust::H.powi(3);
                let part = part * (1.15 - there / 2600.0).clamp(0.10, 1.0);
                puffs.iter_mut().for_each(|p| p.much *= part);
                for _ in 0..steps {
                    air.step(span / steps as f32, &load, &puffs, Vec3::new(2.0, 0.0, 0.5));
                }
                before = places;
                last = now;
            }
            let (mut bytes, second) = air.volumes(sun);
            bytes.extend(second.to_le_bytes());
            std::fs::write(dir.join(format!("d{f:04}.bin")), bytes)?;
            if f % 24 == 0 {
                println!("dust {f}: {:.0} m2, {:.0} s", air.dust.iter().sum::<f32>() * dust::H.powi(3), clock.elapsed().as_secs_f32());
            }
        }
        Ok(())
    }

    /// Hands the dust of picture `f` to the renderer.
    pub fn haze(&self, r: &mut Renderer, f: usize) -> Res<()> {
        let b = std::fs::read(self.dir.join(format!("dust/d{f:04}.bin")))?;
        let (bytes, second) = b.split_at(b.len() - 4);
        let second = f32::from_le_bytes([second[0], second[1], second[2], second[3]]);
        r.haze(&Haze { cells: dust::N.map(|n| n as u32), lo: dust::LO.to_array(), cell: dust::H, bytes, full: dust::FULL, second });
        Ok(())
    }

    /// Eye, x looked at, height in the middle of the picture, field of view, as `main::CAMERA`.
    pub fn camera(&self, t: f32) -> [f32; 7] {
        let u = ramp(BEFORE - 1.0, BEFORE + 10.5, t);
        let mix = |a: f32, b: f32| a + (b - a) * u;
        let s = 0.035 * self.shake(self.when(t));
        let (a, b) = ((t * 61.0).sin() * s, (t * 47.0).cos() * s);
        [mix(-1.2, 1.0) + a, mix(1.45, 1.70) + b, mix(15.2, 14.0), mix(6.1, 6.0), mix(7.3, 5.4) + b, 55.0, 0.0]
    }

    /// How dusty the street has become, 0 to 1.
    pub fn settled(&self, t: f32) -> f32 {
        let first = self.hits.first().copied().unwrap_or(1.0);
        ramp(first + 0.5, first + 8.5, self.when(t))
    }
}

/// Copies of each shape that the smash needs at most.
pub fn room(room: &mut Vec<u32>, protos: &[ScatterPrototype], more: &[ScatterInstance]) {
    room.resize(protos.len(), 0);
    more.iter().for_each(|i| room[i.proto as usize] += 1);
}
