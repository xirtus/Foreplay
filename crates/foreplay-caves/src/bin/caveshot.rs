// SPDX-License-Identifier: MPL-2.0
//! Path-traced pictures of caves.
//!
//! `caveshot SCENE OUT.png [--size WxH] [--samples N] [--cell M] [--seed N] [--clay] [--eye x,y,z]
//!  [--target x,y,z] [--fov D] [--level N] [--exposure E] [--mesh FILE]`
//! where SCENE is one of `cavern crystal nook lava slot tunnel mouth`. `--mesh` draws a raw mesh in
//! place of the cook: u32 counts of points and indices, then points, normals and indices.
use std::time::Instant;

use bevy_math::{Mat3, Vec2, Vec3};
use bytemuck::{Pod, Zeroable};
use foreplay_caves::{Cave, CaveKind, CaveSpec, Pool, Room, Shaft, Stop, Vertex, carve};
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Vert {
    pos: [f32; 3],
    bed: f32,
    normal: [f32; 3],
    fresh: f32,
    rest: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Node {
    lo: [f32; 3],
    first: u32,
    hi: [f32; 3],
    count: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Lamp {
    pos: [f32; 3],
    radius: f32,
    color: [f32; 3],
    kind: f32,
    dir: [f32; 3],
    pad: f32,
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct View {
    v: [[f32; 4]; 8],
    size: [u32; 2],
    frame: u32,
    clay: u32,
    kind: u32,
    rock: u32,
    seed: u32,
    lamps: u32,
}

struct Scene {
    spec: CaveSpec,
    ground: Option<fn(f32, f32) -> f32>,
    eye: Vec3,
    target: Vec3,
    fov: f32,
    sun: Vec3,
    sun_c: [f32; 3],
    sky: [f32; 3],
    mist: f32,
    lamps: Vec<Lamp>,
    exposure: f32,
}

fn ball(at: [f32; 3], radius: f32, color: [f32; 3]) -> Lamp {
    Lamp {
        pos: at,
        radius,
        color,
        kind: 0.0,
        dir: [0.0; 3],
        pad: 0.0,
    }
}
fn sky_hole(at: [f32; 3], radius: f32, dir: Vec3) -> Lamp {
    Lamp {
        kind: 1.0,
        dir: dir.normalize().to_array(),
        ..ball(at, radius, [0.0; 3])
    }
}

fn scene(name: &str) -> Scene {
    let v = Vec3::new;
    let base = |spec: CaveSpec| Scene {
        spec,
        ground: None,
        eye: v(0.0, 1.7, 0.0),
        target: v(0.0, 1.7, 5.0),
        fov: 70.0,
        sun: Vec3::Y,
        sun_c: [0.0; 3],
        sky: [0.62, 0.78, 1.0],
        mist: 0.0,
        lamps: Vec::new(),
        exposure: 1.0,
    };
    match name {
        // a great room with a hole in its roof and a terraced pool
        "cavern" => {
            let mut s = CaveSpec::new(CaveKind::Karst, 21);
            s.cell = 0.075;
            s.drip = 0.75;
            s.routes.push(vec![
                Stop::new(v(-3.0, 0.5, -13.0), 1.6, 3.2),
                Stop::new(v(-2.6, 0.25, -7.0), 1.8, 3.6),
                Stop::new(v(-4.6, 0.0, 1.0), 1.6, 3.4),
                Stop::new(v(-3.0, 0.3, 9.0), 1.6, 3.2),
                Stop::new(v(-1.0, 0.6, 14.0), 1.4, 3.0),
            ]);
            s.rooms.push(Room {
                at: v(0.0, 0.0, 1.0),
                size: v(19.0, 9.5, 20.0),
                pool: Some(Pool {
                    offset: Vec2::new(2.6, -0.5),
                    radius: 6.2,
                    depth: 2.2,
                    terraces: 4,
                }),
            });
            s.shafts.push(Shaft {
                at: v(1.8, 6.0, 3.6),
                radius: 1.5,
            });
            Scene {
                ground: Some(|x, z| 13.0 + 0.05 * x - 0.03 * z),
                eye: v(-3.4, 2.1, -8.6),
                target: v(0.9, 2.4, 2.0),
                fov: 74.0,
                sun: v(-0.16, 1.0, -0.20),
                sun_c: [62.0, 55.0, 44.0],
                sky: [6.0, 7.6, 10.0],
                mist: 0.005,
                lamps: vec![
                    sky_hole([1.8, 12.4, 3.6], 1.7, Vec3::NEG_Y),
                    ball([-6.6, 1.2, -4.6], 0.10, [5.0, 3.2, 1.8]),
                    ball([6.4, 0.9, 6.0], 0.12, [24.0, 14.6, 7.4]),
                    ball([-4.8, 1.2, 8.5], 0.12, [26.0, 15.6, 7.8]),
                    ball([4.8, 4.8, -4.0], 0.60, [8.0, 9.2, 11.0]),
                ],
                exposure: 1.5,
                ..base(s)
            }
        }
        // a smaller room crowded with dripstone
        "crystal" => {
            let mut s = CaveSpec::new(CaveKind::Karst, 34);
            s.cell = 0.05;
            s.drip = 1.0;
            s.breakdown = 0.2;
            s.rubble = 0.2;
            s.routes.push(vec![
                Stop::new(v(0.0, 0.2, -7.5), 1.2, 2.6),
                Stop::new(v(-1.0, 0.1, -2.0), 1.3, 2.8),
                Stop::new(v(-2.0, 0.1, 3.0), 1.3, 2.8),
                Stop::new(v(0.0, 0.3, 8.0), 1.1, 2.5),
            ]);
            s.rooms.push(Room {
                at: v(0.0, 0.0, 1.0),
                size: v(11.0, 4.6, 12.0),
                pool: Some(Pool {
                    offset: Vec2::new(2.0, 0.2),
                    radius: 3.2,
                    depth: 1.1,
                    terraces: 3,
                }),
            });
            Scene {
                eye: v(-1.5, 1.75, -4.4),
                target: v(1.0, 1.55, 1.5),
                fov: 74.0,
                mist: 0.004,
                lamps: vec![
                    ball([-3.4, 0.7, 1.0], 0.10, [13.0, 8.9, 5.4]),
                    ball([2.8, 0.5, 5.0], 0.10, [16.0, 10.8, 6.4]),
                    ball([0.2, 2.1, -5.6], 0.30, [6.0, 5.2, 4.4]),
                    ball([4.2, 1.0, -0.8], 0.10, [5.0, 6.4, 8.0]),
                    ball([-1.5, 1.2, 5.5], 0.10, [10.0, 6.8, 4.2]),
                ],
                ..base(s)
            }
        }
        // a nook seen from close by
        "nook" => {
            let mut s = CaveSpec::new(CaveKind::Karst, 41);
            s.cell = 0.045;
            s.drip = 1.0;
            s.breakdown = 0.15;
            s.rubble = 0.3;
            s.routes.push(vec![
                Stop::new(v(-1.6, 0.0, -3.0), 0.9, 2.3),
                Stop::new(v(-1.6, 0.0, 0.0), 1.0, 2.5),
                Stop::new(v(-1.2, 0.0, 3.2), 0.9, 2.3),
            ]);
            s.rooms.push(Room {
                at: v(0.4, 0.0, 0.4),
                size: v(5.6, 3.2, 5.6),
                pool: None,
            });
            Scene {
                eye: v(-1.3, 1.6, -1.5),
                target: v(0.7, 1.95, 1.2),
                fov: 58.0,
                lamps: vec![
                    ball([-1.9, 2.1, -0.6], 0.10, [3.6, 2.9, 2.2]),
                    ball([1.6, 0.9, 2.2], 0.10, [6.5, 4.4, 2.6]),
                    ball([2.2, 1.6, -0.8], 0.10, [2.4, 2.9, 3.4]),
                ],
                ..base(s)
            }
        }
        "lava" => {
            let mut s = CaveSpec::new(CaveKind::LavaTube, 8);
            s.cell = 0.06;
            s.routes.push(vec![
                Stop::new(v(0.0, 0.0, -9.0), 2.7, 4.6),
                Stop::new(v(0.6, 0.0, 0.0), 3.0, 5.0),
                Stop::new(v(-1.2, -0.2, 9.0), 2.8, 4.8),
                Stop::new(v(-4.5, -0.4, 18.0), 2.6, 4.4),
            ]);
            s.shafts.push(Shaft {
                at: v(-0.6, 3.6, 7.0),
                radius: 1.6,
            });
            Scene {
                ground: Some(|x, z| 7.8 + 0.04 * x + 0.02 * z),
                eye: v(0.4, 1.7, -7.0),
                target: v(-0.3, 2.0, 5.0),
                fov: 72.0,
                sun: v(-0.18, 1.0, -0.30),
                sun_c: [60.0, 52.0, 41.0],
                sky: [6.0, 7.6, 10.0],
                mist: 0.005,
                lamps: vec![
                    sky_hole([-0.6, 7.6, 7.0], 1.9, Vec3::NEG_Y),
                    ball([-2.9, 0.5, -2.6], 0.1, [60.0, 40.0, 23.0]),
                    ball([1.0, 3.2, -8.5], 0.5, [24.0, 23.0, 22.0]),
                    ball([-3.4, 0.8, 15.0], 0.1, [60.0, 38.0, 20.0]),
                ],
                exposure: 1.5,
                ..base(s)
            }
        }
        "slot" => {
            let mut s = CaveSpec::new(CaveKind::Slot, 12);
            s.cell = 0.06;
            s.bed_up = v(0.30, 1.0, 0.18);
            s.walker.half_width = 0.35;
            s.routes.push(vec![
                Stop::new(v(0.0, 0.0, -6.0), 0.85, 14.0),
                Stop::new(v(0.8, 0.1, -1.0), 0.95, 14.0),
                Stop::new(v(-0.6, 0.2, 4.0), 0.80, 14.0),
                Stop::new(v(0.8, 0.4, 9.0), 0.9, 14.0),
                Stop::new(v(3.0, 0.5, 13.0), 0.9, 14.0),
            ]);
            Scene {
                ground: Some(|x, z| 9.5 + 0.10 * x + 0.3 * (z * 0.5).sin()),
                eye: v(0.15, 1.6, -4.6),
                target: v(0.35, 3.1, 1.2),
                fov: 72.0,
                sun: v(-0.42, 1.0, 0.16),
                sun_c: [16.0, 14.2, 11.6],
                sky: [2.6, 3.3, 4.4],
                exposure: 1.5,
                ..base(s)
            }
        }
        "tunnel" | "blasted" | "mixed" => {
            let mut s = match name {
                "tunnel" => CaveSpec::new(CaveKind::Hewn, 5),
                _ => CaveSpec::blasted(5),
            };
            if name == "mixed" {
                s.blasted = 0.5;
            }
            s.cell = 0.04;
            s.routes.push(vec![
                Stop::new(v(0.0, 0.0, -6.0), 1.25, 2.6),
                Stop::new(v(0.2, 0.0, 1.0), 1.25, 2.6),
                Stop::new(v(-0.8, -0.1, 7.0), 1.35, 2.7),
                Stop::new(v(-4.0, -0.2, 12.0), 1.25, 2.6),
            ]);
            Scene {
                eye: v(0.1, 1.6, -5.0),
                target: v(0.0, 1.35, 2.0),
                fov: 68.0,
                mist: 0.01,
                lamps: vec![
                    ball([0.45, 2.05, -2.2], 0.06, [3.0, 2.4, 1.7]),
                    ball([-0.3, 1.9, -5.6], 0.12, [2.2, 2.1, 2.0]),
                    ball([-0.35, 2.05, 2.8], 0.06, [6.0, 4.8, 3.4]),
                    ball([-0.5, 1.8, 8.2], 0.06, [8.0, 6.4, 4.5]),
                ],
                exposure: 1.1,
                ..base(s)
            }
        }
        // out of the cave, toward the day
        "mouth" => {
            let mut s = CaveSpec::new(CaveKind::Karst, 17);
            s.cell = 0.075;
            s.breakdown = 0.75;
            s.drip = 0.4;
            s.rubble = 0.8;
            s.routes.push(vec![
                Stop::new(v(0.0, 0.0, -13.0), 2.6, 4.2),
                Stop::new(v(0.4, 0.1, -5.0), 3.0, 4.8),
                Stop::new(v(-0.8, 0.0, 3.0), 2.4, 4.0),
                Stop::new(v(1.0, -0.2, 11.0), 1.8, 3.4),
            ]);
            Scene {
                ground: Some(|x, z| {
                    let t = ((z + 9.0) / 6.5).clamp(0.0, 1.0);
                    0.02 * x
                        + 12.0 * t * t * (3.0 - 2.0 * t)
                        + 0.25 * (x * 0.7).sin() * (z * 0.6).cos()
                }),
                eye: v(-0.6, 1.7, 5.0),
                target: v(0.1, 1.9, -6.0),
                fov: 74.0,
                sun: v(0.45, 0.62, -0.75),
                sun_c: [15.0, 13.0, 10.0],
                sky: [2.6, 3.4, 4.6],
                mist: 0.006,
                lamps: vec![
                    sky_hole([0.2, 2.6, -8.6], 3.2, v(0.0, -0.25, 1.0)),
                    ball([1.6, 1.2, 6.5], 0.1, [16.0, 9.6, 4.8]),
                ],
                exposure: 1.35,
                ..base(s)
            }
        }
        o => panic!("no scene {o}"),
    }
}

fn bvh(v: &[Vert], tris: &mut [[u32; 4]]) -> Vec<Node> {
    let p = |i: u32| Vec3::from(v[i as usize].pos);
    let mut items: Vec<(Vec3, [u32; 4])> = tris
        .iter()
        .map(|t| ((p(t[0]) + p(t[1]) + p(t[2])) / 3.0, *t))
        .collect();
    let zero = Node {
        lo: [0.0; 3],
        first: 0,
        hi: [0.0; 3],
        count: 0,
    };
    let mut nodes = vec![zero];
    let mut work = vec![(0usize, 0usize, items.len())];
    while let Some((k, a, b)) = work.pop() {
        let (mut lo, mut hi) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        let (mut cl, mut ch) = (lo, hi);
        for (c, t) in &items[a..b] {
            for i in &t[..3] {
                lo = lo.min(p(*i));
                hi = hi.max(p(*i));
            }
            cl = cl.min(*c);
            ch = ch.max(*c);
        }
        nodes[k] = Node {
            lo: lo.into(),
            first: a as u32,
            hi: hi.into(),
            count: (b - a) as u32,
        };
        if b - a <= 6 {
            continue;
        }
        let e = ch - cl;
        let ax = if e.x > e.y && e.x > e.z {
            0
        } else if e.y > e.z {
            1
        } else {
            2
        };
        // split by space where that is not lopsided, else in equal halves
        let at = (cl[ax] + ch[ax]) * 0.5;
        let part = &mut items[a..b];
        let mut m = 0;
        for i in 0..part.len() {
            if part[i].0[ax] < at {
                part.swap(i, m);
                m += 1;
            }
        }
        if m < part.len() / 8 || m > part.len() * 7 / 8 {
            m = part.len() / 2;
            part.select_nth_unstable_by(m, |x, y| x.0[ax].total_cmp(&y.0[ax]));
        }
        let m = a + m;
        let c = nodes.len();
        nodes.extend([zero, zero]);
        nodes[k].first = c as u32;
        nodes[k].count = 0;
        work.push((c, a, m));
        work.push((c + 1, m, b));
    }
    for (t, i) in tris.iter_mut().zip(&items) {
        *t = i.1;
    }
    nodes
}

fn v3(s: &str) -> Vec3 {
    let p: Vec<f32> = s.split(',').map(|x| x.parse().expect("number")).collect();
    Vec3::new(p[0], p[1], p[2])
}

/// Every mesh of the cave in one heap of triangles.
fn gather(c: &Cave, level: usize, eye: Vec3) -> (Vec<Vert>, Vec<[u32; 4]>) {
    let mut verts: Vec<Vert> = Vec::new();
    let mut tris: Vec<[u32; 4]> = Vec::new();
    let mut add = |vs: &mut dyn Iterator<Item = Vertex>, is: &[u32], part: u32| {
        let base = verts.len() as u32;
        verts.extend(vs.map(|v| Vert {
            pos: v.pos,
            bed: v.bed,
            normal: v.normal,
            fresh: v.fresh,
            rest: [v.open, v.calcite, v.wet, v.dirt],
        }));
        tris.extend(
            is.chunks_exact(3)
                .map(|t| [t[0] + base, t[1] + base, t[2] + base, part]),
        );
    };
    for t in &c.tiles {
        let p = &t.levels[level.min(t.levels.len() - 1)];
        add(&mut p.vertices.iter().copied(), &p.indices, 0);
    }
    for (p, f) in c.dripstone.iter().zip(&c.formations) {
        let far = f.at.distance(eye);
        let level = level.max(usize::from(far > 6.0) + usize::from(far > 14.0));
        let p = &p[level.min(p.len() - 1)];
        add(&mut p.vertices.iter().copied(), &p.indices, 1);
    }
    add(&mut c.water.vertices.iter().copied(), &c.water.indices, 2);
    for w in &c.works {
        let p = &w[level.min(w.len() - 1)];
        let part = if p.part == foreplay_caves::Part::Iron {
            6
        } else {
            5
        };
        add(&mut p.vertices.iter().copied(), &p.indices, part);
    }
    for s in &c.stones {
        let m = Mat3::from_rotation_y(s.yaw);
        let rock = &c.kit[s.kit];
        let l = match s.scale {
            x if x > 1.0 => 0,
            x if x > 0.3 => 1,
            _ => 2,
        };
        let l = &rock.lods[l.min(rock.lods.len() - 1)];
        add(
            &mut l.vertices.iter().map(|v| Vertex {
                pos: (m * Vec3::from(v.pos) * s.scale + s.at).to_array(),
                normal: (m * Vec3::from(v.normal)).to_array(),
                bed: v.uv[0],
                fresh: v.uv[1],
                open: v.aux * 0.8,
                wet: 0.3,
                ..Vertex::default()
            }),
            &l.indices,
            3,
        );
    }
    (verts, tris)
}

fn raw(path: &str) -> (Vec<Vert>, Vec<[u32; 4]>) {
    let b = std::fs::read(path).expect("read mesh");
    let n = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().expect("4")) as usize;
    let (nv, ni) = (n(0), n(4));
    let p: Vec<[f32; 3]> = bytemuck::pod_collect_to_vec(&b[8..8 + nv * 12]);
    let q: Vec<[f32; 3]> = bytemuck::pod_collect_to_vec(&b[8 + nv * 12..8 + nv * 24]);
    let i: Vec<u32> = bytemuck::pod_collect_to_vec(&b[8 + nv * 24..8 + nv * 24 + ni * 4]);
    let v = p.iter().zip(&q).map(|(p, n)| Vert {
        pos: *p,
        bed: 0.5,
        normal: *n,
        fresh: 0.0,
        rest: [1.0, 0.0, 0.0, 0.0],
    });
    (
        v.collect(),
        i.chunks_exact(3).map(|t| [t[0], t[1], t[2], 0]).collect(),
    )
}

/// Pulls lone sparks down to their neighbourhood.
fn tame(light: &mut Vec<[f32; 3]>, w: usize, h: usize) {
    let src = light.clone();
    let lum = |c: &[f32; 3]| c[0] * 0.3 + c[1] * 0.6 + c[2] * 0.1;
    foreplay_quarry::grid::layers(light, w, |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            let mut near = Vec::with_capacity(24);
            for j in y.saturating_sub(2)..(y + 3).min(h) {
                for i in x.saturating_sub(2)..(x + 3).min(w) {
                    if (i, j) != (x, y) {
                        near.push(lum(&src[i + j * w]));
                    }
                }
            }
            near.sort_by(f32::total_cmp);
            let (lo, hi) = (near[near.len() / 4], near[near.len() - 4]);
            let l = lum(o);
            if l > hi * 1.25 + 0.01 {
                *o = o.map(|c| c * hi / l);
            } else if l < lo * 0.8 {
                *o = o.map(|c| (c + 1e-4) * lo / (l + 1e-4));
            }
        }
    });
}

/// Smooths the light, not the surface: a wavelet filter that stops at edges.
fn calm(
    light: &mut Vec<[f32; 3]>,
    normal: &[[f32; 4]],
    w: usize,
    h: usize,
    rounds: u32,
    strict: f32,
) {
    let k = [0.375f32, 0.25, 0.0625];
    for round in 0..rounds {
        let step = 1isize << round;
        let src = std::mem::take(light);
        let mut out = vec![[0.0f32; 3]; src.len()];
        let lum = |c: &[f32; 3]| c[0] * 0.3 + c[1] * 0.6 + c[2] * 0.1;
        foreplay_quarry::grid::layers(&mut out, w, |y, row| {
            for (x, o) in row.iter_mut().enumerate() {
                let i = x + y * w;
                let (n, l) = (normal[i], lum(&src[i]));
                let (mut s, mut sw) = ([0.0f32; 3], 0.0f32);
                for dy in -2isize..=2 {
                    for dx in -2isize..=2 {
                        let (a, b) = (x as isize + dx * step, y as isize + dy * step);
                        if a < 0 || b < 0 || a >= w as isize || b >= h as isize {
                            continue;
                        }
                        let j = a as usize + b as usize * w;
                        let m = normal[j];
                        let dot = (n[0] * m[0] + n[1] * m[1] + n[2] * m[2]).clamp(0.0, 1.0);
                        let dz = (n[3] - m[3]).abs() / (0.02 * n[3] * step as f32 + 0.02);
                        let dl = (l - lum(&src[j])).abs()
                            / (strict * (0.5 * (l + lum(&src[j])) + 0.05) / (1 << round) as f32);
                        let q = k[dx.unsigned_abs()]
                            * k[dy.unsigned_abs()]
                            * dot.powi(24)
                            * (-dz - dl).exp();
                        for c in 0..3 {
                            s[c] += src[j][c] * q;
                        }
                        sw += q;
                    }
                }
                *o = s.map(|v| v / sw.max(1e-9));
            }
        });
        *light = out;
    }
}

#[allow(clippy::too_many_lines)]
fn main() {
    let mut args = std::env::args().skip(1);
    let name = args.next().expect("caveshot SCENE OUT.png ...");
    let out = args.next().expect("caveshot SCENE OUT.png ...");
    let mut s = scene(&name);
    let (mut w, mut h, mut samples, mut clay, mut level) = (1280u32, 720u32, 48u32, 0u32, 0usize);
    let mut mesh = None;
    while let Some(a) = args.next() {
        let mut val = || args.next().unwrap_or_else(|| panic!("{a} needs a value"));
        match a.as_str() {
            "--size" => {
                let t = val();
                let (a, b) = t.split_once('x').expect("WxH");
                (w, h) = (a.parse().expect("W"), b.parse().expect("H"));
            }
            "--samples" => samples = val().parse().expect("N"),
            "--cell" => s.spec.cell = val().parse().expect("metres"),
            "--seed" => s.spec.seed = val().parse().expect("N"),
            "--clay" => clay = 1,
            "--eye" => s.eye = v3(&val()),
            "--target" => s.target = v3(&val()),
            "--fov" => s.fov = val().parse().expect("degrees"),
            "--level" => level = val().parse().expect("N"),
            "--exposure" => s.exposure = val().parse().expect("number"),
            "--mesh" => mesh = Some(val()),
            o => panic!("no option {o}"),
        }
    }
    let t = Instant::now();
    let (mut verts, mut tris) = if let Some(m) = mesh {
        raw(&m)
    } else {
        let g = s.ground;
        let f = move |x: f32, z: f32| g.expect("ground")(x, z);
        let c = carve(&s.spec, s.ground.is_some().then_some(&f)).expect("carve");
        println!(
            "{name}: grid {:?}, {:.1} s, walls {} triangles in {} tiles, {} growths of {} triangles, {} stones, fell {:.1} m3, {:?}, ok {}",
            c.grid.n,
            t.elapsed().as_secs_f32(),
            c.tiles
                .iter()
                .map(|t| t.levels[0].indices.len() / 3)
                .sum::<usize>(),
            c.tiles.len(),
            c.formations.len(),
            c.dripstone
                .iter()
                .map(|p| p[0].indices.len() / 3)
                .sum::<usize>(),
            c.stones.len(),
            c.fallen,
            c.walk,
            c.walk.ok(&s.spec.walker)
        );
        let (mut v, mut t) = gather(&c, level, s.eye);
        if let Some(g) = s.ground {
            // the land around, with the cave's columns left out
            let (n, e) = (220i32, 0.5f32);
            let base = v.len() as u32;
            for z in 0..=n {
                for x in 0..=n {
                    let (x, z) = ((x - n / 2) as f32 * e, (z - n / 2) as f32 * e);
                    v.push(Vert {
                        pos: [x, g(x, z), z],
                        bed: 0.0,
                        normal: [0.0, 1.0, 0.0],
                        fresh: 0.0,
                        rest: [1.0, 0.0, 0.0, 0.0],
                    });
                }
            }
            for z in 0..n {
                for x in 0..n {
                    let at =
                        |i: i32, j: i32| ((x + i - n / 2) as f32 * e, (z + j - n / 2) as f32 * e);
                    if [at(0, 0), at(1, 0), at(0, 1), at(1, 1)]
                        .iter()
                        .all(|p| c.hole.at(p.0, p.1))
                    {
                        continue;
                    }
                    let k = |i: i32, j: i32| base + ((x + i) + (z + j) * (n + 1)) as u32;
                    t.push([k(0, 0), k(1, 1), k(1, 0), 4]);
                    t.push([k(0, 0), k(0, 1), k(1, 1), 4]);
                }
            }
        }
        (v, t)
    };
    if verts.is_empty() {
        verts.push(Vert::zeroed());
        tris.push([0; 4]);
    }
    let nodes = bvh(&verts, &mut tris);
    println!(
        "{} triangles, ready after {:.1} s",
        tris.len(),
        t.elapsed().as_secs_f32()
    );

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .expect("adapter");
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .expect("device");
    let fwd = (s.target - s.eye).normalize();
    let right = fwd.cross(Vec3::Y).normalize();
    let up = right.cross(fwd);
    let x = |v: Vec3, w: f32| [v.x, v.y, v.z, w];
    let c4 = |c: [f32; 3], w: f32| [c[0], c[1], c[2], w];
    let has_holes = s.lamps.iter().any(|l| l.kind > 0.5);
    let mut view = View {
        v: [
            x(s.eye, 0.0),
            x(right, 0.0),
            x(up, 0.0),
            x(fwd, (s.fov.to_radians() * 0.5).tan()),
            x(s.sun.normalize(), 0.0002),
            c4(s.sun_c, s.mist),
            c4(s.sky, if has_holes { 1.0 } else { 0.0 }),
            x(s.spec.bed_up.normalize(), 0.0),
        ],
        size: [w, h],
        frame: 0,
        clay,
        kind: s.spec.kind as u32,
        rock: s.spec.rock as u32,
        seed: s.spec.seed as u32,
        lamps: s.lamps.len() as u32,
    };
    if s.lamps.is_empty() {
        s.lamps.push(Lamp::zeroed());
    }
    let store = |d: &[u8]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: d,
            usage: wgpu::BufferUsages::STORAGE,
        })
    };
    let uni = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::bytes_of(&view),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });
    let px = u64::from(w * h);
    let make = |size: u64, usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let film = make(
        px * 48,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    );
    let mist = make(
        px * 16,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    );
    let back = make(
        px * 64,
        wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
    );
    let code = format!(
        "{}\n{}\n{}",
        foreplay_quarry::ROCK_LOOK_WGSL,
        foreplay_caves::CAVE_LOOK_WGSL,
        include_str!("../../shaders/caveshot.wgsl")
    );
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(code.into()),
    });
    let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let bufs = [
        uni.clone(),
        store(bytemuck::cast_slice(&nodes)),
        store(bytemuck::cast_slice(&verts)),
        store(bytemuck::cast_slice(&tris)),
        store(bytemuck::cast_slice(&s.lamps)),
        film.clone(),
        mist.clone(),
    ];
    let entries: Vec<_> = bufs
        .iter()
        .enumerate()
        .map(|(i, b)| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: b.as_entire_binding(),
        })
        .collect();
    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipe.get_bind_group_layout(0),
        entries: &entries,
    });
    let t = Instant::now();
    for f in 0..samples {
        view.frame = f;
        queue.write_buffer(&uni, 0, bytemuck::bytes_of(&view));
        let mut e = device.create_command_encoder(&Default::default());
        {
            let mut p = e.begin_compute_pass(&Default::default());
            p.set_pipeline(&pipe);
            p.set_bind_group(0, &bind, &[]);
            p.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        }
        queue.submit([e.finish()]);
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
    }
    let mut e = device.create_command_encoder(&Default::default());
    e.copy_buffer_to_buffer(&film, 0, &back, 0, px * 48);
    e.copy_buffer_to_buffer(&mist, 0, &back, px * 48, px * 16);
    queue.submit([e.finish()]);
    back.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let data = back.slice(..).get_mapped_range().expect("map");
    let all: &[[f32; 4]] = bytemuck::cast_slice(&data);
    let (film, mist) = all.split_at((px * 3) as usize);
    let k = 1.0 / samples as f32;
    let three = |c: &[f32; 4]| [c[0] * k, c[1] * k, c[2] * k];
    let mut light: Vec<[f32; 3]> = film.chunks_exact(3).map(|c| three(&c[0])).collect();
    let albedo: Vec<[f32; 3]> = film.chunks_exact(3).map(|c| three(&c[1])).collect();
    let normal: Vec<[f32; 4]> = film
        .chunks_exact(3)
        .map(|c| {
            let n = Vec3::new(c[2][0], c[2][1], c[2][2]).normalize_or(Vec3::Y);
            [n.x, n.y, n.z, c[2][3] * k]
        })
        .collect();
    let mut fog: Vec<[f32; 3]> = mist.iter().map(three).collect();
    let (wu, hu) = (w as usize, h as usize);
    let strict = (9.0 / samples as f32).sqrt().clamp(0.25, 2.0);
    tame(&mut light, wu, hu);
    calm(&mut light, &normal, wu, hu, 3, strict);
    let flat = vec![[0.0, 1.0, 0.0, 1.0]; fog.len()];
    calm(&mut fog, &flat, wu, hu, 5, 4.0 * strict);
    let img = image::RgbImage::from_fn(w, h, |x, y| {
        let i = (x + y * w) as usize;
        image::Rgb([0, 1, 2].map(|c| {
            // a filmic shoulder, then sRGB
            let v = (light[i][c] * albedo[i][c] + fog[i][c]) * 0.72 * s.exposure;
            let v = (v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14);
            let v = v.clamp(0.0, 1.0);
            let s = if v < 0.003_130_8 {
                v * 12.92
            } else {
                1.055 * v.powf(1.0 / 2.4) - 0.055
            };
            (s * 255.0 + 0.5) as u8
        }))
    });
    img.save(&out).expect("write");
    println!(
        "{out}: {samples} samples, {:.1} s",
        t.elapsed().as_secs_f32()
    );
}
