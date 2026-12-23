// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The rock a cut laid open. A height field can only stretch such a bank; here it is a volume in
//! the land itself: beds of uneven thickness that run through the whole hill, broken into
//! many-sided lumps, no two alike. Most hang together in masses, and each mass broke off along one
//! slanting face, further out or further in than the next, so slabs, steps, ledges and overhangs
//! come of their own accord. Meshed finer the nearer it is, one piece for each square of land.
use crate::land::Land;
use crate::pieces::BANK;
use bevy_math::Vec3;
use foreplay_lattice::util::{Rng, clamp, lerp, smooth};
use foreplay_quarry::grid::{Grid, layers};
use foreplay_quarry::mesh::{Soup, coarser_held, nets};
use foreplay_quarry::noise::{cell, fbm, noise};
use foreplay_tessera_scatter::{ScatterLod, ScatterPrototype, ScatterVertex};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Usual thickness of a bed (m).
const BED: f32 = 0.29;
/// Cells along a square of bank.
const CELLS: f32 = 144.0;
/// Two directions on the ground that the rock is measured along.
const JOINTS: [[f32; 2]; 2] = [[0.891, 0.454], [-0.375, 0.927]];

/// Border `k` of a row of cells of uneven width 1.
fn edge(k: i32, uneven: f32, salt: u32) -> f32 {
    k as f32 + uneven * (cell(k, salt) - 0.5)
}
/// The cell of such a row that `t` is in.
fn within(t: f32, uneven: f32, salt: u32) -> i32 {
    let k = t.floor() as i32;
    if t < edge(k, uneven, salt) {
        k - 1
    } else if t >= edge(k + 1, uneven, salt) {
        k + 1
    } else {
        k
    }
}
fn mixed(a: i32, b: i32, c: i32) -> u32 {
    let mut h = (a as u32).wrapping_mul(0x8DA6_B343) ^ (b as u32).wrapping_mul(0xD816_3841) ^ (c as u32).wrapping_mul(0xCB1A_B31F);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^ (h >> 13)
}

/// A bed: how it breaks.
#[derive(Clone, Copy)]
struct Bed {
    floor: f32,
    top: f32,
    /// Usual width of its lumps (m).
    wide: f32,
    /// Soft beds crumble back under the hard ones (m).
    back: f32,
}
fn bed(k: i32) -> Bed {
    let (floor, top) = (BED * edge(k, 0.86, 11), BED * edge(k + 1, 0.86, 11));
    let mut r = Rng(mixed(k, 5, 9) | 1);
    r.f();
    let soft = r.f();
    Bed {
        floor,
        top,
        // thick beds break into bigger lumps
        wide: (0.30 + 0.75 * (top - floor)) * lerp(0.75, 1.35, r.f()),
        back: if soft < 0.22 { 0.08 + 0.08 * r.f() } else { 0.035 * r.f() },
    }
}

/// From the world to the frame of the rock: along the joints and up through the beds, which dip
/// and wave.
fn sag(x: f32, z: f32) -> f32 {
    0.07 * x - 0.045 * z + 0.35 * noise(Vec3::new(x * 0.09, 3.0, z * 0.09))
}
fn into(p: Vec3) -> Vec3 {
    let wave = |o: f32| 0.07 * noise(p * 0.7 + Vec3::splat(o)) + 0.012 * noise(p * 3.1 + Vec3::splat(o + 50.0));
    Vec3::new(
        p.x * JOINTS[0][0] + p.z * JOINTS[0][1] + wave(3.0),
        p.y - sag(p.x, p.z) + 0.04 * noise(p * 0.9 + Vec3::splat(31.0)) + 0.016 * noise(p * 3.7 + Vec3::splat(91.0)),
        p.x * JOINTS[1][0] + p.z * JOINTS[1][1] + wave(17.0),
    )
}
/// Back to the world, near enough to ask how deep a block lies.
fn out_of(q: Vec3) -> Vec3 {
    let [[a, b], [c, d]] = JOINTS;
    let k = 1.0 / (a * d - b * c);
    let (x, z) = ((q.x * d - q.z * b) * k, (q.z * a - q.x * c) * k);
    Vec3::new(x, q.y + sag(x, z), z)
}

/// Shallow bowls that meet in sharp ridges, where shells broke away. In cells. With `round` 0 they
/// are flat, like the marks of a chisel.
fn scoop(q: Vec3, salt: i32, round: f32) -> f32 {
    let i = q.floor();
    let f = q - i;
    let mut a = f32::INFINITY;
    for z in -1..=1 {
        for y in -1..=1 {
            for x in -1..=1 {
                let h = mixed(i.x as i32 + x, i.y as i32 + y, (i.z as i32 + z) ^ salt);
                let r = Vec3::new((h & 1023) as f32, (h >> 10 & 1023) as f32, (h >> 20 & 1023) as f32) / 1023.0;
                let d = f - Vec3::new(x as f32, y as f32, z as f32) - (Vec3::splat(0.12) + 0.76 * r);
                a = a.min(round * d.length_squared() + (Vec3::new(r.y, r.z, r.x) - Vec3::splat(0.5)).dot(d) * 0.5);
            }
        }
    }
    a
}

/// The lump whose heart is nearest: its place, and a number of its own.
fn lump(p: Vec3, size: Vec3, salt: i32) -> (Vec3, u32) {
    let q = p / size;
    let i = q.floor();
    let mut best = (f32::INFINITY, Vec3::ZERO, 0);
    for z in -1..=1 {
        for y in -1..=1 {
            for x in -1..=1 {
                let c = i + Vec3::new(x as f32, y as f32, z as f32);
                let h = mixed(c.x as i32, c.y as i32, (c.z as i32) ^ salt);
                let at = c + Vec3::new((h & 1023) as f32, (h >> 10 & 1023) as f32, (h >> 20 & 1023) as f32) / 1023.0;
                let far = q.distance_squared(at);
                if far < best.0 {
                    best = (far, at * size, h);
                }
            }
        }
    }
    (best.1, best.2.wrapping_mul(0x9E37_79B1) >> 8)
}

/// The heart of a lump of rock. It reaches to where the next heart is nearer.
#[derive(Clone, Copy)]
struct Heart {
    at: Vec3,
    /// Lumps of one mass never parted and share a face.
    mass: u32,
    own: u32,
    bed: i32,
    /// Where the face goes through, how it slants, and how far out of the land it stands there (m).
    mid: Vec3,
    slant: Vec3,
    out: f32,
}
impl Heart {
    fn face(&self, p: Vec3) -> f32 {
        clamp(self.out + self.slant.dot(p - self.mid), -0.20, 0.30)
    }
}

fn heart(k: i32, b: &Bed, i: i32, j: i32) -> Heart {
    let own = mixed(k, i, j);
    let mut r = Rng(own | 1);
    r.f();
    let at = Vec3::new((i as f32 + r.f()) * b.wide, lerp(b.floor, b.top, 0.5 + 0.10 * r.s()), (j as f32 + r.f()) * b.wide);
    let (mid, id) = lump(at, Vec3::new(2.1, 1.25, 1.7), 71);
    // whole buttresses stand forward or broke back
    let (_, step) = lump(at + Vec3::new(0.5 * at.y, 0.0, -0.3 * at.y), Vec3::new(3.0, 3.6, 2.6), 83);
    let step = 0.24 * ((step & 1023) as f32 / 1023.0 - 0.5);
    // most masses hold together, one in six is shattered
    let whole = id % 100 < 84;
    let mut m = Rng(id | 1);
    m.f();
    let mut slant = Vec3::new(m.s(), 0.45 * m.s(), m.s()) * 0.26;
    let mut out = step - b.back + 0.13 * m.s();
    if !whole {
        slant += Vec3::new(r.s(), r.s(), r.s()) * 0.22;
        out += 0.08 * r.s() - 0.05;
    }
    Heart { at, mass: if whole { id | 1 << 31 } else { own >> 1 }, own, bed: k, mid: out_of(if whole { mid } else { at }), slant, out }
}

/// How far `q` is from the wall between two hearts, on the side of `a` (m). Lumps lie flat, so
/// height counts for more.
fn wall(q: Vec3, a: Vec3, b: Vec3) -> f32 {
    const FLAT: Vec3 = Vec3::new(1.0, 2.6, 1.0);
    let (d, m) = ((a - b) * FLAT, q - (a + b) * 0.5);
    m.dot(d) / d.length().max(1e-4)
}

/// Fewer triangles where the rock is plain: the skin moves by a third of a cell at most, and its
/// rim stays put so that the squares still meet.
fn thinned(skin: Soup, h: f32) -> Soup {
    let mut sides = std::collections::HashMap::new();
    for t in skin.i.chunks_exact(3) {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            *sides.entry((a.min(b), a.max(b))).or_insert(0u8) += 1;
        }
    }
    let mut held = vec![false; skin.p.len()];
    for ((a, b), _) in sides.into_iter().filter(|(_, n)| *n != 2) {
        held[a as usize] = true;
        held[b as usize] = true;
    }
    let want = skin.i.len() / 3 / 6;
    // it stops early where nothing more can go without being seen
    coarser_held(&skin, &[want], h * 0.33, &held).pop().unwrap_or(skin)
}

/// The bank in one square of land, if there is any.
fn cook(land: &Land, at: [f32; 2], size: f32) -> Option<ScatterPrototype> {
    let h = size / CELLS;
    let n = CELLS as usize + 5;
    let xz = |i: usize| -2.0 * h + i as f32 * h;
    // the land over each column
    let mut cols = Vec::with_capacity(n * n);
    let (mut lo, mut hi, mut any) = (f32::MAX, f32::MIN, false);
    for j in 0..n {
        for i in 0..n {
            let (x, z) = (at[0] + xz(i), at[1] + xz(j));
            let s = land.slope(x, z);
            let y = land.height(x, z);
            let b = land.bare(x, z);
            if b > 0.02 {
                any = true;
                lo = lo.min(y);
                hi = hi.max(y);
            }
            cols.push((y, 1.0 / (1.0 + s[0] * s[0] + s[1] * s[1]).sqrt(), b));
        }
    }
    if !any {
        return None;
    }
    let mut g = Grid::new(Vec3::new(at[0] - 2.0 * h, lo - 0.85, at[1] - 2.0 * h), Vec3::new(at[0] + size + 2.0 * h, hi + 0.8, at[1] + size + 2.0 * h), h);
    // which blocks are there
    let (mut a, mut b) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
    let end = g.point(g.n[0] - 1, g.n[1] - 1, g.n[2] - 1);
    for c in 0..8 {
        let p = Vec3::new(if c & 1 > 0 { g.origin.x } else { end.x }, if c & 2 > 0 { g.origin.y } else { end.y }, if c & 4 > 0 { g.origin.z } else { end.z });
        let q = into(p);
        a = a.min(q);
        b = b.max(q);
    }
    let reach = 0.35;
    let first = within((a.y - reach) / BED, 0.86, 11) - 1;
    let last = within((b.y + reach) / BED, 0.86, 11) + 1;
    let beds: Vec<Bed> = (first..=last).map(bed).collect();
    let cell_of = |k: i32, v: f32| (v / beds[(k - first) as usize].wide).floor() as i32;
    // of each bed a sheet of lumps: from which cell, how many across, and the lumps
    let sheets: Vec<([i32; 2], i32, Vec<Heart>)> = (first..=last)
        .map(|k| {
            let i0 = cell_of(k, a.x - reach) - 1;
            let i1 = cell_of(k, b.x + reach) + 1;
            let j0 = cell_of(k, a.z - reach) - 1;
            let j1 = cell_of(k, b.z + reach) + 1;
            let kept = (j0..=j1).flat_map(|j| (i0..=i1).map(move |i| (i, j))).map(|(i, j)| heart(k, &beds[(k - first) as usize], i, j)).collect();
            ([i0, j0], i1 - i0 + 1, kept)
        })
        .collect();
    let (nx, ny) = (g.n[0], g.n[1]);
    let field = |p: Vec3, c: usize| -> (f32, f32) {
        let (x, z) = (c % nx, c / (nx * ny));
        let (y, tilt, bare) = cols[z.min(n - 1) * n + x.min(n - 1)];
        let land_off = (p.y - y) * tilt;
        // packed earth and rubble behind the blocks, and all there is where nothing is bare
        // (it closes over the rim of the ground, which the shader sinks behind it, or a dark gap shows)
        let rim = lerp(0.05, -0.015, smooth(0.0, 0.06, bare));
        let earth = land_off + rim + 0.475 * bare + if land_off.abs() < 0.4 { 0.07 * smooth(0.1, 0.5, bare) * fbm(p * 2.3, 3, 0.5) } else { 0.0 };
        if !(-0.75..0.75).contains(&land_off) {
            return (earth, 0.0);
        }
        let q = into(p);
        let own = within(q.y / BED, 0.86, 11);
        let mut near = [None::<Heart>; 48];
        let (mut count, mut best, mut least) = (0, 0, f32::INFINITY);
        for k in (own - 1).max(first)..=(own + 1).min(last) {
            let (i, j) = (cell_of(k, q.x), cell_of(k, q.z));
            let (from, across, all) = &sheets[(k - first) as usize];
            for (di, dj) in (-1..=1).flat_map(|i| (-1..=1).map(move |j| (i, j))) {
                let (i, j) = (i + di - from[0], j + dj - from[1]);
                if i < 0 || i >= *across || j < 0 {
                    continue;
                }
                if let Some(s) = all.get((j * across + i) as usize) {
                    let d = q - s.at;
                    let far = d.x * d.x + 2.6 * d.y * d.y + d.z * d.z;
                    if far < least {
                        (best, least) = (count, far);
                    }
                    near[count] = Some(*s);
                    count += 1;
                }
            }
        }
        let Some(me) = near[best] else { return (earth, 0.0) };
        // Each lump is cut off at its own face; between two, the one that stands further out
        // shows its side.
        let cut = |s: &Heart| land_off - lerp(-0.10, s.face(p), bare);
        let mine = cut(&me);
        let (mut inside, mut beside, mut crack) = (mine, f32::INFINITY, f32::NEG_INFINITY);
        for s in near.iter().flatten().filter(|s| s.own != me.own) {
            let d = wall(q, me.at, s.at);
            if d > 0.25 {
                continue;
            }
            let theirs = cut(s);
            inside = inside.max(theirs.min(-d));
            beside = beside.min(theirs.max(d));
            if s.mass != me.mass {
                // a quarter of the joints stands open, a few of them wide
                let v = mixed((me.own ^ s.own) as i32, 3, 5) & 1023;
                if v < 300 {
                    crack = crack.max(0.002 + 0.016 * ((v & 63) as f32 / 63.0).powi(3) - d);
                }
            } else if s.bed != me.bed {
                // the layers part here and there, a hand deep, and close again
                let open = 0.018 * noise(Vec3::new(q.x * 0.8, s.bed.max(me.bed) as f32 * 7.3, q.z * 0.8)) - 0.005;
                crack = crack.max((open - d).min(mine + 0.14));
            }
        }
        let mut rock = inside.min(beside);
        if rock.abs() < 0.12 {
            // broken faces: broad flat cuts, chips, and thin layers that stand out of the joints
            let bent = Vec3::new(noise(p * 23.0), noise(p * 23.0 + Vec3::splat(40.0)), noise(p * 23.0 + Vec3::splat(80.0)));
            let torn = 0.3 + 0.9 * smooth(-0.3, 0.35, noise(p * 3.7 + Vec3::splat(13.0)));
            let layer = noise(Vec3::new(q.x * 1.3, q.y * 34.0, q.z * 1.3)) + 0.6 * noise(Vec3::new(q.x * 3.0, q.y * 83.0, q.z * 3.0));
            let relief = 0.006 * fbm(p * 3.1 + Vec3::splat(5.0), 4, 0.55)
                - 0.26 * (scoop(q / Vec3::new(0.62, 0.40, 0.52), 5, 0.04) + 0.14)
                - torn * (0.10 * (scoop(q / Vec3::new(0.17, 0.12, 0.15) + bent * 0.05, 7, 0.06) + 0.13) + 0.045 * scoop(p / 0.05 + bent * 0.15, 77, 0.12))
                + 0.016 * layer * smooth(-0.45, 0.15, noise(p * 2.1 + Vec3::splat(57.0)))
                + 0.012;
            // never so deep that a thin bed gets holes
            rock += clamp(relief, -0.050, 0.050);
        }
        // the joints run through all of that, no wider for it
        rock = rock.max(crack);
        let earth = if earth.abs() < 0.08 {
            // crumbs of rock stick out of it
            let crumbs = (0.05 * scoop(p / 0.085 + Vec3::splat(3.0), 9, 0.27)).max(-0.012) * smooth(-0.2, 0.3, noise(p * 1.9 + Vec3::splat(77.0)));
            earth + 0.020 * fbm(p * 11.0, 4, 0.6) - crumbs
        } else {
            earth
        };
        (rock.min(earth), smooth(0.012, -0.004, rock - earth))
    };
    let all = nx * ny;
    // a coarse look first: most of the box is plain air or solid
    let m = [0, 1, 2].map(|a| g.n[a].div_ceil(4));
    let mut rough = vec![0.0f32; m[0] * m[1] * m[2]];
    layers(&mut rough, m[0] * m[1], |z, l| {
        for y in 0..m[1] {
            for x in 0..m[0] {
                let (i, j, k) = ((x * 4 + 2).min(nx - 1), (y * 4 + 2).min(ny - 1), (z * 4 + 2).min(g.n[2] - 1));
                l[y * m[0] + x] = field(g.point(i, j, k), i + nx * (j + ny * k)).0;
            }
        }
    });
    let sure = 0.09 + 4.5 * h;
    g.update(|p, i, _| {
        let d = rough[i % nx / 4 + m[0] * (i / nx % ny / 4 + m[1] * (i / all / 4))];
        if d.abs() > sure { d } else { field(p, i).0 }
    });
    let skin = nets(&g);
    if skin.i.is_empty() {
        return None;
    }
    let skin = thinned(skin, h);
    let (tight, wide) = (g.solid(0.022_f32.max(h)), g.solid(0.10));
    let vertices = skin
        .p
        .iter()
        .zip(skin.normals())
        .map(|(p, nn)| {
            let c = ((*p - g.origin) / h).round().max(Vec3::ZERO);
            let col = (c.x as usize).min(nx - 1) + (c.z as usize).min(g.n[2] - 1) * all;
            let (_, rock) = field(*p, col);
            let shut = |v: &[f32], k: f32| 1.0 - k * (g.sample_of(v, *p) - 0.5).max(0.0) * 2.0;
            let hard = cell(within(into(*p).y / BED, 0.86, 11), 29);
            ScatterVertex { pos: p.to_array(), normal: nn.to_array(), uv: [hard, rock], aux: clamp(shut(&tight, 0.9) * shut(&wide, 1.0), 0.0, 1.0) }
        })
        .collect();
    Some(ScatterPrototype { lods: vec![ScatterLod { vertices, indices: skin.i, min_px: 0.0 }], material: BANK, two_sided: false })
}

/// The bare rock within `far` metres of `eye`, on the side `look` points to. In the world as they are: put each down with no turn, scale 1.
#[must_use]
pub fn banks(land: &Land, eye: [f32; 2], look: [f32; 2], far: f32) -> Vec<ScatterPrototype> {
    let ahead = Vec3::new(look[0], 0.0, look[1]).normalize_or(Vec3::Z);
    let wide = land.cell * (land.n - 1) as f32;
    let mut todo = Vec::new();
    let mut open = Vec::new();
    let big = 10.24;
    for j in 0..(wide / big).ceil() as i32 {
        for i in 0..(wide / big).ceil() as i32 {
            open.push(([land.from[0] + i as f32 * big, land.from[1] + j as f32 * big], big));
        }
    }
    while let Some((at, size)) = open.pop() {
        let mid = Vec3::new(at[0] + size * 0.5 - eye[0], 0.0, at[1] + size * 0.5 - eye[1]);
        let gap = (mid.length() - 0.71 * size).max(0.0);
        if gap > far || mid.dot(ahead) < 0.35 * mid.length() - 0.8 * size {
            continue;
        }
        // far banks finer than their size asks for, or their joints are lost and only cubes stay
        if size > 1.3 && gap < if size > 5.0 { 3.5 } else { 1.8 } * size {
            let s = size * 0.5;
            open.extend([([at[0], at[1]], s), ([at[0] + s, at[1]], s), ([at[0], at[1] + s], s), ([at[0] + s, at[1] + s], s)]);
        } else {
            todo.push((at, size));
        }
    }
    let next = AtomicUsize::new(0);
    std::thread::scope(|t| {
        let crew: Vec<_> = (0..std::thread::available_parallelism().map_or(1, |n| n.get().min(8)))
            .map(|_| {
                t.spawn(|| {
                    let mut made = Vec::new();
                    while let Some(&(at, size)) = todo.get(next.fetch_add(1, Ordering::Relaxed)) {
                        made.extend(cook(land, at, size));
                    }
                    made
                })
            })
            .collect();
        crew.into_iter().flat_map(|c| c.join().expect("a bank cooks")).collect()
    })
}
