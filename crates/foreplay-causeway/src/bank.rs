// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The rock a cut laid open. A height field can only stretch such a bank; here it is a volume in
//! the land itself: beds of uneven thickness that run through the whole hill, split by two
//! families of joints into blocks. Blocks that lie mostly under the old surface are still there,
//! the rest fell out, so ledges, niches and overhangs come of their own accord, and one bed can
//! be followed along the road. Meshed finer the nearer it is, one piece for each square of land.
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
/// The two joint directions, on the ground.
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

/// A bed: how it splits.
#[derive(Clone, Copy)]
struct Bed {
    floor: f32,
    top: f32,
    /// Beds of one pack share their joints.
    pack: i32,
    /// Spacing of the joints (m) and where they start.
    wide: [f32; 2],
    from: [f32; 2],
    /// Soft beds crumble back under the hard ones (m).
    back: f32,
}
fn bed(k: i32) -> Bed {
    let (floor, top) = (BED * edge(k, 0.86, 11), BED * edge(k + 1, 0.86, 11));
    let mut r = Rng(mixed(k, 5, 9) | 1);
    r.f();
    let soft = r.f();
    // three or so beds split along the same joints, or it would look laid by a mason
    let pack = within(k as f32 / 3.3, 0.7, 13);
    let mut r = Rng(mixed(pack, 6, 9) | 1);
    r.f();
    let w = lerp(0.55, 1.5, r.f());
    Bed {
        pack,
        floor,
        top,
        wide: [w * lerp(0.9, 1.5, r.f()), w * lerp(0.7, 1.1, r.f())],
        from: [r.f() * 9.0, r.f() * 9.0],
        back: if soft < 0.22 { 0.24 } else { 0.16 * (soft - 0.22) },
    }
}

/// From the world to the frame of the rock: along the joints and up through the beds, which dip
/// and wave.
fn sag(x: f32, z: f32) -> f32 {
    0.07 * x - 0.045 * z + 0.35 * noise(Vec3::new(x * 0.09, 3.0, z * 0.09))
}
fn into(p: Vec3) -> Vec3 {
    let wave = |o: f32| 0.12 * noise(p * 0.7 + Vec3::splat(o)) + 0.035 * noise(p * 3.1 + Vec3::splat(o + 50.0));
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

/// Shallow bowls that meet in sharp ridges, where shells broke away. In cells.
fn scoop(q: Vec3, salt: i32) -> f32 {
    let i = q.floor();
    let f = q - i;
    let mut a = f32::INFINITY;
    for z in -1..=1 {
        for y in -1..=1 {
            for x in -1..=1 {
                let h = mixed(i.x as i32 + x, i.y as i32 + y, (i.z as i32 + z) ^ salt);
                let r = Vec3::new((h & 1023) as f32, (h >> 10 & 1023) as f32, (h >> 20 & 1023) as f32) / 1023.0;
                let d = f - Vec3::new(x as f32, y as f32, z as f32) - (Vec3::splat(0.12) + 0.76 * r);
                a = a.min(0.27 * d.length_squared() + (Vec3::new(r.y, r.z, r.x) - Vec3::splat(0.5)).dot(d) * 0.5);
            }
        }
    }
    a
}

/// One block still in its place.
#[derive(Clone, Copy)]
struct Block {
    mid: Vec3,
    half: Vec3,
    lean: Vec3,
    /// How far its corners are worn round (m).
    round: f32,
}
impl Block {
    fn off(&self, q: Vec3) -> f32 {
        let d = q - self.mid;
        let d = d + self.lean.cross(d);
        let e = d.abs() - self.half + Vec3::splat(self.round);
        e.max(Vec3::ZERO).length() + e.max_element().min(0.0) - self.round
    }
}

/// The block at a cell of the rock, if it did not fall.
fn block(land: &Land, k: i32, b: &Bed, i: i32, j: i32) -> Option<Block> {
    let salt = |a: u32| (b.pack as u32).wrapping_mul(31).wrapping_add(a);
    let at = |n: i32, a: usize| (edge(n, 0.82, salt(a as u32)) - b.from[a]) * b.wide[a];
    let (lo, hi) = (Vec3::new(at(i, 0), b.floor, at(j, 1)), Vec3::new(at(i + 1, 0), b.top, at(j + 1, 1)));
    let (mid, half) = ((lo + hi) * 0.5, (hi - lo) * 0.5);
    let mut r = Rng(mixed(k, i, j) | 1);
    r.f();
    let w = out_of(mid);
    let bare = land.bare(w.x, w.z);
    let s = land.slope(w.x, w.z);
    let deep = (w.y - land.height(w.x, w.z)) / (1.0 + s[0] * s[0] + s[1] * s[1]).sqrt();
    // it falls when more than half of it stood free, neighbours together
    if deep > 0.19 - b.back - 0.75 * (1.0 - bare) + 0.16 * noise(w * 0.9 + Vec3::splat(61.0)) + 0.05 * r.s() - 0.08 * half.x.min(half.z) || deep < -1.9 {
        return None;
    }
    // blocks settle: hairline joints, and some that stand open; half of them never parted, so
    // that what is left comes in all sizes
    let seam = |a: i32, b: i32, c: i32, of: f32| {
        let v = mixed(a, b, c) & 1023;
        if (v as f32) < 1023.0 * of { -0.03 } else { 0.002 + 0.014 * ((v & 63) as f32 / 63.0).powi(3) }
    };
    let lo = lo + Vec3::new(seam(k, i, j ^ 0x1100, 0.55), seam(k, i ^ 0x2200, j, 0.32), seam(k ^ 0x4400, i, j, 0.55));
    let hi = hi - Vec3::new(seam(k, i + 1, j ^ 0x1100, 0.55), seam(k + 1, i ^ 0x2200, j, 0.32), seam(k ^ 0x4400, i, j + 1, 0.55));
    Some(Block {
        mid: (lo + hi) * 0.5 + Vec3::new(r.s(), 0.0, r.s()) * 0.010,
        half: (hi - lo) * 0.5,
        lean: Vec3::new(r.s(), r.s(), r.s()) * 0.025,
        round: 0.010 + 0.030 * r.f() * r.f(),
    })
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
    let mut g = Grid::new(Vec3::new(at[0] - 2.0 * h, lo - 0.7, at[1] - 2.0 * h), Vec3::new(at[0] + size + 2.0 * h, hi + 0.8, at[1] + size + 2.0 * h), h);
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
    let cell_of = |k: i32, v: f32, a: usize| -> i32 {
        let b = &beds[(k - first) as usize];
        within(v / b.wide[a] + b.from[a], 0.82, (b.pack as u32).wrapping_mul(31).wrapping_add(a as u32))
    };
    // of each bed a sheet of blocks: from which cell, how many across, and the blocks
    let sheets: Vec<([i32; 2], i32, Vec<Option<Block>>)> = (first..=last)
        .map(|k| {
            let i0 = cell_of(k, a.x - reach, 0) - 1;
            let i1 = cell_of(k, b.x + reach, 0) + 1;
            let j0 = cell_of(k, a.z - reach, 1) - 1;
            let j1 = cell_of(k, b.z + reach, 1) + 1;
            let kept = (j0..=j1).flat_map(|j| (i0..=i1).map(move |i| (i, j))).map(|(i, j)| block(land, k, &beds[(k - first) as usize], i, j)).collect();
            ([i0, j0], i1 - i0 + 1, kept)
        })
        .collect();
    let (nx, ny) = (g.n[0], g.n[1]);
    let field = |p: Vec3, c: usize| -> (f32, f32) {
        let (x, z) = (c % nx, c / (nx * ny));
        let (y, tilt, bare) = cols[z.min(n - 1) * n + x.min(n - 1)];
        let land_off = (p.y - y) * tilt;
        // packed earth and rubble behind the blocks, and all there is where nothing is bare
        let earth = land_off + lerp(0.05, 0.34, bare) + if land_off.abs() < 0.4 { 0.07 * fbm(p * 2.3, 3, 0.5) } else { 0.0 };
        if !(-0.75..0.75).contains(&land_off) {
            return (earth, 0.0);
        }
        let q = into(p);
        let mut rock = 1.0f32;
        let own = within(q.y / BED, 0.86, 11);
        for k in (own - 1).max(first)..=(own + 1).min(last) {
            let b = &beds[(k - first) as usize];
            if q.y < b.floor - 0.12 || q.y > b.top + 0.12 {
                continue;
            }
            let (i, j) = (cell_of(k, q.x, 0), cell_of(k, q.z, 1));
            for di in -1..=1 {
                for dj in -1..=1 {
                    let (from, across, kept) = &sheets[(k - first) as usize];
                    let (i, j) = (i + di - from[0], j + dj - from[1]);
                    if i >= 0 && i < *across && j >= 0 {
                        if let Some(Some(b)) = kept.get((j * across + i) as usize) {
                            rock = rock.min(b.off(q));
                        }
                    }
                }
            }
        }
        // and what stood out furthest broke off across the bed; by the road nothing stands out
        let out = 0.12 + 0.22 * noise(p * 1.3 + Vec3::splat(23.0)) + 0.04 * noise(p * 4.3);
        rock = rock.max(land_off - lerp(-0.10, out, bare));
        if rock.abs() < 0.10 {
            // broken faces: broad waves, shells, and thin layers that stand out of the joints
            let bent = Vec3::new(noise(p * 23.0), noise(p * 23.0 + Vec3::splat(40.0)), noise(p * 23.0 + Vec3::splat(80.0)));
            let torn = 0.3 + 0.9 * smooth(-0.3, 0.35, noise(p * 3.7 + Vec3::splat(13.0)));
            let layer = noise(Vec3::new(q.x * 1.3, q.y * 34.0, q.z * 1.3)) + 0.6 * noise(Vec3::new(q.x * 3.0, q.y * 83.0, q.z * 3.0));
            let relief = 0.034 * fbm(p * 3.1 + Vec3::splat(5.0), 4, 0.55)
                - torn * (0.10 * scoop(p / 0.15 + bent * 0.2, 7) + 0.045 * scoop(p / 0.05 + bent * 0.25, 77))
                + 0.016 * layer * smooth(-0.45, 0.15, noise(p * 2.1 + Vec3::splat(57.0)))
                + 0.012;
            // never so deep that a thin bed gets holes
            rock += clamp(relief, -0.040, 0.040);
        }
        let earth = if earth.abs() < 0.08 {
            // crumbs of rock stick out of it
            let crumbs = (0.05 * scoop(p / 0.085 + Vec3::splat(3.0), 9)).max(-0.012) * smooth(-0.2, 0.3, noise(p * 1.9 + Vec3::splat(77.0)));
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
