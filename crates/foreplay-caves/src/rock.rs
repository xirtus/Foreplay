// SPDX-License-Identifier: MPL-2.0
//! The rock around the hollow: beds cut by joints into blocks. Blocks over open air fall out,
//! the ones above them follow, and what is left has the ledges and flat ceilings of real caves.

use bevy_math::Vec3;
use foreplay_quarry::noise::{Rng, cell, noise, smooth};

use crate::space::{Here, Space};
use crate::spec::{CaveKind, CaveSpec};

/// Beds and joints, and which blocks are gone.
pub struct Blocks {
    /// Unit axes: along both joint sets, and up through the beds.
    axes: [Vec3; 3],
    origin: Vec3,
    /// Bottom of each bed, rising.
    beds: Vec<f32>,
    pub hard: Vec<f32>,
    step: [f32; 2],
    n: [usize; 3],
    gone: Vec<bool>,
    salt: u32,
    /// Middle and size of each block that fell from above the route's level.
    pub fallen: Vec<(Vec3, Vec3)>,
}

/// Where a point sits in its block.
struct Seat {
    i: [isize; 3],
    /// Distance to the low and high face on each axis.
    lo: [f32; 3],
    hi: [f32; 3],
}

impl Blocks {
    pub fn new(spec: &CaveSpec, space: &Space, lo: Vec3, hi: Vec3) -> Self {
        let mut r = Rng::new(spec.seed ^ 0xB10C);
        let up = spec.bed_up.normalize();
        let a = r.range(0.0, std::f32::consts::PI);
        let side = Vec3::new(libm::cosf(a), 0.0, libm::sinf(a));
        let u = (side - up * side.dot(up)).normalize();
        // the second joint set crosses the first at not quite a right angle
        let v0 = up.cross(u);
        let v = (v0 + u * r.range(-0.22, 0.22)).normalize();
        let axes = [u, v, up];
        let mid = (lo + hi) * 0.5;
        let reach = (hi - lo).length() * 0.5 + 1.0;
        let mut beds = vec![-reach];
        let mut hard = Vec::new();
        while *beds.last().expect("one") < reach {
            // a few thick beds, many thin ones
            let t = spec.bed * (0.30 + 1.5 * r.f() * r.f() + 0.35 * r.f());
            let low = *beds.last().expect("one");
            let own = r.f();
            // in the land's layers a bed keeps its layer's hardness and stops at its top
            let next = spec
                .layers
                .partition_point(|l| l.base - mid.dot(up) <= low + 1.0e-3);
            let end = spec
                .layers
                .get(next)
                .map_or(f32::MAX, |l| l.base - mid.dot(up));
            beds.push((low + t).min(end));
            hard.push(next.checked_sub(1).map_or(own, |i| spec.layers[i].hard));
        }
        let wide = match spec.kind {
            CaveKind::LavaTube => 1.3,
            _ => 1.9,
        };
        let step = [
            spec.bed * wide * r.range(0.9, 1.25),
            spec.bed * wide * r.range(0.65, 1.0),
        ];
        let n = [
            (2.0 * reach / step[0]) as usize + 2,
            (2.0 * reach / step[1]) as usize + 2,
            hard.len(),
        ];
        let mut b = Self {
            axes,
            origin: mid,
            beds,
            hard,
            step,
            n,
            gone: vec![false; n[0] * n[1] * n[2]],
            salt: (spec.seed as u32) ^ (spec.seed >> 32) as u32,
            fallen: Vec::new(),
        };
        if spec.breakdown > 0.0 {
            b.fall(spec, space, lo, hi, &mut r);
        }
        b
    }

    fn fall(&mut self, spec: &CaveSpec, space: &Space, lo: Vec3, hi: Vec3, r: &mut Rng) {
        let [nx, ny, nz] = self.n;
        let mut air = vec![f32::NEG_INFINITY; self.gone.len()];
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let c = self.middle([i, j, k]);
                    let m = Vec3::splat(1.0);
                    if c.cmplt(lo - m).any() || c.cmpgt(hi + m).any() {
                        continue;
                    }
                    let h = space.at(c);
                    let id = i + nx * (j + ny * k);
                    air[id] = h.vault + spec.bed * 0.35 * r.s();
                    self.gone[id] = air[id] > 0.0;
                }
            }
        }
        // Undermined blocks drop, a storey at a time. Tall domes stop when the span gets small.
        for storey in 0..3 {
            for k in 1..nz {
                for j in 1..ny - 1 {
                    for i in 1..nx - 1 {
                        let id = i + nx * (j + ny * k);
                        let below = id - nx * ny;
                        if self.gone[id] || !self.gone[below] || air[id] < -1.6 * spec.bed - 0.4 {
                            continue;
                        }
                        let held = [below - 1, below + 1, below - nx, below + nx]
                            .iter()
                            .filter(|q| !self.gone[**q])
                            .count();
                        let odds =
                            spec.breakdown * (0.75 - 0.22 * held as f32) / (1.0 + storey as f32);
                        if r.f() < odds {
                            self.gone[id] = true;
                            let s = self.size([i, j, k]);
                            let c = self.middle([i, j, k]);
                            self.fallen.push((c, s));
                        }
                    }
                }
            }
        }
    }

    fn edge(&self, axis: usize, i: isize, bed: usize) -> f32 {
        let salt = self.salt.wrapping_add(bed as u32 * 31 + axis as u32 * 977);
        let w = 0.42 * (cell(i as i32, salt) - 0.5);
        let shift = cell(bed as i32, self.salt.wrapping_add(axis as u32 * 53));
        let half = self.n[axis] as f32 * 0.5;
        (i as f32 + w + shift - half) * self.step[axis]
    }
    fn size(&self, i: [usize; 3]) -> Vec3 {
        let e =
            |a: usize| self.edge(a, i[a] as isize + 1, i[2]) - self.edge(a, i[a] as isize, i[2]);
        Vec3::new(e(0), e(1), self.beds[i[2] + 1] - self.beds[i[2]])
    }
    fn middle(&self, i: [usize; 3]) -> Vec3 {
        let e = |a: usize| {
            0.5 * (self.edge(a, i[a] as isize + 1, i[2]) + self.edge(a, i[a] as isize, i[2]))
        };
        let z = 0.5 * (self.beds[i[2]] + self.beds[i[2] + 1]);
        self.origin + self.frame([e(0), e(1), z])
    }
    /// From block coordinates to a direction in the world; the axes are not square.
    fn frame(&self, c: [f32; 3]) -> Vec3 {
        let [u, v, up] = self.axes;
        let k = u.dot(v);
        // coordinates are heights over the faces, so solve for the point with those heights
        let d = 1.0 / (1.0 - k * k);
        u * ((c[0] - k * c[1]) * d) + v * ((c[1] - k * c[0]) * d) + up * c[2]
    }
    #[inline]
    fn edge_with_shift(&self, axis: usize, i: isize, bed: usize, shift: f32) -> f32 {
        let salt = self.salt.wrapping_add(bed as u32 * 31 + axis as u32 * 977);
        let w = 0.42 * (cell(i as i32, salt) - 0.5);
        let half = self.n[axis] as f32 * 0.5;
        (i as f32 + w + shift - half) * self.step[axis]
    }
    fn seat(&self, p: Vec3) -> Seat {
        let q = p - self.origin;
        let c = self.axes.map(|a| q.dot(a));
        let k = self
            .beds
            .partition_point(|b| *b <= c[2])
            .clamp(1, self.hard.len())
            - 1;
        let mut s = Seat {
            i: [0, 0, k as isize],
            lo: [0.0, 0.0, c[2] - self.beds[k]],
            hi: [0.0, 0.0, self.beds[k + 1] - c[2]],
        };
        for (a, &ca) in c.iter().enumerate().take(2) {
            let shift = cell(k as i32, self.salt.wrapping_add(a as u32 * 53));
            let mut i = (ca / self.step[a] - shift + self.n[a] as f32 * 0.5).floor() as isize;
            let mut e0 = self.edge_with_shift(a, i, k, shift);
            let mut e1 = self.edge_with_shift(a, i + 1, k, shift);
            if ca < e0 {
                i -= 1;
                e1 = e0;
                e0 = self.edge_with_shift(a, i, k, shift);
            } else if ca >= e1 {
                i += 1;
                e0 = e1;
                e1 = self.edge_with_shift(a, i + 1, k, shift);
            }
            s.i[a] = i;
            s.lo[a] = ca - e0;
            s.hi[a] = e1 - ca;
        }
        s
    }
    fn is_gone(&self, i: [isize; 3]) -> bool {
        if (0..3).any(|a| i[a] < 0 || i[a] >= self.n[a] as isize) {
            return false;
        }
        self.gone[i[0] as usize + self.n[0] * (i[1] as usize + self.n[1] * i[2] as usize)]
    }

    /// Air left by missing blocks at `p`: positive in the gap, negative in standing rock.
    pub fn air(&self, p: Vec3) -> f32 {
        let s = self.seat(p);
        let here = self.is_gone(s.i);
        let mut d = 1.2f32;
        for a in 0..3 {
            for (step, gap) in [(-1, s.lo[a]), (1, s.hi[a])] {
                if gap >= d {
                    continue;
                }
                let mut q = s.i;
                q[a] += step;
                // the next bed has joints of its own: look up the block that is really there
                let there = if a == 2 {
                    let to = p + self.axes[2] * (step as f32 * (gap + 0.01));
                    self.is_gone(self.seat(to).i)
                } else {
                    self.is_gone(q)
                };
                if there != here {
                    d = gap;
                }
            }
        }
        if here { d } else { -d }
    }

    /// Hardness of the bed, distance to the nearest parting between beds, and to a joint.
    pub fn bed(&self, p: Vec3) -> (f32, f32, f32) {
        let s = self.seat(p);
        let joint = s.lo[0].min(s.hi[0]).min(s.lo[1]).min(s.hi[1]);
        (self.hard[s.i[2] as usize], s.lo[2].min(s.hi[2]), joint)
    }
}

/// Air with the rock's own character: ledges, notches, pockets, tool marks.
pub struct Walls<'a> {
    pub spec: &'a CaveSpec,
    pub blocks: &'a Blocks,
    pub off: Vec3,
}

impl Walls<'_> {
    /// Turns the plain hollow `vault` at `p` into the wall that the rock would show.
    pub fn at(&self, p: Vec3, here: &Here) -> f32 {
        let vault = here.vault;
        let q = p + self.off;
        let warp = Vec3::new(
            noise(q * 0.8),
            noise(q * 0.8 + Vec3::splat(31.0)),
            noise(q * 0.8 + Vec3::splat(67.0)),
        );
        let bent = p + warp * 0.10;
        let (hard, part, joint) = self.blocks.bed(bent);
        let h = self.spec.cell;
        match self.spec.kind {
            CaveKind::Karst => {
                // soft beds dissolve back, partings open to notches
                let mut d = vault + (0.5 - hard) * 0.34;
                d += 0.13 * smooth(0.10, 0.0, part);
                d += 0.10 * smooth(0.10, 0.0, joint) * smooth(-0.1, 0.4, noise(q * 0.6));
                // pockets left by slow water, and the marks of faster water
                d += 0.42 * smooth(0.12, 0.62, noise(q * 0.95 + Vec3::splat(5.0)));
                if vault.abs() < 0.9 {
                    d += 0.045 * scallop(q * 2.6);
                }
                d += 0.07 * noise(q * 2.3) + 0.03 * noise(q * 5.1);
                self.broken(bent, q, vault, d)
            }
            CaveKind::LavaTube => {
                // the lava left a line at every level it stood at, and drips that ran and froze
                let tide = noise(Vec3::new(q.x * 0.35, q.y * 3.1, q.z * 0.35));
                let tide2 = noise(Vec3::new(q.x * 0.9, q.y * 8.5, q.z * 0.9));
                let lining = vault
                    + 0.11 * tide
                    + 0.05 * tide2
                    + 0.07 * noise(q * 1.7)
                    + 0.05 * noise(q * 3.4)
                    + 0.03 * noise(q * 7.0);
                // runs that crept down the wall and froze, side by side
                let run = noise(Vec3::new(q.x * 5.5, q.y * 0.8, q.z * 5.5));
                let on = smooth(-0.10, 0.40, noise(q * 0.55 + Vec3::splat(19.0)));
                let lining = lining - 0.075 * on * run.max(-0.2);
                // where the lining peeled off, the rough rock behind it shows
                let peel = smooth(0.18, 0.30, noise(q * 0.7 + Vec3::splat(47.0)));
                let lining = if peel > 0.0 && vault.abs() < 0.8 {
                    lining + peel * (0.13 + 0.10 * facet(q * 3.1) + 0.06 * facet(q * 6.5))
                } else {
                    lining
                };
                self.broken(bent, q, vault, lining)
            }
            CaveKind::Slot => {
                // thin beds of old dunes stand out by a finger's width
                let up = self.spec.bed_up.normalize();
                let lay = p.dot(up) + 0.35 * noise(q * 0.35) + 0.05 * noise(q * 1.1);
                let thin = noise(Vec3::new(lay * 5.5, 2.0, 7.0))
                    + 0.6 * noise(Vec3::new(lay * 13.0, 4.0, 1.0));
                vault + 0.045 * thin + 0.05 * (0.5 - hard) + 0.10 * noise(q * 0.9)
            }
            CaveKind::Hewn => {
                let blast = here.blast;
                let pick = if blast < 1.0 {
                    // the rock broke past the line in big flat faces, and the pick squared up the rest
                    vault
                        + 0.15 * facet(q * 1.05 + Vec3::splat(11.0))
                        + 0.13 * facet(q * 2.6)
                        + 0.07 * facet(q * 5.6 + Vec3::splat(3.0))
                        + 0.05 * noise(q * 0.7)
                } else {
                    0.0
                };
                let shot = if blast > 0.0 {
                    // Blasting opens the joints the rock already has: flat faces that all look the
                    // same few ways, stepping from one to the next. Along the drill holes it broke
                    // to the line.
                    let a = &self.blocks.axes;
                    let j = Vec3::new(q.dot(a[0]), q.dot(a[1]) * 0.75, q.dot(a[2]) * 1.35);
                    let near = smooth(1.2, 0.5, vault.abs());
                    // detail too fine for the cells would come out as lumps
                    let held = |per_metre: f32| smooth(0.75, 0.45, h * per_metre);
                    let free = 1.0 - 0.72 * here.trim;
                    let mut d = vault + 0.05 * noise(q * 0.7) + 0.05 * (1.0 - here.trim);
                    if near > 0.0 {
                        let big = split(j * 1.05 + Vec3::splat(11.0));
                        let mid = split(Vec3::new(j.y, j.z, j.x) * 2.5);
                        let small = split(Vec3::new(j.z, j.x, j.y) * 6.3 + Vec3::splat(3.0));
                        let chips = split(j * 14.0);
                        let crumbs = smooth(-0.35, 0.25, noise(q * 0.9 + Vec3::splat(27.0)));
                        // some seams let whole slabs go
                        let slab = split(j * Vec3::new(0.8, 0.8, 2.2) + Vec3::splat(51.0));
                        d += near
                            * (0.50 * free * big
                                + 0.34 * free * smooth(0.02, 0.10, slab) * 0.5
                                + 0.26 * (0.45 + 0.10 * free) * mid
                                + 0.13 * (0.45 + 0.55 * crumbs) * small * (0.4 + 0.6 * held(6.3))
                                + 0.045 * (0.3 + 0.7 * crumbs) * chips * held(14.0)
                                // no face is smooth: the break tore around the grain
                                + 0.030 * noise(q * 6.1 + Vec3::splat(17.0)) * held(6.1)
                                + 0.022 * noise(q * 12.7) * held(12.7));
                    }
                    d.max(here.drill)
                } else {
                    0.0
                };
                let d = pick + (shot - pick) * blast;
                self.broken(bent, q, vault, d)
            }
        }
        .max(-40.0 * h)
    }

    /// Blends worn rock and rock that broke into blocks.
    fn broken(&self, bent: Vec3, q: Vec3, vault: f32, worn: f32) -> f32 {
        let b = self.spec.breakdown;
        if b <= 0.0 || vault < -3.0 {
            return worn;
        }
        let n = 0.5 + 0.75 * noise(q * 0.17 + Vec3::splat(90.0)) + 0.15 * noise(q * 0.6);
        let zone = smooth(1.05 - b - 0.10, 1.05 - b + 0.14, n);
        if zone <= 0.0 {
            return worn;
        }
        let mut rough = 0.035 * noise(q * 2.9) + 0.018 * noise(q * 7.0);
        if self.spec.kind == CaveKind::LavaTube && vault > -2.0 && vault < 0.8 {
            rough += 0.12 * facet(q * 2.2 + Vec3::splat(5.0)) + 0.08 * facet(q * 5.0);
        }
        let block = self.blocks.air(bent) + rough;
        worn + (block - worn) * zone
    }
}

/// Shallow cups with sharp rims between them, 0..1.
fn scallop(p: Vec3) -> f32 {
    let f = p.floor();
    let r0 = p - f;
    let dx2: [f32; 3] = [-1.0, 0.0, 1.0].map(|o| {
        let d = r0.x - o;
        let m = (d - 1.0).max(-d).max(0.0);
        m * m
    });
    let dy2: [f32; 3] = [-1.0, 0.0, 1.0].map(|o| {
        let d = r0.y - o;
        let m = (d - 1.0).max(-d).max(0.0);
        m * m
    });
    let dz2: [f32; 3] = [-1.0, 0.0, 1.0].map(|o| {
        let d = r0.z - o;
        let m = (d - 1.0).max(-d).max(0.0);
        m * m
    });
    let mut best = 1.2f32;
    for (kz, &az) in dz2.iter().enumerate() {
        if az >= best {
            continue;
        }
        let cz = f.z + (kz as f32 - 1.0);
        for (ky, &ay) in dy2.iter().enumerate() {
            let ayz = az + ay;
            if ayz >= best {
                continue;
            }
            let cy = f.y + (ky as f32 - 1.0);
            for (kx, &ax) in dx2.iter().enumerate() {
                if ayz + ax >= best {
                    continue;
                }
                let c = Vec3::new(f.x + (kx as f32 - 1.0), cy, cz);
                best = best.min(c.distance_squared(p - jitter(c)));
            }
        }
    }
    1.0 - best
}

fn jitter(c: Vec3) -> Vec3 {
    let (x, y, z) = (c.x as i32, c.y as i32, c.z as i32);
    let s = (y as u32).wrapping_mul(7919) ^ (z as u32).wrapping_mul(104_729);
    Vec3::new(cell(x, s), cell(x, s ^ 0x5bd1), cell(x, s ^ 0xa3c5))
}

/// Broken faces: random heights at the corners of a lattice of tetrahedra, joined by flat cuts, so
/// every face is truly flat and meets the next in a crisp edge. -0.5..0.5.
fn split(p: Vec3) -> f32 {
    let q = p + Vec3::splat((p.x + p.y + p.z) / 3.0);
    let i = q.floor();
    let f = q - i;
    let at = |c: Vec3| {
        let s = (c.y as i32 as u32).wrapping_mul(7919) ^ (c.z as i32 as u32).wrapping_mul(104_729);
        cell(c.x as i32, s) - 0.5
    };
    // 3-compare sorting network matching descending `total_cmp`.
    let mut x0 = (f.x, Vec3::X);
    let mut x1 = (f.y, Vec3::Y);
    let mut x2 = (f.z, Vec3::Z);
    if x1.0.total_cmp(&x0.0).is_gt() {
        std::mem::swap(&mut x0, &mut x1);
    }
    if x2.0.total_cmp(&x1.0).is_gt() {
        std::mem::swap(&mut x1, &mut x2);
    }
    if x1.0.total_cmp(&x0.0).is_gt() {
        std::mem::swap(&mut x0, &mut x1);
    }
    let ((a, u), (b, v), (c, _)) = (x0, x1, x2);
    at(i) * (1.0 - a) + at(i + u) * (a - b) + at(i + u + v) * (b - c) + at(i + Vec3::ONE) * c
}

/// Flat facets, each tilted its own way, as a pick leaves them, with worn edges between them.
/// About -0.5..0.5.
fn facet(p: Vec3) -> f32 {
    const LIMIT: f32 = 0.2303;
    let f = p.floor();
    let r0 = p - f;
    let dx2: [f32; 3] = [-1.0, 0.0, 1.0].map(|o| {
        let d = r0.x - o;
        let m = (d - 1.0).max(-d).max(0.0);
        m * m
    });
    let dy2: [f32; 3] = [-1.0, 0.0, 1.0].map(|o| {
        let d = r0.y - o;
        let m = (d - 1.0).max(-d).max(0.0);
        m * m
    });
    let dz2: [f32; 3] = [-1.0, 0.0, 1.0].map(|o| {
        let d = r0.z - o;
        let m = (d - 1.0).max(-d).max(0.0);
        m * m
    });
    let (mut sum, mut all) = (0.0f32, 1.0e-9f32);
    for (kz, &az) in dz2.iter().enumerate() {
        if az > LIMIT {
            continue;
        }
        let cz = f.z + (kz as f32 - 1.0);
        for (ky, &ay) in dy2.iter().enumerate() {
            let ayz = az + ay;
            if ayz > LIMIT {
                continue;
            }
            let cy = f.y + (ky as f32 - 1.0);
            for (kx, &ax) in dx2.iter().enumerate() {
                if ayz + ax > LIMIT {
                    continue;
                }
                let c = Vec3::new(f.x + (kx as f32 - 1.0), cy, cz);
                let j = jitter(c);
                let d = p - c - j;
                let d2 = d.length_squared();
                if d2 > LIMIT {
                    continue;
                }
                let w = libm::expf(-60.0 * d2);
                if w < 1.0e-6 {
                    continue;
                }
                let tilt = jitter(c + Vec3::splat(77.0)) - Vec3::splat(0.5);
                sum += w * (d.dot(tilt) * 1.3 + 0.5 * (j.x - 0.5));
                all += w;
            }
        }
    }
    sum / all
}
