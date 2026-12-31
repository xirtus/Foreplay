// SPDX-License-Identifier: MPL-2.0
//! Corals, grown by habit: branching colonies tip by tip, massive ones as swelling domes.

use bevy_math::{Vec2, Vec3};
use foreplay_quarry::grid::{Grid, layers};
use foreplay_quarry::noise::{Rng, cell, fbm, noise, smooth};
use foreplay_quarry::{GroundGrid, Lod, Vertex, seat};

use crate::piece::{Piece, Surroundings, distances, fill_voids, finish};
use crate::twig::{Habit, Node, grow};

/// The corals of the set. The number is `Piece::kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum Coral {
    /// Thickets of round branches with pale tips.
    Staghorn = 10,
    /// A flat crown on one stalk, bristling with short branchlets.
    Table = 11,
    /// A dome with winding valleys.
    Brain = 12,
    /// A net in one plane, set across the current. It sways: bend it by `uv.x`.
    SeaFan = 13,
    /// Swelling lumps grown into one mound, smooth from afar.
    Boulder = 14,
    /// Thin whorled plates in tiers.
    Plate = 15,
    /// Stout blunt fingers and pillars.
    Pillar = 16,
    /// A soft feathery plume. It sways like the fan.
    Plume = 17,
    /// A cluster of open tubes; a sponge, not a coral.
    TubeSponge = 18,
    /// A ribbed barrel with a deep mouth; a sponge as well.
    BarrelSponge = 19,
}

impl Coral {
    pub const ALL: [Self; 10] = [
        Self::Staghorn,
        Self::Table,
        Self::Brain,
        Self::SeaFan,
        Self::Boulder,
        Self::Plate,
        Self::Pillar,
        Self::Plume,
        Self::TubeSponge,
        Self::BarrelSponge,
    ];

    /// Whether the current bends it, by `uv.x`.
    #[must_use]
    pub fn sways(self) -> bool {
        matches!(self, Self::SeaFan | Self::Plume)
    }

    /// A usual size for a grown colony, metres.
    #[must_use]
    pub fn usual_size(self) -> Vec3 {
        match self {
            Self::Staghorn => Vec3::new(1.1, 0.60, 1.0),
            Self::Table => Vec3::new(1.5, 0.55, 1.4),
            Self::Brain => Vec3::new(0.80, 0.55, 0.75),
            Self::SeaFan => Vec3::new(0.95, 0.85, 0.12),
            Self::Boulder => Vec3::new(1.2, 0.80, 1.1),
            Self::Plate => Vec3::new(1.1, 0.60, 1.0),
            Self::Pillar => Vec3::new(0.80, 0.95, 0.75),
            Self::Plume => Vec3::new(0.55, 0.80, 0.50),
            Self::TubeSponge => Vec3::new(0.50, 0.65, 0.45),
            Self::BarrelSponge => Vec3::new(0.80, 0.95, 0.80),
        }
    }
}

/// A coral to grow. Metres; y is up and it stands on y = 0.
///
/// `uv.x` of its vertices is 1 at a growing end and 0 where the coral is old, and in a sea fan or plume
/// the way from its root, 0, to its far edge, 1: bend it by that.
#[derive(Clone, Debug, PartialEq)]
pub struct CoralSpec {
    pub coral: Coral,
    pub seed: u64,
    /// Full size along x, y, z.
    pub size: Vec3,
    /// Grid cells along the longest side.
    pub cells: u32,
    /// Triangles of each level of detail, falling.
    pub triangles: [usize; 4],
}

impl CoralSpec {
    #[must_use]
    pub fn new(coral: Coral, size: Vec3, seed: u64) -> Self {
        Self {
            coral,
            seed,
            size,
            cells: match coral {
                Coral::Staghorn => 128,
                Coral::Table => 300,
                Coral::Plate | Coral::TubeSponge => 224,
                _ => 160,
            },
            triangles: match coral {
                Coral::Table | Coral::Staghorn | Coral::SeaFan | Coral::Plume => {
                    [60_000, 10_000, 1_800, 260]
                }
                _ => [30_000, 6_000, 1_200, 200],
            },
        }
    }

    /// # Errors
    /// When a number is not finite or out of its range.
    pub fn check(&self) -> Result<(), String> {
        for s in self.size.to_array() {
            if !(0.02..=8.0).contains(&s) {
                return Err(format!("size must be 0.02 to 8, not {s}"));
            }
        }
        if !(32..=512).contains(&self.cells) {
            return Err(format!("cells must be 32 to 512, not {}", self.cells));
        }
        if self.triangles.windows(2).any(|w| w[0] <= w[1]) || self.triangles[3] < 60 {
            return Err("triangles must fall, and end at 60 or more".into());
        }
        Ok(())
    }
}

/// Grow a coral.
///
/// # Errors
/// When the spec is out of range.
pub fn coral(spec: &CoralSpec) -> Result<Piece, String> {
    spec.check()?;
    let mut r = Rng::new(spec.seed ^ (spec.coral as u64) << 40);
    Ok(match spec.coral {
        Coral::Staghorn => staghorn(spec, &mut r),
        Coral::Table => table(spec, &mut r),
        Coral::Brain | Coral::Boulder => brain(spec, &mut r),
        Coral::Plate => plate(spec, &mut r),
        Coral::Pillar => pillar(spec, &mut r),
        Coral::Plume => plume(spec, &mut r),
        Coral::TubeSponge => tube_sponge(spec, &mut r),
        Coral::BarrelSponge => barrel(spec, &mut r),
        Coral::SeaFan => fan(spec, &mut r),
    })
}

/// The smaller of two distances, melted together over `k`.
fn melt(a: f32, b: f32, k: f32) -> f32 {
    let e = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - e * e * k * 0.25
}

/// Squared distance to the nearest of one scattered point in each unit cell.
fn lumps(p: Vec3) -> f32 {
    let c = p.floor();
    let f = p - c;
    let hash_at = |q: Vec3| {
        let i = (q.x as i32)
            .wrapping_mul(73_856_093)
            .wrapping_add((q.y as i32).wrapping_mul(19_349_663))
            .wrapping_add((q.z as i32).wrapping_mul(83_492_791));
        Vec3::new(cell(i, 1), cell(i, 2), cell(i, 3))
    };
    let mut near = f.distance_squared(hash_at(c));
    let axis_min = |o: i32, fk: f32| match o {
        -1 => fk,
        1 => 1.0 - fk,
        _ => 0.0,
    };
    for oz in -1..=1 {
        let dz = axis_min(oz, f.z);
        let dz2 = dz * dz;
        if dz2 >= near {
            continue;
        }
        for oy in -1..=1 {
            let dy = axis_min(oy, f.y);
            let dyz2 = dz2 + dy * dy;
            if dyz2 >= near {
                continue;
            }
            for ox in -1..=1 {
                if ox == 0 && oy == 0 && oz == 0 {
                    continue;
                }
                let dx = axis_min(ox, f.x);
                if dyz2 + dx * dx >= near {
                    continue;
                }
                let q = c + Vec3::new(ox as f32, oy as f32, oz as f32);
                near = near.min(p.distance_squared(q + hash_at(q)));
            }
        }
    }
    near
}

/// Which way a point lies round the middle, as a place in noise.
fn round_about(x: f32, z: f32) -> Vec3 {
    Vec3::new(x, 0.0, z).normalize_or(Vec3::X)
}

/// A grid that branches are drawn into, each cell knowing how far from the root it is.
struct Canvas {
    g: Grid,
    way: Vec<f32>,
}

impl Canvas {
    fn new(lo: Vec3, hi: Vec3, h: f32) -> Self {
        let mut g = Grid::new(lo, hi, h);
        g.v.fill(1.0);
        let way = vec![0.0; g.v.len()];
        Self { g, way }
    }
    /// A round cone from `a` to `b`, melted into what is there over `blend` metres.
    fn cone(&mut self, a: (Vec3, f32, f32), b: (Vec3, f32, f32), blend: f32) {
        let g = &mut self.g;
        let pad = a.1.max(b.1) + blend + 3.0 * g.h;
        let (lo, hi) = (a.0.min(b.0) - pad, a.0.max(b.0) + pad);
        let k =
            |v: f32, i: usize| ((v - g.origin[i]) / g.h).clamp(0.0, (g.n[i] - 1) as f32) as usize;
        let (x0, x1, y0, y1, z0, z1) = (
            k(lo.x, 0),
            k(hi.x, 0),
            k(lo.y, 1),
            k(hi.y, 1),
            k(lo.z, 2),
            k(hi.z, 2),
        );
        let ab = b.0 - a.0;
        let inv_l = 1.0 / ab.length_squared().max(1e-12);
        let dr = b.1 - a.1;
        let dw = b.2 - a.2;
        let [nx, ny, _] = g.n;
        let h = g.h;
        let origin = g.origin;
        for z in z0..=z1 {
            let pz = origin.z + z as f32 * h;
            let zb = z * ny * nx;
            for y in y0..=y1 {
                let py = origin.y + y as f32 * h;
                let row = zb + y * nx;
                for x in x0..=x1 {
                    let p = Vec3::new(origin.x + x as f32 * h, py, pz);
                    let pa = p - a.0;
                    let t = (pa.dot(ab) * inv_l).clamp(0.0, 1.0);
                    let d = (pa - ab * t).length() - (a.1 + dr * t);
                    if d > pad {
                        continue;
                    }
                    let i = row + x;
                    if d < g.v[i] {
                        self.way[i] = a.2 + dw * t;
                    }
                    let e = (blend - (d - g.v[i]).abs()).max(0.0) / blend;
                    g.v[i] = g.v[i].min(d) - e * e * blend * 0.25;
                }
            }
        }
    }
    fn tree(&mut self, nodes: &[Node], far: f32, blend: f32) {
        for (i, n) in nodes.iter().enumerate() {
            let q = nodes[n.parent];
            if n.parent != i {
                self.cone((q.p, q.r, q.way / far), (n.p, n.r, n.way / far), blend);
            }
        }
    }
    fn done(mut self, spec: &CoralSpec) -> Piece {
        fill_voids(&mut self.g);
        self.g.keep_largest();
        self.g.close();
        finish(&self.g, spec.coral as u32, &spec.triangles, true, &|p| {
            self.g.sample_of(&self.way, p)
        })
    }
}

fn farthest(nodes: &[Node]) -> f32 {
    nodes.iter().fold(1e-6, |a, n| a.max(n.way))
}

fn staghorn(spec: &CoralSpec, r: &mut Rng) -> Piece {
    let s = spec.size;
    let half = 0.5 * s;
    let h = s.max_element() * 1.04 / spec.cells as f32;
    // branches are as thick in a small colony as in a large one, down to a point
    let k = (s.max_element() / 0.9).clamp(0.25, 1.15);
    let off = r.offset();
    let inside = move |p: Vec3| {
        let e = Vec3::new(p.x / half.x, p.y / s.y, p.z / half.z);
        let bay = 0.90 + 0.30 * noise(p * (2.6 / s.x) + off);
        p.y > -0.03 && e.length() < bay
    };
    let n = 9;
    let roots: Vec<(Vec3, Vec3)> = (0..n)
        .map(|i| {
            let a = (i as f32 + 0.5 * r.f()) * 2.399_963;
            let e = ((i as f32 + 0.3) / n as f32).sqrt() * 0.52;
            let out = Vec3::new(libm::cosf(a), 0.0, libm::sinf(a));
            let p = Vec3::new(out.x * e * half.x, -0.02, out.z * e * half.z);
            (p, (out * (0.25 + 1.5 * e) + Vec3::Y).normalize())
        })
        .collect();
    let habit = Habit {
        step: 0.012 * k,
        fork: (0.06 * k, 0.13 * k),
        angle: (0.70, 1.15),
        light: 0.055,
        wander: 0.12,
        crowd: 0.12,
        apart: 0.050 * k,
        join: false,
        most: 9_000,
    };
    let mut nodes = grow(&habit, &roots, &inside, &|_, d| d, r);
    for n in &mut nodes {
        let thick = (n.tips as f32).powf(0.20);
        // a growing end is slender
        let slim = 0.62 + 0.38 * smooth(0.0, 0.07 * k, n.end);
        n.r = (0.0076 * k * thick).min(0.0150 * k) * slim;
    }
    let mut c = Canvas::new(
        Vec3::new(-half.x, -0.03, -half.z) * 1.12 - Vec3::splat(5.0 * h),
        Vec3::new(half.x, s.y, half.z) * 1.12 + Vec3::splat(5.0 * h),
        h,
    );
    c.tree(&nodes, 1.0, 0.010 * k);
    let mut branches = lines(&nodes, |n| 1.0 - (n.end / (0.16 * k)).min(1.0));
    // old dead foot that holds the thicket together
    for w in roots.windows(2) {
        branches.push(vec![
            (w[0].0, 0.018 * k, 0.0),
            (w[0].0.lerp(w[1].0, 0.5) - Vec3::Y * 0.004, 0.013 * k, 0.0),
            (w[1].0, 0.016 * k, 0.0),
        ]);
    }
    blunt(&mut branches);
    let knob = r.offset();
    c.g.close();
    let air = distances(&c.g);
    let round = Surroundings::new(&c.g, &air, s.max_element());
    let lods = tubes(
        &branches,
        &spec.triangles,
        &[10, 6, 4, 3],
        &[1, 2, 4, 7],
        &|p| 0.16 * noise(p * (75.0 / k) + knob) + 0.12 * noise(p * (170.0 / k) + knob),
        &|p, n, own| round.vertex(p, n, own),
    );
    let (footprint, top) = seat(&c.g, s.max_element());
    Piece {
        kind: spec.coral as u32,
        reach: nodes.iter().fold(0.0f32, |a, n| a.max(n.p.length())) + 0.02,
        lods,
        footprint,
        top,
        solid: air,
    }
}

fn table(spec: &CoralSpec, r: &mut Rng) -> Piece {
    let s = spec.size;
    let half = 0.5 * s;
    let h = s.max_element() * 1.04 / spec.cells as f32;
    let k = (s.max_element() / 1.2).clamp(0.3, 1.2);
    let off = r.offset();
    let stalk = Vec3::new(r.s() * 0.10 * s.x, 0.0, r.s() * 0.10 * s.z);
    let deck = s.y * 0.80;
    let rim = move |p: Vec3| {
        let e = Vec2::new(p.x / half.x, p.z / half.z);
        let a = Vec3::new(e.x, 0.0, e.y).normalize_or(Vec3::X);
        e.length() / (0.90 + 0.22 * noise(a * 1.3 + off) + 0.07 * noise(a * 5.0 + off))
    };
    // the deck is a shallow saucer that ripples
    let height = move |p: Vec3| {
        let e = rim(p);
        deck - 0.10 * s.y * (1.0 - e * e)
            + 0.09 * s.y * noise(p * Vec3::new(3.1, 0.0, 3.1) / s.x + off * 0.7)
    };
    let hub = Vec3::new(stalk.x, height(stalk), stalk.z);
    let roots: Vec<(Vec3, Vec3)> = (0..11)
        .map(|i| {
            let a = i as f32 / 11.0 * std::f32::consts::TAU + 0.3 * r.s();
            let d = Vec3::new(libm::cosf(a), 0.0, libm::sinf(a));
            (hub + d * 0.03 * k, d)
        })
        .collect();
    let habit = Habit {
        step: 0.014 * k,
        fork: (0.030 * k, 0.070 * k),
        angle: (0.45, 0.85),
        light: 0.0,
        wander: 0.12,
        crowd: 0.16,
        apart: 0.030 * k,
        join: false,
        most: 9_000,
    };
    let into = move |p: Vec3, d: Vec3| {
        let d = Vec3::new(d.x, 0.0, d.z).normalize_or(Vec3::X);
        let q = p + d * 0.01;
        d + Vec3::Y * ((height(q) - p.y) * 60.0).clamp(-0.7, 0.7)
    };
    let mut nodes = grow(&habit, &roots, &|p| rim(p) < 1.0, &into, r);
    let far = farthest(&nodes);
    for n in &mut nodes {
        n.r = (0.0046 * k * (n.tips as f32).powf(0.24)).min(0.013 * k);
    }
    let mut c = Canvas::new(
        Vec3::new(-half.x, -0.02, -half.z) * 1.10 - Vec3::splat(5.0 * h),
        Vec3::new(half.x * 1.10, s.y * 1.02, half.z * 1.10) + Vec3::splat(6.0 * h),
        h,
    );
    c.tree(&nodes, far, 0.012 * k);
    // Upright branchlets, longest where the deck is old, leaning out near its rim.
    let mut bristles: Vec<Line> = Vec::new();
    for n in nodes.iter().filter(|n| n.way > 0.02 * k) {
        for _ in 0..2 + usize::from(r.f() < 0.6) {
            let side = r.dir() * Vec3::new(1.0, 0.0, 1.0) * 0.017 * k;
            let out = Vec3::new(n.p.x - hub.x, 0.0, n.p.z - hub.z).normalize_or(Vec3::X);
            let e = rim(n.p);
            let up = (Vec3::Y + out * 0.75 * e * e * e + r.dir() * 0.30).normalize();
            let l = k * r.range(0.016, 0.036) * (1.0 - 0.35 * e * e);
            let a = n.p + side;
            let w = k * r.range(0.0050, 0.0068);
            bristles.push(vec![
                (a - up * 0.004 * k, w * 1.15, 0.30),
                (a + up * l, w * 0.50, r.range(0.86, 1.0)),
            ]);
        }
    }
    // The old middle of the deck has filled up, and the stalk flares into it.
    let web = 0.0085 * k;
    let foot = Vec3::new(stalk.x * 0.6, 0.0, stalk.z * 0.6);
    let bulge = r.offset();
    let old = c.g.clone();
    c.g.update(|p, i, d| {
        let e = rim(p);
        let y = p.y - height(p);
        let gap = 0.010 * k * noise(p * 26.0 + bulge);
        let plate = (y + 0.004 * k).abs() - web * smooth(1.0, 0.72, e) - 0.003 + gap;
        let plate = plate.max((e - 0.93) * half.x.min(half.z));
        let t = (p.y / hub.y).clamp(0.0, 1.0);
        let m = foot.lerp(hub, t) * Vec3::new(1.0, 0.0, 1.0);
        let thick = 0.050 * s.x * (1.0 + 2.2 * t.powi(5) + 0.9 * smooth(0.35, 0.0, t));
        let trunk = (Vec3::new(p.x, 0.0, p.z) - m).length() - thick
            + 0.55 * thick * fbm(p * (7.0 / s.x) + bulge, 4, 0.55);
        let trunk = trunk.max(p.y - hub.y).max(-p.y - 0.02);
        let v = melt(melt(d, plate, 0.012 * k), trunk, 0.05 * s.y);
        if v < 0.02 { v } else { old.v[i].min(v) }
    });
    // the deck is youngest at its rim
    let [nx, ny, nz] = c.g.n;
    let h_g = c.g.h;
    let o_g = c.g.origin;
    for z in 0..nz {
        let pz = o_g.z + z as f32 * h_g;
        let zb = z * ny * nx;
        for y in 0..ny {
            let py = o_g.y + y as f32 * h_g;
            let base_w = 0.30 * smooth(0.45, 0.8, py / deck);
            let row = &mut c.way[zb + y * nx..zb + (y + 1) * nx];
            for (x, w) in row.iter_mut().enumerate() {
                let p = Vec3::new(o_g.x + x as f32 * h_g, py, pz);
                *w = base_w + 0.62 * smooth(0.90, 1.0, rim(p));
            }
        }
    }
    let spikes = spec.triangles.map(|t| if t < 600 { 0 } else { t * 5 / 6 });
    let deck_only = CoralSpec {
        triangles: std::array::from_fn(|i| spec.triangles[i] - spikes[i]),
        ..spec.clone()
    };
    let mut piece = c.done(&deck_only);
    // little light finds its way down between the branchlets
    for v in piece.lods.iter_mut().flat_map(|l| &mut l.vertices) {
        let shut = 0.60 * smooth(0.2, 0.7, v.normal[1]) * smooth(0.6, 0.8, v.pos[1] / deck);
        v.uv[1] *= 1.0 - shut;
        v.aux *= 1.0 - shut;
    }
    let round = Surroundings::new(&piece.solid, &piece.solid, s.max_element());
    let more = tubes(
        &bristles,
        &spikes,
        &[3, 3, 3, 3],
        &[1, 2, 2, 2],
        &|_| 0.0,
        &|p, n, own| round.vertex(p, n, own),
    );
    for (l, m) in piece.lods.iter_mut().zip(more) {
        let base = l.vertices.len() as u32;
        l.vertices.extend(m.vertices);
        l.indices.extend(m.indices.iter().map(|i| i + base));
    }
    piece
}

fn brain(spec: &CoralSpec, r: &mut Rng) -> Piece {
    let s = spec.size;
    let half = 0.5 * s;
    let l = s.max_element();
    let h = l * 1.06 / spec.cells as f32;
    let off = r.offset();
    // two or three domes that have grown into one
    let mut domes = vec![(
        Vec3::new(0.0, 0.40 * s.y, 0.0),
        Vec3::new(0.95 * half.x, 0.60 * s.y, 0.95 * half.z),
    )];
    let lumpy = spec.coral == Coral::Boulder;
    let more = if lumpy { 7 } else { (r.f() * 3.0) as usize };
    for _ in 0..more {
        let a = r.f() * std::f32::consts::TAU;
        let e = r.range(0.45, 0.70);
        let k = r.range(0.30, 0.62);
        domes.push((
            Vec3::new(
                libm::cosf(a) * e * half.x,
                0.36 * s.y,
                libm::sinf(a) * e * half.z,
            ),
            Vec3::new(k * half.x, k * s.y * 0.75, k * half.z),
        ));
    }
    let mut g = Grid::new(
        Vec3::new(-half.x, -0.05 * s.y, -half.z) * 1.1 - Vec3::splat(4.0 * h),
        Vec3::new(half.x, s.y, half.z) * 1.1 + Vec3::splat(4.0 * h),
        h,
    );
    g.update(|p, _, _| {
        let q = p + Vec3::new(
            noise(p * (2.4 / l) + off),
            noise(p * (2.4 / l) + off + 30.0),
            noise(p * (2.4 / l) + off + 60.0),
        ) * (0.10 * l);
        let mut d = f32::INFINITY;
        for (c, a) in &domes {
            // the rim curls in to a narrower foot
            let e = (q - *c) / *a;
            let e = Vec3::new(e.x, if e.y < 0.0 { e.y * 1.15 } else { e.y }, e.z);
            let v = (e.length() - 1.0) * a.min_element();
            d = if d.is_finite() {
                melt(d, v, 0.05 * l)
            } else {
                v
            };
        }
        // dead foot on the rock
        let foot = (Vec2::new(q.x / half.x, q.z / half.z).length() - 0.60) * half.x.min(half.z);
        let foot = foot.max(p.y - 0.4 * s.y) + 0.03 * l * fbm(p * (9.0 / l) + off, 3, 0.55);
        let swell = if lumpy {
            // domes the size of a fist, each with smaller ones, and creases between them
            let q = p + off * 0.01;
            0.17 * l * (0.32 - lumps(q * (7.0 / l))) + 0.032 * l * (0.32 - lumps(q * (18.0 / l)))
        } else {
            0.0
        };
        d.min(foot) + 0.010 * l * noise(p * (8.0 / l) + off) - swell
    });
    fill_voids(&mut g);
    g.keep_largest();
    g.close();
    // the living skin ends where the dome curls under
    finish(&g, spec.coral as u32, &spec.triangles, false, &|p| {
        smooth(0.10, 0.26, p.y / s.y + 0.05 * noise(p * (12.0 / l) + off))
    })
}

fn fan(spec: &CoralSpec, r: &mut Rng) -> Piece {
    let s = spec.size;
    let k = (s.x.max(s.y) / 0.9).clamp(0.2, 1.6);
    let off = r.offset();
    // it stands in a gently curved sheet
    let sheet = move |p: Vec3| {
        let u = p.x / s.x;
        s.z * (1.1 * (u * u - 0.08)
            + 0.55 * noise(Vec3::new(p.x * 1.6 / s.x, p.y * 1.6 / s.y, 0.0) + off))
            * smooth(0.0, 0.25 * s.y, p.y)
    };
    let inside = move |p: Vec3| {
        let c = Vec2::new(p.x / (0.5 * s.x), (p.y - 0.50 * s.y) / (0.50 * s.y));
        let a = c.normalize_or(Vec2::Y);
        let edge = 0.90
            + 0.20 * noise(Vec3::new(a.x, a.y, 0.0) * 1.7 + off)
            + 0.08 * noise(Vec3::new(a.x, a.y, 0.0) * 7.0 + off);
        // its lowest side branches stay clear of the sand
        let clear = p.y > 0.07 * s.y || p.x.abs() < 0.035 * s.x;
        clear && c.length() < edge || p.y < 0.12 * s.y && p.x.abs() < 0.12 * s.x
    };
    let habit = Habit {
        step: 0.0085 * k,
        fork: (0.009 * k, 0.020 * k),
        angle: (0.70, 1.25),
        light: 0.0,
        wander: 0.10,
        crowd: 0.05,
        apart: 0.0105 * k,
        join: true,
        most: 16_000,
    };
    let into = move |p: Vec3, d: Vec3| {
        let d = Vec3::new(d.x, d.y, 0.0).normalize_or(Vec3::Y);
        // ribs run away from the root
        let away = Vec3::new(
            p.x,
            p.y + s.y * (0.06 - 0.16 * smooth(0.06, 0.30, p.y / s.y)),
            0.0,
        )
        .normalize_or(Vec3::Y);
        let d = (d + away * 0.16).normalize_or(away);
        let q = p + d * 0.01;
        d + Vec3::Z * ((sheet(q) - p.z) * 80.0).clamp(-0.8, 0.8)
    };
    let mut roots = vec![(Vec3::ZERO, Vec3::Y)];
    for i in 0..2 {
        let a = (i as f32 - 0.5) * 1.1 + 0.1 * r.s();
        let d = Vec3::new(libm::sinf(a), libm::cosf(a), 0.0);
        roots.push((d * 0.016 * k * (1.0 + i as f32 * 0.4), d));
    }
    let mut nodes = grow(&habit, &roots, &inside, &into, r);
    let far = farthest(&nodes);
    for n in &mut nodes {
        n.r = (0.00078 * k * (n.tips as f32).powf(0.40)).min(0.010 * k);
    }
    let knot = r.offset();
    let mut net = lines(&nodes, |n| n.way / far);
    net.extend(links(&nodes, 1.9 * habit.apart, 0.00080 * k, far, r));
    let lods = tubes(
        &net,
        &spec.triangles,
        &[7, 4, 3, 3],
        &[1, 2, 4, 6],
        &|p| 0.25 * noise(p * (120.0 / k) + knot),
        &|p, n, own| Vertex {
            pos: p.to_array(),
            normal: n.to_array(),
            uv: [own.min(1.0), 0.5 + 0.5 * n.y.max(0.0)],
            aux: 1.0,
        },
    );
    // a net stops nothing but a hand: only its middle is solid
    let h = s.max_element() / 28.0;
    let mut g = Grid::new(
        Vec3::new(-0.5 * s.x, 0.0, -0.5 * s.z) - Vec3::splat(4.0 * h),
        Vec3::new(0.5 * s.x, s.y, 0.5 * s.z) + Vec3::splat(4.0 * h),
        h,
    );
    g.v.fill(s.max_element());
    g.update(|p, _, _| {
        nodes
            .iter()
            .step_by(3)
            .fold(f32::INFINITY, |a, n| a.min(p.distance_squared(n.p)))
            .sqrt()
            - 0.6 * h
    });
    let (footprint, top): (GroundGrid, GroundGrid) = seat(&g, s.max_element());
    Piece {
        kind: spec.coral as u32,
        reach: nodes.iter().fold(0.0f32, |a, n| a.max(n.p.length())),
        lods,
        footprint,
        top,
        solid: g,
    }
}

/// A branch: place, radius and `uv.x` of its points, from its foot to its end.
type Line = Vec<(Vec3, f32, f32)>;

/// Each branch from its fork to its end, the strongest child going on.
fn lines(nodes: &[Node], own: impl Fn(&Node) -> f32) -> Vec<Line> {
    let mut child = vec![usize::MAX; nodes.len()];
    for (i, n) in nodes.iter().enumerate() {
        let k = n.parent;
        if k != i && (child[k] == usize::MAX || nodes[child[k]].tips < n.tips) {
            child[k] = i;
        }
    }
    let mut out = Vec::new();
    for (i, n) in nodes.iter().enumerate() {
        if n.parent != i && child[n.parent] == i {
            continue;
        }
        let mut l = Line::new();
        if n.parent != i {
            // it starts inside its parent, a little flared
            let q = nodes[n.parent];
            l.push((q.p, (n.r * 1.25).min(q.r), own(&q)));
        }
        let mut at = i;
        while at != usize::MAX {
            l.push((nodes[at].p, nodes[at].r, own(&nodes[at])));
            at = child[at];
        }
        if l.len() > 1 {
            out.push(l);
        }
    }
    out
}

/// Branches as tubes, `sides` of them round at each level. Further levels keep the strongest
/// branches, thickened so that the colony still covers as much of the water behind it.
fn tubes(
    lines: &[Line],
    targets: &[usize],
    sides: &[usize],
    skips: &[usize],
    rough: &(dyn Fn(Vec3) -> f32 + Sync),
    dress: &(dyn Fn(Vec3, Vec3, f32) -> Vertex + Sync),
) -> Vec<Lod> {
    let shade = |l: &Line| {
        l.windows(2)
            .map(|w| w[0].0.distance(w[1].0) * 2.0 * w[1].1)
            .sum::<f32>()
    };
    let mut order: Vec<&Line> = lines.iter().collect();
    order.sort_by(|a, b| shade(b).total_cmp(&shade(a)));
    let all: f32 = lines.iter().map(shade).sum();
    let widest = lines.iter().flatten().fold(0.0f32, |a, p| a.max(p.1));
    targets
        .iter()
        .zip(sides.iter().zip(skips))
        .map(|(target, (sides, skip))| {
            // a thread needs fewer sides than a stem
            let round = |l: &Line| {
                let r = l.iter().fold(0.0f32, |a, p| a.max(p.1));
                ((*sides as f32 * (r / widest).powf(0.7)).ceil() as usize).clamp(3, *sides)
            };
            // pick the branches first, to know how much is lost
            let (mut kept, mut count) = (0.0, 0);
            let mut picked = Vec::new();
            for l in &order {
                let s = round(l);
                let cost = 2 * s * (l.len() - 1).div_ceil(*skip) + 2 * (s - 2);
                if count + cost > *target {
                    continue;
                }
                count += cost;
                kept += shade(l);
                picked.push((*l, s));
            }
            // close by, a thinned coral is better than a swollen one
            let most = if *skip == 1 {
                1.2
            } else {
                1.5 + 0.4 * *skip as f32
            };
            let fat = (all / f32::max(kept, 1e-9)).clamp(1.0, most);
            let mut skin: Vec<(Vec3, Vec3, f32)> = Vec::new();
            let mut indices = Vec::new();
            for (l, sides) in picked {
                let mut line: Line = l.iter().copied().step_by(*skip).collect();
                if (l.len() - 1) % skip != 0 {
                    line.push(l[l.len() - 1]);
                }
                let first = skin.len() as u32;
                let mut u = Vec3::Z;
                for (k, (p, r, own)) in line.iter().enumerate() {
                    let t = (line[(k + 1).min(line.len() - 1)].0 - line[k.saturating_sub(1)].0)
                        .normalize_or(Vec3::Y);
                    u = (u - t * u.dot(t)).normalize_or(t.any_orthonormal_vector());
                    let w = t.cross(u);
                    // the skin of a tapering twig looks outward along it, its end most of all
                    let (a, b) = (line[k.saturating_sub(1)], line[(k + 1).min(line.len() - 1)]);
                    let lean = if k + 1 == line.len() {
                        1.3
                    } else {
                        ((a.1 - b.1) / a.0.distance(b.0).max(1e-6)).clamp(-0.5, 1.3)
                    };
                    for s in 0..sides {
                        let a = s as f32 / sides as f32 * std::f32::consts::TAU;
                        let d = u * libm::cosf(a) + w * libm::sinf(a);
                        let q = *p + d * *r * fat;
                        skin.push((q + d * *r * rough(q), (d + t * lean).normalize(), *own));
                    }
                }
                let s = sides as u32;
                let rings = line.len() as u32;
                for k in 0..rings - 1 {
                    for a in 0..s {
                        let b = (a + 1) % s;
                        let v = |k: u32, a: u32| first + k * s + a;
                        indices.extend([v(k, a), v(k, b), v(k + 1, a)]);
                        indices.extend([v(k, b), v(k + 1, b), v(k + 1, a)]);
                    }
                }
                let last = first + (rings - 1) * s;
                for a in 1..s - 1 {
                    indices.extend([first, first + a + 1, first + a]);
                    indices.extend([last, last + a, last + a + 1]);
                }
            }
            let mut vertices = vec![Vertex::default(); skin.len()];
            layers(&mut vertices, 1, |i, v| {
                let (p, n, own) = skin[i];
                v[0] = dress(p, n, own);
            });
            Lod { vertices, indices }
        })
        .collect()
}

/// Cross threads that tie neighbouring branches into a net.
fn links(nodes: &[Node], reach: f32, thick: f32, far: f32, r: &mut Rng) -> Vec<Line> {
    let cell = |p: Vec3| (p / reach).floor().to_array().map(|v| v as i32);
    let mut near = std::collections::HashMap::<[i32; 3], Vec<usize>>::new();
    for (i, n) in nodes.iter().enumerate() {
        near.entry(cell(n.p)).or_default().push(i);
    }
    let mut out = Vec::new();
    for (i, n) in nodes.iter().enumerate() {
        if r.f() > 0.55 || n.way < 0.12 * far {
            continue;
        }
        // to its right only, so that a gap is not crossed twice
        let c = cell(n.p);
        let mut best = (reach, usize::MAX);
        for k in 0..27 {
            let q = [c[0] + k % 3 - 1, c[1] + k / 3 % 3 - 1, c[2] + k / 9 - 1];
            for &j in near.get(&q).into_iter().flatten() {
                let e = nodes[j].p - n.p;
                let d = e.length();
                if e.x > 0.35 * d && d > 0.3 * reach && d < best.0 && nodes[j].parent != i {
                    best = (d, j);
                }
            }
        }
        if best.1 != usize::MAX {
            let q = nodes[best.1];
            out.push(vec![
                (n.p, thick, n.way / far),
                (q.p, thick * r.range(0.8, 1.2), q.way / far),
            ]);
        }
    }
    out
}

/// Round off growing ends, so that a tube does not stop like a pipe.
fn blunt(lines: &mut [Line]) {
    for l in lines {
        let (p, r, own) = l[l.len() - 1];
        let t = (p - l[l.len() - 2].0).normalize_or(Vec3::Y);
        l.push((p + t * r * 0.75, r * 0.72, own));
        l.push((p + t * r * 1.05, r * 0.25, own));
    }
}

fn plate(spec: &CoralSpec, r: &mut Rng) -> Piece {
    let s = spec.size;
    let half = 0.5 * s;
    let l = s.max_element();
    let h = l * 1.08 / spec.cells as f32;
    let off = r.offset();
    struct Whorl {
        at: Vec3,
        wide: f32,
        lean: Vec3,
        off: Vec3,
    }
    let count = 7;
    let whorls: Vec<Whorl> = (0..count)
        .map(|i| {
            // each stands over the last, turned by a golden angle, smaller towards the top
            let t = (i as f32 + 0.5 * r.f()) / count as f32;
            let a = i as f32 * 2.399_963 + r.s() * 0.4;
            let out = Vec3::new(libm::cosf(a), 0.0, libm::sinf(a));
            let wide = half.x.min(half.z) * (0.74 - 0.34 * t);
            Whorl {
                at: Vec3::new(
                    out.x * 0.36 * half.x,
                    s.y * (0.10 + 0.74 * t),
                    out.z * 0.36 * half.z,
                ),
                wide,
                lean: (Vec3::Y - out * r.range(0.10, 0.34)).normalize(),
                off: r.offset(),
            }
        })
        .collect();
    let thick = (0.0075f32).max(1.25 * h);
    let mut g = Grid::new(
        Vec3::new(-half.x, -0.02, -half.z) * 1.12 - Vec3::splat(4.0 * h),
        Vec3::new(half.x * 1.12, s.y * 1.1, half.z * 1.12) + Vec3::splat(4.0 * h),
        h,
    );
    let mut way = vec![0.0f32; g.v.len()];
    let edge = |w: &Whorl, p: Vec3| {
        let q = p - w.at;
        let y = q.dot(w.lean);
        let e = q - w.lean * y;
        let a = round_about(e.x, e.z);
        let lobes = 0.84 + 0.30 * noise(a * 1.4 + w.off) + 0.13 * noise(a * 4.5 + w.off);
        (e.length() / (w.wide * lobes), y)
    };
    let sheet = |w: &Whorl, p: Vec3| {
        let (e, y) = edge(w, p);
        // a shallow cup with a waving rim
        let cup = w.wide * (0.34 * e * e - 0.10)
            + 0.16 * w.wide * e * noise(p * (4.2 / l) + w.off)
            + 0.05 * w.wide * e * noise(p * (13.0 / l) + w.off);
        let body = ((y - cup).abs() - thick * (1.35 - 0.55 * e.min(1.0))) * 0.80;
        body.max((e - 1.0) * w.wide * 0.8)
    };
    g.update(|p, _, _| {
        let mut d = f32::INFINITY;
        for w in &whorls {
            let v = sheet(w, p);
            d = if d.is_finite() { melt(d, v, 0.012) } else { v };
        }
        let t = (p.y / (0.80 * s.y)).clamp(0.0, 1.0);
        let stem = Vec2::new(p.x, p.z).length() - l * (0.15 - 0.09 * t)
            + 0.03 * l * fbm(p * (6.0 / l) + off, 3, 0.5);
        let d = melt(d, stem.max(p.y - 0.82 * s.y), 0.04 * l);
        d + 0.0016 * fbm(p * 60.0 + off, 2, 0.5)
    });
    let place = g.clone();
    layers(&mut way, 1, |i, v| {
        let p = place.place(i);
        // the rim of whichever plate this is
        v[0] = whorls
            .iter()
            .filter(|w| sheet(w, p) < 2.5 * h)
            .map(|w| edge(w, p).0)
            .fold(0.0, f32::max)
            .min(1.0);
    });
    let c = Canvas { g, way };
    c.done(spec)
}

fn pillar(spec: &CoralSpec, r: &mut Rng) -> Piece {
    let s = spec.size;
    let half = 0.5 * s;
    let l = s.max_element();
    let h = l * 1.06 / spec.cells as f32;
    let off = r.offset();
    let mut c = Canvas::new(
        Vec3::new(-half.x, -0.03, -half.z) * 1.15 - Vec3::splat(5.0 * h),
        Vec3::new(half.x * 1.15, s.y * 1.05, half.z * 1.15) + Vec3::splat(5.0 * h),
        h,
    );
    let n = 15;
    for i in 0..n {
        let a = i as f32 * 2.399_963 + 0.4 * r.s();
        let e = ((i as f32 + 0.4) / n as f32).sqrt() * 0.78;
        let foot = Vec3::new(
            libm::cosf(a) * e * half.x,
            -0.02,
            libm::sinf(a) * e * half.z,
        );
        // tallest in the middle, leaning out
        let tall = s.y * (1.0 - 0.62 * e * e) * r.range(0.62, 0.96);
        let fat = l * r.range(0.042, 0.062);
        let mut p = foot;
        let mut d = (Vec3::Y + foot * (0.55 / l) + r.dir() * 0.10).normalize();
        let steps = 7;
        for k in 0..steps {
            let q = p + d * (tall / steps as f32);
            let t = |k: usize| k as f32 / steps as f32;
            // swollen near the top, like a club
            let w = |t: f32| {
                fat * (0.78 + 0.34 * smooth(0.2, 0.9, t)) * (1.0 + 0.10 * libm::sinf(t * 9.0 + a))
            };
            c.cone((p, w(t(k)), t(k)), (q, w(t(k + 1)), t(k + 1)), 0.030 * l);
            if k > 2 && r.f() < 0.22 {
                let side = (d + r.dir() * 0.9).normalize();
                c.cone(
                    (q, fat * 0.85, t(k + 1)),
                    (q + side * tall * 0.16, fat * 0.72, 1.0),
                    0.022 * l,
                );
            }
            p = q;
            d = (d + r.dir() * 0.10 + Vec3::Y * 0.05).normalize();
        }
    }
    let crust = r.offset();
    c.g.update(|p, _, d| {
        let y = p.y / s.y;
        let mound = (Vec3::new(p.x / half.x, y * 3.2, p.z / half.z).length() - 0.84) * 0.25 * l;
        let v = melt(d, mound.max(-p.y - 0.03), 0.05 * l);
        if v.abs() > 0.05 * l {
            return v;
        }
        v + 0.010 * l * noise(p * (11.0 / l) + off)
            + 0.004 * l * fbm(p * (34.0 / l) + crust, 2, 0.5)
    });
    c.done(spec)
}

fn plume(spec: &CoralSpec, r: &mut Rng) -> Piece {
    let s = spec.size;
    let k = (s.y / 0.8).clamp(0.2, 1.6);
    let mut out: Vec<Line> = Vec::new();
    let n = 9;
    let mut ends = Vec::new();
    for i in 0..n {
        let a = i as f32 * 2.399_963 + 0.5 * r.s();
        let away = Vec3::new(libm::cosf(a), 0.0, libm::sinf(a));
        let e = (i as f32 / n as f32).sqrt();
        let tall = s.y * (1.0 - 0.34 * e) * r.range(0.82, 1.0);
        let steps = 56;
        let step = tall / steps as f32;
        let mut p = away * 0.012 * k * e;
        let mut d = (Vec3::Y + away * 0.95 * e).normalize();
        let mut stem = Line::new();
        // the feather lies in a plane that slowly turns
        let mut side = d.cross(r.dir()).normalize_or(Vec3::X);
        let phase = r.offset();
        for j in 0..=steps {
            let t = j as f32 / steps as f32;
            stem.push((p, 0.0052 * k * (1.0 - 0.72 * t) + 0.0008 * k, t));
            side = (side - d * side.dot(d)).normalize_or(d.any_orthonormal_vector());
            if t > 0.16 {
                // two rows of barbs, longest in the lower half
                let long = 0.155
                    * k
                    * libm::sinf(std::f32::consts::PI * (0.12 + 0.86 * t)).max(0.08)
                    * r.range(0.8, 1.15);
                for sign in [-1.0, 1.0] {
                    let mut q = p + d * step * (0.25 * sign + 0.25);
                    let mut v = (side * sign + d * 0.75 + r.dir() * 0.10).normalize();
                    let mut barb = Line::new();
                    for m in 0..=5 {
                        let u = m as f32 / 5.0;
                        barb.push((q, k * (0.0016 - 0.0008 * u), (t + 0.14 * u).min(1.0)));
                        // they arch up and droop at the ends
                        v = (v + d * 0.10 - Vec3::Y * 0.34 * u).normalize();
                        q += v * long / 5.0;
                    }
                    out.push(barb);
                }
            }
            let w = Vec3::new(
                noise(p * (3.0 / s.y) + phase),
                0.0,
                noise(p * (3.0 / s.y) + phase + Vec3::splat(20.0)),
            );
            d = (d + Vec3::Y * 0.045 + w * 0.09).normalize();
            p += d * step;
        }
        ends.push(stem.clone());
        out.push(stem);
    }
    let knot = r.offset();
    // light falls through it, a little less near the root
    let lods = tubes(
        &out,
        &spec.triangles,
        &[8, 5, 3, 3],
        &[1, 2, 3, 5],
        &|p| 0.30 * noise(p * (260.0 / k) + knot),
        &|p, n, own| Vertex {
            pos: p.to_array(),
            normal: n.to_array(),
            uv: [own.min(1.0), 0.35 + 0.30 * own + 0.35 * n.y.max(0.0)],
            aux: 0.65 + 0.35 * own,
        },
    );
    let h = s.max_element() / 28.0;
    let mut g = Grid::new(
        Vec3::new(-0.5 * s.x, 0.0, -0.5 * s.z) - Vec3::splat(4.0 * h),
        Vec3::new(0.5 * s.x, s.y, 0.5 * s.z) + Vec3::splat(4.0 * h),
        h,
    );
    g.update(|p, _, _| {
        ends.iter()
            .flatten()
            .fold(f32::INFINITY, |a, n| a.min(p.distance_squared(n.0)))
            .sqrt()
            - 0.6 * h
    });
    let (footprint, top) = seat(&g, s.max_element());
    Piece {
        kind: spec.coral as u32,
        reach: out
            .iter()
            .flatten()
            .fold(0.0f32, |a, n| a.max(n.0.length())),
        lods,
        footprint,
        top,
        solid: g,
    }
}

fn tube_sponge(spec: &CoralSpec, r: &mut Rng) -> Piece {
    let s = spec.size;
    let half = 0.5 * s;
    let l = s.max_element();
    let h = l * 1.06 / spec.cells as f32;
    let lo = Vec3::new(-half.x, -0.03, -half.z) * 1.15 - Vec3::splat(5.0 * h);
    let hi = Vec3::new(half.x * 1.15, s.y * 1.05, half.z * 1.15) + Vec3::splat(5.0 * h);
    let mut wall = Canvas::new(lo, hi, h);
    let mut hollow = Canvas::new(lo, hi, h);
    let n = 9;
    for i in 0..n {
        let a = i as f32 * 2.399_963 + 0.5 * r.s();
        let e = ((i as f32 + 0.2) / n as f32).sqrt() * 0.52;
        let foot = Vec3::new(libm::cosf(a) * e * half.x, 0.0, libm::sinf(a) * e * half.z);
        let tall = s.y * (1.0 - 0.75 * e) * r.range(0.66, 0.98);
        let fat = l * r.range(0.044, 0.062);
        let mut d = (Vec3::Y + foot * (1.5 / l) + r.dir() * 0.12).normalize();
        let mut p = foot;
        let steps = 8;
        for k in 0..steps {
            let q = p + d * tall / steps as f32;
            let t = |k: usize| k as f32 / steps as f32;
            let w =
                |t: f32| fat * (0.62 + 0.46 * smooth(0.0, 0.55, t) - 0.10 * smooth(0.8, 1.0, t));
            wall.cone((p, w(t(k)), t(k)), (q, w(t(k + 1)), t(k + 1)), 0.014 * l);
            if k >= 2 {
                let mouth = if k + 1 == steps { q + d * fat * 1.4 } else { q };
                hollow.cone(
                    (p, w(t(k)) * 0.66, 0.0),
                    (mouth, w(t(k + 1)) * 0.70, 0.0),
                    0.004 * l,
                );
            }
            p = q;
            d = (d + r.dir() * 0.09 + Vec3::Y * 0.07).normalize();
        }
    }
    let off = r.offset();
    let gone = hollow.g;
    wall.g.update(|p, i, d| {
        if d > 0.06 * l && p.y > 0.2 * s.y {
            return d;
        }
        // lengthwise folds and little knobs
        let folds = 0.010 * l * noise(p * Vec3::new(17.0, 3.5, 17.0) / l + off)
            + 0.005 * l * noise(p * (34.0 / l) + off);
        let foot = Vec3::new(p.x / half.x, p.y / (0.13 * s.y), p.z / half.z);
        let foot = (foot.length() - 0.80 + 0.30 * noise(p * (5.0 / l) + off)) * 0.13 * s.y;
        melt(d + folds, foot.max(-p.y - 0.03), 0.035 * l).max(-gone.v[i])
    });
    wall.done(spec)
}

fn barrel(spec: &CoralSpec, r: &mut Rng) -> Piece {
    let s = spec.size;
    let half = 0.5 * s;
    let l = s.max_element();
    let h = l * 1.06 / spec.cells as f32;
    let off = r.offset();
    let lean = Vec3::new(r.s(), 0.0, r.s()) * 0.10;
    let mut g = Grid::new(
        Vec3::new(-half.x, -0.03, -half.z) * 1.18 - Vec3::splat(4.0 * h),
        Vec3::new(half.x * 1.18, s.y * 1.06, half.z * 1.18) + Vec3::splat(4.0 * h),
        h,
    );
    let ribs = 11.0 + (r.f() * 7.0).floor();
    g.update(|p, _, _| {
        let t = p.y / s.y;
        let q = p - lean * p.y;
        let q = q + Vec3::new(
            noise(p * (2.2 / l) + off),
            0.0,
            noise(p * (2.2 / l) + off + 30.0),
        ) * 0.05
            * l;
        let e = Vec2::new(q.x / half.x, q.z / half.z).length();
        let a = libm::atan2f(q.z, q.x);
        // ribs that wander, fork and break up into knobs
        let turn = a * ribs + 2.4 * noise(p * (4.0 / l) + off);
        let rib = (0.5 + 0.5 * libm::sinf(turn)).sqrt();
        let broken = 0.55 + 0.75 * noise(Vec3::new(p.x, p.y * 1.9, p.z) * (13.0 / l) + off);
        let out = 0.56 + 0.32 * smooth(-0.05, 0.62, t) - 0.10 * smooth(0.72, 1.0, t);
        let r = half.x.min(half.z);
        let skin = (e - out) * r - 0.050 * l * (rib - 0.5) * broken.clamp(0.1, 1.3);
        let rim = p.y - s.y * (0.95 + 0.06 * noise(round_about(q.x, q.z) * 2.5 + off));
        let mouth =
            (out - 0.26 - 0.05 * (1.0 - t)) * r - e * r + 0.012 * l * noise(p * (15.0 / l) + off);
        let deep = 0.22 * s.y - p.y;
        let body = skin.max(rim).max(-p.y - 0.03);
        let d = body.max(mouth.min(-deep));
        d + 0.004 * l * fbm(p * (38.0 / l) + off, 2, 0.5)
    });
    fill_voids(&mut g);
    g.keep_largest();
    g.close();
    finish(&g, spec.coral as u32, &spec.triangles, false, &|p| {
        (p.y / s.y).clamp(0.0, 1.0)
    })
}
