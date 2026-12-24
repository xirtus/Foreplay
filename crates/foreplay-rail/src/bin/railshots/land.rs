// SPDX-License-Identifier: MPL-2.0
//! Country for the train: a TerrainForge map, a line laid through it, its cuttings, banks and
//! viaducts, Flora's trees and grass by the way.

use crate::trace::{Scene, Solid};
use bevy_math::{Affine3A, Quat, Vec2, Vec3};
use foreplay_flora::grow::{TreeModel, grow};
use foreplay_flora::species::{BEECH, BIRCH, OAK, SPRUCE, Species};
use foreplay_flora::splat::oct_decode_cpu;
use foreplay_rail::alignment::{Alignment, Survey};
use foreplay_rail::look::{Surface, noise};
use foreplay_rail::model::{chance, v};
use foreplay_rail::track::TrackSpec;
use foreplay_rail::works::{Works, seek, viaduct};
use foreplay_terrain::MaskField;
use foreplay_terrain::landform::{GameMap, MapConfig, MapPlace, PathNetwork};
use rayon::prelude::*;
use std::sync::Arc;

pub struct Country {
    map: GameMap,
    pub line: Alignment,
    pub works: Works,
    size: f32,
}

fn fbm(p: Vec3, seed: u32, n: u32) -> f32 {
    let (mut p, mut sum, mut a, mut all) = (p, 0.0, 0.5, 0.0);
    for k in 0..n {
        sum += a * noise(p, seed + k);
        all += a;
        p = p * 2.03 + v(17.0, 5.0, 11.0);
        a *= 0.5;
    }
    sum / all
}

fn ease(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn plain(base: Vec3, normal: Vec3) -> Surface {
    Surface { base, metal: 0.0, rough: 0.92, coat: 0.0, coat_rough: 0.1, sheen: 0.0, pile: 0.0, nap: normal, fibre: foreplay_rail::look::VELVET, clear: 0.0, glow: Vec3::ZERO, normal }
}

impl Country {
    pub fn new(seed: u64, size: f32, cells: u32) -> Self {
        let t = std::time::Instant::now();
        let c = MapConfig { seed, size_m: size, cells, roads: 1, paths: PathNetwork { spacing_m: 160.0, ..PathNetwork::default() }, ..MapConfig::new(MapPlace::Highland) };
        let map = c.grow().expect("a map");
        println!("land grown in {:.1} s", t.elapsed().as_secs_f32());
        let spec = TrackSpec::express();
        let s = Survey { grade: 0.014, above: -spec.formation(), speed: 20.0, ..Survey::default() };
        let ground = |x: f32, z: f32| map.height(x.clamp(1.0, size - 1.0), z.clamp(1.0, size - 1.0));
        // four ways across; the one with the longest viaducts makes the better pictures
        let ways = [([0.02, 0.30], [0.98, 0.62]), ([0.02, 0.70], [0.98, 0.35]), ([0.30, 0.02], [0.66, 0.98]), ([0.72, 0.02], [0.34, 0.98])];
        let (line, works) = ways.par_iter().map(|(a, b)| {
            let plan = seek(Vec2::from(*a) * size, Vec2::from(*b) * size, &ground, &s, 330.0);
            let line = Alignment::over(&plan, ground, &s);
            let works = Works::new(&line, &spec, &ground, 9.0);
            (line, works)
        }).max_by(|a, b| { let l = |w: &Works| w.viaducts.iter().map(|v| (v[1] - v[0]).min(320.0)).fold(0.0, f32::max); l(&a.1).total_cmp(&l(&b.1)) }).expect("a way");
        println!("line {:.0} m, viaducts {:?}, {:.1} s", line.len(), works.viaducts, t.elapsed().as_secs_f32());
        Self { map, line, works, size }
    }

    /// The land before the railway, with unevenness finer than the map's cells.
    fn wild(&self, x: f32, z: f32) -> f32 {
        let far = self.size - 1.0;
        let h = self.map.height(x.clamp(1.0, far), z.clamp(1.0, far));
        h + (fbm(v(x * 0.22, 0.0, z * 0.22), 3, 4) - 0.5) * 0.9 + (fbm(v(x * 1.9, 0.0, z * 1.9), 9, 3) - 0.5) * 0.16
    }

    pub fn height(&self, x: f32, z: f32) -> f32 {
        self.works.form(x, z, self.wild(x, z), (fbm(v(x * 0.35, 2.0, z * 0.35), 21, 4) - 0.5) * 1.1).height
    }

    fn mask(&self, m: &MaskField, x: f32, z: f32) -> f32 {
        let k = self.map.height_field().cell_size;
        let at = |i: f32| (i / k).clamp(0.0, m.width as f32 - 1.001);
        let (fx, fz) = (at(x), at(z));
        let (x, z) = (fx as u32, fz as u32);
        let (fx, fz) = (fx.fract(), fz.fract());
        let g = |a: u32, b: u32| m.get_f32(a.min(m.width - 1), b.min(m.height - 1));
        (g(x, z) * (1.0 - fx) + g(x + 1, z) * fx) * (1.0 - fz) + (g(x, z + 1) * (1.0 - fx) + g(x + 1, z + 1) * fx) * fz
    }

    fn colour(&self, x: f32, z: f32) -> Vec3 {
        let h = self.map.height_field();
        let k = h.cell_size;
        let w = h.width as usize;
        let (fx, fz) = ((x / k).clamp(0.0, w as f32 - 1.001), (z / k).clamp(0.0, w as f32 - 1.001));
        let i = fz as usize * w + fx as usize;
        let a = &self.map.ground.albedo;
        let (fx, fz) = (fx.fract(), fz.fract());
        a[i].lerp(a[(i + 1).min(a.len() - 1)], fx).lerp(a[(i + w).min(a.len() - 1)].lerp(a[(i + w + 1).min(a.len() - 1)], fx), fz)
    }

    /// Ground as triangles, finest round `eye`, and beyond the map's edge as far hills.
    pub fn ground(self: &Arc<Self>, s: &mut Scene, eye: Vec3) {
        let tile = 50.0f32;
        let n = (self.size / tile) as i32;
        let tiles: Vec<(i32, i32)> = (0..n).flat_map(|x| (0..n).map(move |z| (x, z))).collect();
        let solids: Vec<Solid> = tiles.par_iter().map(|&(tx, tz)| {
            let mid = Vec2::new((tx as f32 + 0.5) * tile, (tz as f32 + 0.5) * tile);
            let d = (mid.distance(Vec2::new(eye.x, eye.z)) - tile * 0.7).max(0.0);
            let by_line = self.works.beside(mid.x, mid.y).is_some_and(|b| b.1.abs() < 60.0);
            let cells = if d < 30.0 { 320 } else if d < 120.0 { 160 } else if d < 350.0 && by_line { 100 } else if d < 500.0 { 50 } else if by_line { 60 } else { 25 };
            let step = tile / cells as f32;
            let c = cells + 3;
            // one ring more than needed: its points hang down as a skirt over the gaps between tiles
            let at = |i: i32| (i - 1).clamp(0, cells) as f32 * step;
            let mut h = Vec::with_capacity((c * c) as usize);
            for j in 0..c {
                for i in 0..c {
                    let (x, z) = (tx as f32 * tile + at(i), tz as f32 * tile + at(j));
                    let edge = i == 0 || j == 0 || i == c - 1 || j == c - 1;
                    h.push(v(x, self.height(x, z) - if edge { 0.3 + step * 1.5 } else { 0.0 }, z));
                }
            }
            let e = step.max(0.2);
            let normals: Vec<Vec3> = h.iter().map(|p| {
                let g = |dx: f32, dz: f32| self.height(p.x + dx, p.z + dz);
                v(g(-e, 0.0) - g(e, 0.0), 2.0 * e, g(0.0, -e) - g(0.0, e)).normalize()
            }).collect();
            let (mut tris, mut ns) = (vec![], vec![]);
            for j in 0..c - 1 {
                for i in 0..c - 1 {
                    let a = (j * c + i) as usize;
                    let q = [a, a + c as usize, a + c as usize + 1, a + 1];
                    for t in [[q[0], q[1], q[2]], [q[0], q[2], q[3]]] {
                        tris.push(t.map(|k| h[k]));
                        ns.push(t.map(|k| normals[k]));
                    }
                }
            }
            let me = self.clone();
            Solid::own(tris, ns, Arc::new(move |_, p, n, px| me.paint(p, n, px)))
        }).collect();
        for t in solids.into_iter().chain([self.hills()]) {
            let id = s.add(Arc::new(t));
            s.put(id, Affine3A::IDENTITY);
        }
    }

    /// Hills from the edge of the map to the horizon.
    fn hills(&self) -> Solid {
        let (n, m) = (480usize, 64usize);
        let c = self.size * 0.5;
        let far = |x: f32, z: f32| 330.0 + 420.0 * (fbm(v(x * 0.000_45, 3.0, z * 0.000_45), 91, 6) - 0.44) + 90.0 * (fbm(v(x * 0.002_2, 3.0, z * 0.002_2), 95, 5) - 0.5);
        let mid = |x: f32, z: f32| (self.map.height(c, c) - far(c, c)) * (1.0 - ease(0.0, 5000.0, Vec2::new(x - c, z - c).length())) + far(x, z);
        let at = |i: usize, j: usize| {
            let a = i as f32 / n as f32 * std::f32::consts::TAU;
            let (sx, sz) = (a.sin(), a.cos());
            let rim = (c - 1.5) / sx.abs().max(sz.abs());
            let out = 9000.0 * (j as f32 / m as f32).powf(2.2);
            let (x, z) = (c + sx * (rim + out), c + sz * (rim + out));
            let edge = self.height((c + sx * rim).clamp(1.0, self.size - 1.0), (c + sz * rim).clamp(1.0, self.size - 1.0));
            let y = edge + (mid(x, z) - edge) * ease(0.0, 700.0, out);
            v(x, y - if j == 0 { 0.4 } else { 0.0 }, z)
        };
        let p: Vec<Vec3> = (0..=n).flat_map(|i| (0..=m).map(move |j| (i, j))).collect::<Vec<_>>().into_par_iter().map(|(i, j)| at(i, j)).collect();
        let mut tris = vec![];
        let mut sum = vec![Vec3::ZERO; p.len()];
        for i in 0..n {
            for j in 0..m {
                let a = i * (m + 1) + j;
                for t in [[a, a + 1, a + m + 2], [a, a + m + 2, a + m + 1]] {
                    let k = (p[t[1]] - p[t[0]]).cross(p[t[2]] - p[t[0]]);
                    let t = if k.y < 0.0 { [t[0], t[2], t[1]] } else { t };
                    for q in t {
                        sum[q] += k * k.y.signum();
                    }
                    tris.push(t);
                }
            }
        }
        let ns = tris.iter().map(|t| t.map(|k| sum[k].normalize_or(Vec3::Y))).collect();
        Solid::own(tris.iter().map(|t| t.map(|k| p[k])).collect(), ns, Arc::new(|_, p, n, px| {
            let q = v(p.x, 0.0, p.z);
            let wood = ease(0.47, 0.53, fbm(q * 0.003, 101, 5));
            let field = fbm(q * 0.012, 103, 3);
            let grass = Vec3::new(0.11, 0.135, 0.040).lerp(Vec3::new(0.19, 0.165, 0.065), ease(0.35, 0.65, field));
            let crowns = fbm(q * 0.11, 105, 3);
            let mut s = plain(grass.lerp(Vec3::new(0.030, 0.048, 0.016) * (0.5 + crowns), wood), n);
            let e = (px * 1.5).max(4.0);
            let h = |p: Vec3| fbm(v(p.x, 0.0, p.z) * 0.11, 105, 3) * 9.0 * wood;
            let g = v(h(p + Vec3::X * e) - h(p), 0.0, h(p + Vec3::Z * e) - h(p)) / e;
            s.normal = (n - g).normalize_or(n);
            s
        }))
    }

    fn paint(&self, p: Vec3, n: Vec3, px: f32) -> Surface {
        let f = self.works.form(p.x, p.z, p.y, 0.0);
        let q = v(p.x, p.y * 0.6, p.z);
        let broad = fbm(q * 0.11, 31, 4);
        let fine = fbm(q * 2.3, 33, 4);
        let grain = fbm(q * 38.0, 35, 3);
        let steep = 1.0 - n.y;
        let tussock = fbm(q * 0.62, 37, 4);
        let straw = ease(0.42, 0.66, fbm(q * 0.05, 39, 4) * 0.5 + tussock * 0.5);
        let own = self.colour(p.x, p.z);
        let own = own.lerp(Vec3::new(0.150, 0.120, 0.058), 0.25 + straw * 0.5 * ease(0.0, 0.03, own.y - own.x)) * (0.55 + 0.9 * tussock);
        let mut base = own * (0.62 + 0.45 * broad + 0.35 * fine) * (0.8 + 0.4 * grain);
        // turned earth and scree on the slopes of the works, grown over again in patches
        let bare = f.slope * ease(0.38, 0.62, fbm(q * 0.45, 41, 4) + 0.5 * (steep - 0.25));
        let earth = Vec3::new(0.155, 0.108, 0.066).lerp(Vec3::new(0.20, 0.18, 0.15), ease(0.4, 0.6, fine)) * (0.65 + 0.7 * grain);
        base = base.lerp(earth, bare * 0.85);
        // cess of ash and cinders, darkest by the stone
        let ash = Vec3::new(0.062, 0.057, 0.052) * (0.6 + 0.9 * grain) * (0.8 + 0.4 * fine);
        base = base.lerp(ash, f.bed * ease(0.25, 0.55, fine + f.bed * 0.4));
        let mut s = plain(base, n);
        let e = 0.03f32.max(px);
        if px < 0.4 {
            let h = |p: Vec3| fbm(p * 2.1, 51, 4) * 0.10 + fbm(p * 16.0, 52, 3) * 0.018;
            let g = v(h(p + Vec3::X * e) - h(p), h(p + Vec3::Y * e) - h(p), h(p + Vec3::Z * e) - h(p)) / e;
            s.normal = (n - (g - n * g.dot(n)) * 0.8).normalize_or(n);
        }
        s
    }

    /// Arches where the line crosses valleys.
    pub fn viaducts(&self, s: &mut Scene) {
        for w in &self.works.viaducts {
            let m = viaduct(&self.line, &TrackSpec::express(), w[0], w[1], &|x, z| self.wild(x, z));
            println!("viaduct {:.0} m, {} arches", w[1] - w[0], m.placed.iter().filter(|p| m.shapes[p.shape as usize].name == "viaduct vault").count());
            s.stand(&Solid::of(&m, &|_| true), Affine3A::IDENTITY, &[]);
        }
    }

    /// Woods where the map wants trees, thick and thin, none on the works or in front of `eye`.
    pub fn woods(&self, s: &mut Scene, eye: Vec3, look: Vec3, spacing: f32) {
        let kinds: [(&Species, u64); 4] = [(&SPRUCE, 5), (&BEECH, 5), (&BIRCH, 4), (&OAK, 9)];
        let all: Vec<(TreeModel, &Species)> = kinds.par_iter().map(|(sp, seed)| (grow(sp, *seed), *sp)).collect();
        let near: Vec<u32> = all.iter().map(|(t, sp)| s.add(Arc::new(tree(t, sp, 45_000)))).collect();
        let far: Vec<u32> = all.iter().map(|(t, sp)| s.add(Arc::new(tree(t, sp, 5_000)))).collect();
        let n = (self.size / spacing) as u32;
        let ahead = (look - eye).normalize();
        let spots: Vec<(usize, Vec3, f32, f32, bool)> = (0..n * n).into_par_iter().filter_map(|i| {
            let r = |k| chance(i ^ 0x3300, k);
            let (x, z) = (((i % n) as f32 + r(1)) * spacing, ((i / n) as f32 + r(2)) * spacing);
            let wants = self.mask(&self.map.ground.trees, x, z);
            let clump = ease(0.38, 0.56, fbm(v(x * 0.012, 0.0, z * 0.012), 61, 4));
            if r(3) > (wants * 2.2).min(1.0) * (0.10 + 0.90 * clump) {
                return None;
            }
            if self.works.beside(x, z).is_some_and(|b| b.1.abs() < 10.0 + 6.0 * r(4)) {
                return None;
            }
            let p = v(x, self.height(x, z) - 0.15, z);
            let d = p - eye;
            let dist = d.length();
            // nothing right before the lens
            if dist < 9.0 || (dist < 75.0 && v(d.x, 0.0, d.z).normalize_or_zero().dot(v(ahead.x, 0.0, ahead.z).normalize_or_zero()) > 0.62) {
                return None;
            }
            // spruce in dark stands, birch along the edges, oak and beech between
            let stand = fbm(v(x * 0.009, 7.0, z * 0.009), 71, 3);
            let k = if stand > 0.55 { usize::from(r(5) > 0.85) * 2 } else if clump < 0.5 && r(5) < 0.5 { 2 } else if r(5) < 0.62 { 1 } else { 3 };
            Some((k, p, (0.55 + 0.75 * r(6)) * [21.0, 19.0, 15.0, 17.0][k], r(7) * 6.28, dist < 160.0))
        }).collect();
        println!("{} trees", spots.len());
        for (k, p, high, yaw, close) in spots {
            let scale = high / all[k].0.height;
            s.put(if close { near[k] } else { far[k] }, Affine3A::from_scale_rotation_translation(Vec3::splat(scale), Quat::from_rotation_y(yaw), p));
        }
    }

    /// Grass in tufts round `eye`, most where it can be seen best.
    pub fn grass(&self, s: &mut Scene, eye: Vec3, look: Vec3, reach: f32) {
        let tufts: Vec<u32> = (0..6u32).map(|k| s.add(Arc::new(tuft(k)))).collect();
        let ahead = (look - eye).normalize();
        let pace = 0.17f32;
        let n = (2.0 * reach / pace) as u32;
        let puts: Vec<(usize, Affine3A)> = (0..n * n).into_par_iter().filter_map(|i| {
            let r = |k| chance(i ^ 0x7100_0000, k);
            let (x, z) = (eye.x - reach + ((i % n) as f32 + r(1)) * pace, eye.z - reach + ((i / n) as f32 + r(2)) * pace);
            let d = v(x - eye.x, 0.0, z - eye.z);
            let dist = d.length();
            if dist > reach || r(3) > (24.0 / dist).powf(1.25) || (dist > 4.0 && d.normalize_or_zero().dot(v(ahead.x, 0.0, ahead.z).normalize_or_zero()) < 0.45) {
                return None;
            }
            let wild = self.wild(x, z);
            let f = self.works.form(x, z, wild, (fbm(v(x * 0.35, 2.0, z * 0.35), 21, 4) - 0.5) * 1.1);
            let q = v(x, 0.0, z);
            let cover = self.mask(&self.map.ground.grass, x, z).max(0.35) * (1.0 - f.bed) * (1.0 - 0.25 * f.slope) * ease(0.16, 0.40, fbm(q * 0.4, 81, 4));
            if r(4) > cover * 1.5 || f.off.abs() < self.works.half + 0.2 && f.bed > 0.3 {
                return None;
            }
            let big = 0.40 + 0.95 * r(5) * fbm(q * 0.15, 83, 3) * 1.6;
            let grow = big * (dist / 18.0).max(1.0).powf(0.55);
            Some(((r(6) * 6.0) as usize % 6, Affine3A::from_scale_rotation_translation(v(grow, big, grow), Quat::from_rotation_y(r(7) * 6.28), v(x, f.height - 0.02, z))))
        }).collect();
        println!("{} tufts", puts.len());
        for (k, at) in puts {
            s.put(tufts[k], at);
        }
    }
}

/// One tuft: bent blades, some of them dry, a few seed heads.
fn tuft(seed: u32) -> Solid {
    let (mut tris, mut normals, mut tone) = (vec![], vec![], vec![]);
    for b in 0..46u32 {
        let r = |k| chance(seed * 1000 + b, k);
        let (a, out) = (r(1) * 6.28, r(2).sqrt() * 0.15);
        let root = v(a.cos() * out, 0.0, a.sin() * out);
        let lean = r(3) * 6.28;
        let to = v(lean.cos(), 0.0, lean.sin()) * (0.05 + 0.24 * r(4)) + root * 0.9;
        let high = 0.12 + 0.34 * r(5);
        let side = v(-lean.sin(), 0.0, lean.cos()) * (0.0022 + 0.0022 * r(6));
        let dry = r(7) < 0.28;
        let c = if dry { Vec3::new(0.34, 0.27, 0.115) } else { Vec3::new(0.105, 0.170, 0.036).lerp(Vec3::new(0.165, 0.190, 0.048), r(8)) } * (0.7 + 0.6 * r(9));
        let at = |t: f32| root + to * (t * t) + Vec3::Y * high * (t - 0.18 * t * t * t);
        const N: usize = 4;
        for i in 0..N {
            let (t0, t1) = (i as f32 / N as f32, (i + 1) as f32 / N as f32);
            let (w0, w1) = (1.0 - t0 * t0, 1.0 - t1 * t1);
            let (p, q) = (at(t0), at(t1));
            let n = side.cross(q - p).normalize_or(Vec3::Y);
            let n = (n * if n.y < 0.0 { -1.0 } else { 1.0 } + Vec3::Y * 0.8).normalize();
            tris.push([p - side * w0, p + side * w0, q + side * w1]);
            tris.push([p - side * w0, q + side * w1, q - side * w1]);
            normals.extend([[n; 3]; 2]);
            tone.extend([c * (0.45 + 0.75 * t0); 2]);
        }
    }
    Solid::own(tris, normals, Arc::new(move |i, _, n, _| Surface { rough: 0.6, ..plain(tone[i as usize], n) }))
}

/// A tree of Flora's with at most this many leaves, larger where there are fewer.
fn tree(t: &TreeModel, sp: &Species, most: usize) -> Solid {
    let (mut tris, mut normals, mut tone) = (vec![], vec![], vec![]);
    let bark = Vec3::from(sp.bark) * 1.2;
    let level = if most < 10_000 { t.bark_counts.len() / 2 } else { 1 };
    for i in t.bark_index[..t.bark_counts[level] as usize].chunks_exact(3) {
        let q = [0, 1, 2].map(|k| &t.bark[i[k] as usize]);
        tris.push(q.map(|b| Vec3::from(b.pos)));
        normals.push(q.map(|b| Vec3::from(oct_decode_cpu(b.normal).to_array())));
        tone.push(bark * 0.8);
    }
    let share = 1.0f32.min(most as f32 / t.leaves.len().max(1) as f32);
    let grown = share.powf(-0.46).min(6.0) * 1.25;
    for l in &t.leaves[..(t.leaves.len() as f32 * share) as usize] {
        let (n, a) = (Vec3::from(oct_decode_cpu(l.normal).to_array()), Vec3::from(oct_decode_cpu(l.axis).to_array()));
        let side = n.cross(a).normalize_or(Vec3::X);
        let base = Vec3::from(l.pos);
        let size = l.size * grown;
        let wide = size * ((l.wind >> 16) & 0xff) as f32 / 127.0 * 0.5;
        let tint = (l.rank_ao >> 24) as f32 / 255.0;
        let shut = ((l.rank_ao >> 16) & 0xff) as f32 / 255.0;
        let c = Vec3::from(sp.leaf_summer) * (0.75 + 0.5 * tint) * (0.6 + 0.4 * shut);
        // rounded normals let the crown shade as a whole
        let from = (base - v(0.0, t.height * 0.55, 0.0)).normalize_or(Vec3::Y);
        let n = (n * if n.dot(from) < 0.0 { -0.55 } else { 0.55 } + from * 0.45).normalize_or(Vec3::Y);
        let (m, e) = (base + a * size * 0.45, base + a * size);
        for q in [[base, m - side * wide, m + side * wide], [m - side * wide, e, m + side * wide]] {
            tris.push(q);
            normals.push([n; 3]);
            tone.push(c);
        }
    }
    Solid::own(tris, normals, Arc::new(move |i, _, n, _| Surface { rough: 0.55, ..plain(tone[i as usize], n) }))
}
