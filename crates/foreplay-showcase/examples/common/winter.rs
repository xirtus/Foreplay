//! Winter for photographs: snow that keeps every track, trees with their load,
//! what flies, and gloves for hands that go into it.
use super::photo::{Haze, Scene, Stand, Stuff, noise};
use super::set::*;
use bevy_math::{Quat, Vec3};
use foreplay_flora::{grow, species};
use foreplay_people::Person;
use foreplay_powder::mountain::Tree;
use foreplay_powder::spray::{Clump, DUST, LUMP};
use foreplay_showcase::play::skis;
use foreplay_snow::cover::{Cover, Land};
use std::f32::consts::TAU;
use std::sync::Arc;

/// Many at once, in their order.
fn each<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let part = n.div_ceil(threads);
    std::thread::scope(|s| {
        let work: Vec<_> = (0..threads).map(|t| { let f = &f; s.spawn(move || (t * part..((t + 1) * part).min(n)).map(f).collect::<Vec<T>>()) }).collect();
        work.into_iter().flat_map(|w| w.join().expect("a thread")).collect()
    })
}

/// The snow as it lies now, fine where the picture is; `far` is how far it goes beyond that.
pub fn snow(s: &mut Set, cover: &Cover, land: &impl Land, near: Vec3, far: f32) {
    let n = std::env::var("GRID").ok().and_then(|n| n.parse().ok()).unwrap_or(1500usize);
    let place = |k: usize| {
        let u = k as f32 / (n - 1) as f32 * 2.0 - 1.0;
        (u * 4.2 + u.powi(3) * 5.0 + u.powi(9) * far, (8.4 + 30.0 * u * u + 18.0 * u.powi(8) * far) / (n - 1) as f32)
    };
    // Height, density, lumps, depth.
    let mut all: Vec<[f32; 4]> = each(n * n, |i| {
        let c = cover.column(land, near.x + place(i % n).0, near.z + place(i / n).0);
        [c.top(), c.rho, c.loose, c.depth]
    });
    // A track is kept in cells, and its wall would show them as teeth.
    for stride in [1, n] {
        for _ in 0..2 {
            let was = all.clone();
            all = each(n * n, |i| {
                let mut a = was[i];
                let k = i / stride % n;
                let reach = (0.6 * cover.cell() / place(k).1).min(4.0) as usize;
                if reach > 0 && k >= reach && k + reach < n {
                    for (c, a) in a.iter_mut().enumerate() {
                        *a = (0..=2 * reach).map(|d| was[i + d * stride - reach * stride][c]).sum::<f32>() / (2 * reach + 1) as f32;
                    }
                }
                a
            });
        }
    }
    let grid: Vec<(Vec3, Vec3)> = each(n * n, |i| {
            let [top, rho, loose, depth] = all[i];
            let ((x, wide), (z, long)) = (place(i % n), place(i / n));
            let p = v(near.x + x, top, near.z + z);
            let lies = matsynth::snow::look(&matsynth::snow::At { p: p.into(), px: wide.max(long), rho, broken: loose.clamp(0.0, 1.0), groomed: 0.0, ..matsynth::snow::At::powder() });
            (p + Vec3::Y * (lies.height + skis::grain(p)), v(rho / 1000.0, loose, depth))
        });
    s.painted(n, n, false, &grid, Stuff::Snow { groomed: 0.0 });
    // The same heights by place, for light that goes about inside.
    const WIDE: f32 = 6.0;
    const STEPS: usize = 6000;
    let mut k = 0;
    let slots: Vec<u16> = (0..=STEPS)
        .map(|i| {
            while k + 2 < n && place(k + 1).0 <= (i as f32 / STEPS as f32 * 2.0 - 1.0) * WIDE {
                k += 1;
            }
            k as u16
        })
        .collect();
    let xs: Vec<f32> = (0..n).map(|k| place(k).0).collect();
    let tops: Vec<f32> = grid.iter().map(|g| g.0.y).collect();
    let find = move |d: f32| {
        if d.abs() >= WIDE {
            return None;
        }
        let mut k = slots[((d / WIDE + 1.0) * 0.5 * STEPS as f32) as usize] as usize;
        while k + 2 < n && xs[k + 1] < d {
            k += 1;
        }
        Some((k, ((d - xs[k]) / (xs[k + 1] - xs[k])).clamp(0.0, 1.0)))
    };
    s.scene.height = Some(Arc::new(move |x, z| {
        let ((i, u), (k, w)) = (find(x - near.x)?, find(z - near.z)?);
        let at = k * n + i;
        // The lowest corner would do; between them is closer.
        Some((tops[at] * (1.0 - u) + tops[at + 1] * u) * (1.0 - w) + (tops[at + n] * (1.0 - u) + tops[at + n + 1] * u) * w)
    }));
}

/// The green ends of boughs, with needles all round and the snow that lies on them.
#[derive(Default)]
struct Shoots {
    at: Vec<Vec3>,
    n: Vec<Vec3>,
    c: Vec<Vec3>,
    tris: Vec<[u32; 3]>,
}

impl Shoots {
    fn put(&mut self, p: Vec3, n: Vec3, c: Vec3) -> u32 {
        self.at.push(p);
        self.n.push(n);
        self.c.push(c);
        self.at.len() as u32 - 1
    }

    #[allow(clippy::too_many_arguments)]
    fn add(&mut self, at: Vec3, along: Vec3, up: Vec3, long: f32, broad: f32, green: Vec3, load: f32, needles: usize) {
        let side = along.cross(up).normalize_or(Vec3::X);
        let up = side.cross(along);
        let wide = long * broad * 0.5;
        let frost = v(0.80, 0.84, 0.90);
        for k in 0..needles {
            let e = k as f32 + 0.5;
            let u = e / needles as f32;
            // By the golden angle, few of them straight down, all leaning to the tip.
            let round = e * 2.399_963;
            let out = side * round.cos() + up * (0.62 * round.sin() + 0.18);
            let way = (out * 0.86 + along * 0.62).normalize();
            let size = (1.0 - 0.55 * u * u) * wide * 0.92;
            let from = at + along * (long * u * 0.94);
            let thick = (0.0012 + 0.030 * long / needles as f32) * (1.0 + 0.3 * (k % 3) as f32);
            let flat = way.cross(up).normalize_or(side) * thick;
            let n = up.lerp(out, 0.5).normalize_or(up);
            let c = green.lerp(frost, 0.03 + 0.35 * load * f32::from(k % 4 == 0));
            let b = self.put(from - flat, n, c);
            self.put(from + flat, n, c);
            self.put(from + way * size, n, c * 1.25);
            self.tris.push([b, b + 1, b + 2]);
        }
        if needles == 0 {
            let b = self.put(at, up, green);
            self.put(at + along * long * 0.45 + side * wide * 0.7, up, green);
            self.put(at + along * long, up, green);
            self.put(at + along * long * 0.45 - side * wide * 0.7, up, green);
            self.tris.extend([[b, b + 1, b + 2], [b, b + 2, b + 3]]);
        } else {
            // Its wood.
            let wood = v(0.10, 0.062, 0.040);
            for w in [side, up] {
                let b = self.put(at - w * 0.0022, up, wood);
                self.put(at + w * 0.0022, up, wood);
                self.put(at + along * long, up, wood);
                self.tris.push([b, b + 1, b + 2]);
            }
        }
        if load < 0.12 {
            return;
        }
        // A pillow: a ring round a ridge.
        let (r, high) = (wide * (0.45 + 0.75 * load), long * (0.05 + 0.24 * load));
        let foot = at + along * (long * 0.48) + up * (0.05 * long);
        let ring = if needles > 10 { 9 } else { 5 };
        let first = self.at.len() as u32;
        for k in 0..ring {
            let a = k as f32 / ring as f32 * TAU;
            let bump = 0.82 + 0.36 * noise((at + along * a.cos() + side * a.sin()) * 23.0);
            let out = along * (a.cos() * long * 0.56) + side * (a.sin() * r);
            self.put(foot + out * bump, (out.normalize_or(up) + Vec3::Y * 0.35).normalize(), frost);
        }
        for k in 0..ring {
            let a = k as f32 / ring as f32 * TAU;
            let out = along * (a.cos() * long * 0.36) + side * (a.sin() * r * 0.62);
            self.put(foot + out + Vec3::Y * (high * 0.78), (out.normalize_or(up) * 0.5 + Vec3::Y).normalize(), frost);
        }
        let top = self.put(foot + Vec3::Y * high, Vec3::Y, frost);
        for k in 0..ring as u32 {
            let l = (k + 1) % ring as u32;
            let (a, b, c, d) = (first + k, first + l, first + ring as u32 + k, first + ring as u32 + l);
            self.tris.extend([[a, b, d], [a, d, c], [c, d, top]]);
        }
    }
}

/// One tree of the forest crate with a winter's snow on it; near ones have every needle, far ones the
/// outlines of their shoots.
pub fn tree(sp: &foreplay_flora::species::Species, m: &grow::TreeModel, near: usize) -> Scene {
    let normal = |o: u32| {
        let f = |x: u32| f32::from(x as u16 as i16) / 32767.0;
        let (x, z) = (f(o), f(o >> 16));
        let y = 1.0 - x.abs() - z.abs();
        let q = if y < 0.0 { v((1.0 - z.abs()) * x.signum(), y, (1.0 - x.abs()) * z.signum()) } else { v(x, y, z) };
        q.normalize_or(Vec3::Y)
    };
    let mut s = Scene::default();
    let index = &m.bark_index[..m.bark_counts[near] as usize];
    let p: Vec<Vec3> = m.bark.iter().map(|b| b.pos.into()).collect();
    let nn: Vec<Vec3> = m.bark.iter().map(|b| normal(b.normal)).collect();
    let c: Vec<Vec3> = p.iter().zip(&nn).map(|(q, n)| {
        let bark = Vec3::from(sp.bark) * (0.6 + 0.8 * noise(*q * v(18.0, 4.0, 18.0)));
        bark.lerp(v(0.80, 0.84, 0.90), ((n.y - 0.25) * 2.0).clamp(0.0, 1.0))
    }).collect();
    s.add(&p, &nn, &c, index.chunks_exact(3).map(|t| [t[0], t[1], t[2]]), |_| Stuff::Solid { rough: 0.9, coat: 0.2 });
    let needles = [26, 8, 0][near];
    let skip = [1, 1, 4][near];
    let grow = (skip as f32).sqrt();
    let mut shoots = Shoots::default();
    for (i, l) in m.leaves.iter().enumerate().take(m.leaves.len() / skip) {
        let n = normal(l.normal);
        let n = if n.y < 0.0 { -n } else { n };
        let at = Vec3::from(l.pos);
        // A winter's load: thick where boughs are broad, gone where they hang.
        let load = ((n.y - 0.34) * 1.7 + 1.5 * (noise(at * 1.3) - 0.52)).clamp(0.0, 1.0);
        let green = Vec3::from(sp.leaf_summer) * (0.55 + 0.9 * noise(at * 7.0 + i as f32 * 0.37));
        shoots.add(at, normal(l.axis), n, l.size * grow, sp.leaf_aspect, green, load, needles);
    }
    let Shoots { at, n, c, tris } = shoots;
    s.add(&at, &n, &c, tris.into_iter(), |_| Stuff::Solid { rough: 0.8, coat: 0.25 });
    s.ready();
    s
}

/// The forest: spruces and firs, each kind made once.
pub struct Forest {
    pub trees: Vec<Tree>,
    grown: Vec<grow::TreeModel>,
    made: std::collections::HashMap<(usize, usize), Arc<Scene>>,
}

const KINDS: [foreplay_flora::species::Species; 4] = [species::SPRUCE, species::FIR, species::SPRUCE, species::FIR];

impl Forest {
    pub fn new(trees: Vec<Tree>) -> Self {
        Self { trees, grown: KINDS.iter().enumerate().map(|(i, sp)| grow::grow(sp, 31 + i as u64)).collect(), made: Default::default() }
    }

    pub fn stand(&mut self, s: &mut Set, eye: Vec3, ahead: Vec3) {
        for t in &self.trees {
            let off = t.at - eye;
            let far = off.length();
            // What is behind the camera only throws a shadow if it is near.
            if far > 25.0 && off.normalize().dot(ahead) < 0.55 {
                continue;
            }
            let kind = t.kind as usize % 4;
            // By where the tree stands, not by the camera, so that nothing changes on the way.
            let near = if t.at.with_y(0.0).length() < 13.0 { 0 } else if t.at.with_y(0.0).length() < 45.0 { 1 } else { 2 };
            let grown = &self.grown;
            let of = self.made.entry((kind, near)).or_insert_with(|| Arc::new(tree(&KINDS[kind], &grown[kind], near))).clone();
            s.scene.stands.push(Stand { of, at: t.at, turn: Quat::from_rotation_y(t.kind as f32 * 0.37), size: t.size });
        }
    }
}

/// Every crumb and lump has its own corners; what is finer is a cloud round `near`.
pub fn flying(s: &mut Set, clumps: &[Clump], near: Vec3) {
    const CELL: f32 = 0.055;
    let n = [150, 60, 150];
    let mut haze = Haze::new(near - v(n[0] as f32, 20.0, n[2] as f32) * v(0.5, 1.0, 0.5) * CELL, CELL, n);
    let (mut at, mut n, mut c, mut tris) = (vec![], vec![], vec![], vec![]);
    for q in clumps {
        if q.size < DUST {
            haze.put(q.at, q.shadow());
            continue;
        }
        // A puff of crumbs is as many crumbs as it weighs, near each other.
        let own = LUMP * std::f32::consts::FRAC_PI_6 * q.size.powi(3);
        for j in 0..(q.mass / own).round().clamp(1.0, 24.0) as usize {
            // It keeps its shape on the way: that hangs on what it weighs.
            let e = (q.size * 7.3e5 + q.mass * 3.1e7).rem_euclid(977.0) + j as f32;
            let off = if j == 0 { Vec3::ZERO } else { (v(noise(v(e, 0.3, 0.0) * 1.7), noise(v(0.7, e, 0.0) * 1.7), noise(v(0.0, 0.1, e) * 1.7)) - 0.5) * 0.10 };
            let turn = Quat::from_rotation_y(e * 2.4) * Quat::from_rotation_x(e * 1.3);
            let b = at.len() as u32;
            for (k, way) in [Vec3::X, Vec3::Y, Vec3::Z, Vec3::NEG_X, Vec3::NEG_Y, Vec3::NEG_Z].into_iter().enumerate() {
                let r = 0.5 * q.size * (0.7 + 0.6 * noise(v(e * 1.7, k as f32 * 3.1, 0.0)));
                at.push(q.at + off + turn * way * r);
                n.push(turn * way);
                c.push(v(0.86, 0.90, 0.95));
            }
            for t in [[0, 1, 2], [2, 1, 3], [3, 1, 5], [5, 1, 0], [2, 4, 0], [3, 4, 2], [5, 4, 3], [0, 4, 5]] {
                tris.push([b + t[0], b + t[1], b + t[2]]);
            }
        }
    }
    s.scene.haze = Some(haze);
    if !at.is_empty() {
        s.scene.add(&at, &n, &c, tris.into_iter(), |_| Stuff::Solid { rough: 0.95, coat: 0.2 });
    }
}

/// Gloves: the hands themselves, padded, and thin where the sleeve lies over them.
pub struct Gloves {
    hands: Vec<bool>,
    padded: Vec<f32>,
    /// How far out the wrists are at rest.
    pub wrist: f32,
}

impl Gloves {
    pub fn new(one: &Person) -> Self {
        let a = &one.anatomy;
        let body = &one.body;
        let hand = |i: u32| {
            let n = a.bone_name(i as usize).unwrap_or("");
            ["finger", "metacarpal", "carpal", "hand"].iter().any(|k| n.starts_with(k))
        };
        // At rest the arms point sideways.
        let wrist = body.rest_positions.iter().zip(&body.bones).filter(|(_, b)| hand(b[0])).map(|(p, _)| p[0].abs()).fold(f32::INFINITY, f32::min);
        let hands = body.rest_positions.iter().map(|p| p[0].abs() > wrist - 0.040).collect();
        let padded = body.rest_positions.iter().map(|p| 0.0042 - 0.0032 * ((wrist - p[0].abs()) / 0.02).clamp(0.0, 1.0)).collect();
        Self { hands, padded, wrist }
    }

    pub fn draw(&self, s: &mut Set, skin: &[[f32; 3]], tris: &[[u32; 3]], dye: Vec3) {
        let at: Vec<Vec3> = skin.iter().map(|p| Vec3::from(*p)).collect();
        let out = foreplay_drape::trim::normals(&at, tris);
        let glove: Vec<Vec3> = at.iter().zip(&out).zip(&self.padded).map(|((p, n), by)| *p + *n * *by).collect();
        let n = foreplay_drape::trim::normals(&glove, tris);
        let c: Vec<Vec3> = (0..glove.len()).map(|i| dye * (0.85 + 0.3 * noise(Vec3::splat(i as f32 * 0.73)))).collect();
        s.scene.add(&glove, &n, &c, tris.iter().copied().filter(|t| t.iter().all(|i| self.hands[*i as usize])), |_| Stuff::Solid { rough: 0.6, coat: 0.6 });
    }
}
