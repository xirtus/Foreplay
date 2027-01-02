//! Firs and spruces of the forest crate in winter: every needle, and snow that lies on whole boughs.
use crate::photo::{Scene, Stuff, noise};
use bevy_math::{Vec3, vec3 as v};
use foreplay_flora::grow;
#[cfg(test)]
use foreplay_flora::species;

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
    }
}

/// Snow as it lies on boughs: what falls on shoots next to each other grows together into one soft pad.
/// Every shoot adds a flat cloud, and the pad is the surface where the clouds reach `EDGE`.
struct Pads {
    low: Vec3,
    cell: f32,
    n: [usize; 3],
    thick: Vec<f32>,
}

impl Pads {
    const EDGE: f32 = 0.34;

    fn new(low: Vec3, high: Vec3, cell: f32) -> Self {
        let low = low - Vec3::splat(0.4);
        let n = ((high + Vec3::splat(0.4) - low) / cell).ceil().to_array().map(|e| e as usize + 1);
        Self { low, cell, n, thick: vec![0.0; n[0] * n[1] * n[2]] }
    }

    fn slot(&self, [x, y, z]: [usize; 3]) -> usize {
        (y * self.n[2] + z) * self.n[0] + x
    }

    /// Snow round `at`, `long` along the bough's level direction, `broad` across it, `high` upwards.
    fn lay(&mut self, at: Vec3, along: Vec3, [long, broad, high]: [f32; 3]) {
        let ahead = along.with_y(0.0).normalize_or(Vec3::X);
        let side = v(-ahead.z, 0.0, ahead.x);
        // It follows the bough, but not where that hangs steeply.
        let rise = (along.y / along.with_y(0.0).length().max(0.2)).clamp(-0.7, 0.7);
        let wide = long.max(broad);
        let reach = v(wide, high + rise.abs() * long, wide);
        let from = ((at - reach - self.low) / self.cell).ceil().max(Vec3::ZERO).to_array().map(|e| e as usize);
        let to = ((at + reach - self.low) / self.cell).floor().max(Vec3::ZERO).to_array().map(|e| e as usize);
        for y in from[1]..=to[1].min(self.n[1] - 1) {
            for z in from[2]..=to[2].min(self.n[2] - 1) {
                for x in from[0]..=to[0].min(self.n[0] - 1) {
                    let off = self.low + v(x as f32, y as f32, z as f32) * self.cell - at;
                    let (a, b) = (off.dot(ahead), off.dot(side));
                    let d = (a / long).powi(2) + (b / broad).powi(2) + ((off.y - rise * a) / high).powi(2);
                    if d < 1.0 {
                        let k = self.slot([x, y, z]);
                        self.thick[k] += (1.0 - d) * (1.0 - d);
                    }
                }
            }
        }
    }

    /// Its surface: one corner in every cell that it goes through, one patch over every edge that it cuts.
    fn skin(&self) -> (Vec<Vec3>, Vec<Vec3>, Vec<[u32; 3]>) {
        let (mut at, mut n, mut tris) = (vec![], vec![], vec![]);
        let step = [1, self.n[0] * self.n[2], self.n[0]];
        let mut named = vec![u32::MAX; self.thick.len()];
        let cells = |k: usize| self.n[k] - 1;
        for y in 0..cells(1) {
            for z in 0..cells(2) {
                for x in 0..cells(0) {
                    let here = self.slot([x, y, z]);
                    let corner: [f32; 8] = std::array::from_fn(|c| self.thick[here + (c & 1) * step[0] + (c >> 1 & 1) * step[1] + (c >> 2) * step[2]] - Self::EDGE);
                    let inside = corner.iter().filter(|c| **c > 0.0).count();
                    if inside == 0 || inside == 8 {
                        continue;
                    }
                    let (mut sum, mut cuts) = (Vec3::ZERO, 0.0);
                    for a in 0..8usize {
                        for axis in 0..3 {
                            let b = a | 1 << axis;
                            if a != b && (corner[a] > 0.0) != (corner[b] > 0.0) {
                                let mut p = v((a & 1) as f32, (a >> 1 & 1) as f32, (a >> 2) as f32);
                                p[axis] = corner[a] / (corner[a] - corner[b]);
                                sum += p;
                                cuts += 1.0;
                            }
                        }
                    }
                    let u = sum / cuts;
                    let slope = |axis: usize| {
                        let (i, j) = ((axis + 1) % 3, (axis + 2) % 3);
                        (0..8usize).filter(|a| a >> axis & 1 == 0).map(|a| {
                            let side = |k: usize| if a >> k & 1 == 1 { u[k] } else { 1.0 - u[k] };
                            (corner[a] - corner[a | 1 << axis]) * side(i) * side(j)
                        }).sum::<f32>()
                    };
                    named[here] = at.len() as u32;
                    at.push(self.low + (v(x as f32, y as f32, z as f32) + u) * self.cell);
                    n.push(v(slope(0), slope(1), slope(2)).normalize_or(Vec3::Y));
                }
            }
        }
        for y in 1..cells(1) {
            for z in 1..cells(2) {
                for x in 1..cells(0) {
                    let here = self.slot([x, y, z]);
                    let snow = self.thick[here] > Self::EDGE;
                    for axis in 0..3 {
                        if (self.thick[here + step[axis]] > Self::EDGE) == snow {
                            continue;
                        }
                        let (i, j) = (step[(axis + 1) % 3], step[(axis + 2) % 3]);
                        let [a, b, c, d] = [here - i - j, here - j, here, here - i].map(|k| named[k]);
                        if snow {
                            tris.extend([[a, b, c], [a, c, d]]);
                        } else {
                            tris.extend([[a, c, b], [a, d, c]]);
                        }
                    }
                }
            }
        }
        (at, n, tris)
    }
}
/// A way as the forest crate packs it into 32 bits.
fn normal(o: u32) -> Vec3 {
    let f = |x: u32| f32::from(x as u16 as i16) / 32767.0;
    let (x, z) = (f(o), f(o >> 16));
    let y = 1.0 - x.abs() - z.abs();
    let q = if y < 0.0 { v((1.0 - z.abs()) * x.signum(), y, (1.0 - x.abs()) * z.signum()) } else { v(x, y, z) };
    q.normalize_or(Vec3::Y)
}

/// How far the boughs of a tree reach with their snow, for every height and every way out from its trunk.
pub struct Reach(Vec<[f32; Reach::WAYS]>);

impl Reach {
    const WAYS: usize = 48;
    /// Metres from one height to the next; the lowest one is as far under the foot as boughs can hang.
    const STEP: f32 = 0.1;
    const LOW: f32 = -1.0;

    pub fn of(m: &grow::TreeModel) -> Self {
        let mut far = vec![];
        for l in &m.leaves {
            // A shoot from its foot to its tip, with the needles and the snow on both sides.
            for along in [0.0, 0.5, 1.0] {
                let p = Vec3::from(l.pos) + normal(l.axis) * (along * l.size);
                let k = ((p.y - Self::LOW) / Self::STEP).max(0.0) as usize;
                if k >= far.len() {
                    far.resize(k + 1, [0.0f32; Self::WAYS]);
                }
                let way = &mut far[k][Self::way(p)];
                *way = way.max(p.with_y(0.0).length() + 0.3 * l.size);
            }
        }
        Self(far)
    }

    fn way(p: Vec3) -> usize {
        ((p.x.atan2(p.z) / std::f32::consts::TAU).rem_euclid(1.0) * Self::WAYS as f32) as usize % Self::WAYS
    }

    /// Whether there is `room` metres of air round `eye`, seen from the foot of the tree. A bough may be anywhere in its
    /// layer and its sector, so the nearest part of both counts.
    pub fn free(&self, eye: Vec3, room: f32) -> bool {
        let half = 0.5 * std::f32::consts::TAU / Self::WAYS as f32;
        self.0.iter().enumerate().all(|(k, ways)| {
            let up = ((Self::LOW + (k as f32 + 0.5) * Self::STEP - eye.y).abs() - 0.5 * Self::STEP).max(0.0);
            up >= room || ways.iter().enumerate().all(|(w, far)| {
                let (sin, cos) = ((w as f32 + 0.5) * 2.0 * half).sin_cos();
                let out = v(sin, 0.0, cos);
                let on = eye.dot(out).clamp(0.0, *far);
                (eye.with_y(0.0) - out * on).length() - on * half >= (room * room - up * up).sqrt()
            })
        })
    }
}

/// One tree of the forest crate with a winter's snow on it; near ones have every needle, far ones the
/// outlines of their shoots.
pub fn tree(sp: &foreplay_flora::species::Species, m: &grow::TreeModel, near: usize) -> Scene {
    let mut s = Scene::default();
    let index = &m.bark_index[..m.bark_counts[near] as usize];
    let p: Vec<Vec3> = m.bark.iter().map(|b| b.pos.into()).collect();
    let nn: Vec<Vec3> = m.bark.iter().map(|b| normal(b.normal)).collect();
    let c: Vec<Vec3> = p.iter().zip(&nn).map(|(q, n)| {
        let bark = Vec3::from(sp.bark) * (0.6 + 0.8 * noise(*q * v(18.0, 4.0, 18.0)));
        bark.lerp(v(0.80, 0.84, 0.90), ((n.y - 0.25) * 2.0).clamp(0.0, 1.0))
    }).collect();
    s.add(&p, &nn, &c, index.chunks_exact(3).map(|t| [t[0], t[1], t[2]]), |_| Stuff::Solid { rough: 0.9, coat: 0.2 });
    // Fuller trees have more and shorter shoots: as many needles for every metre of a shoot, not more for every tree.
    let full = (45_000.0 / m.leaves.len() as f32).sqrt().min(1.0);
    let needles = [(36.0 * full) as usize, (8.0 * full).ceil() as usize, 0][near];
    let skip = [1, 1, 2][near];
    let grow = (skip as f32).sqrt();
    let mut shoots = Shoots::default();
    let (low, high) = m.leaves.iter().fold((Vec3::MAX, Vec3::MIN), |(l, h), q| (l.min(q.pos.into()), h.max(q.pos.into())));
    let cell = [0.04, 0.075, 0.11][near];
    let mut pads = Pads::new(low, high, cell);
    // Snow comes from above: what lies high keeps it from what is below.
    let mut order: Vec<usize> = (0..m.leaves.len()).collect();
    order.sort_by(|a, b| m.leaves[*b].pos[1].total_cmp(&m.leaves[*a].pos[1]));
    const COLUMN: f32 = 0.12;
    let wide = ((high.x - low.x) / COLUMN) as usize + 1;
    let mut left = vec![1.0f32; wide * (((high.z - low.z) / COLUMN) as usize + 1)];
    for i in order {
        let l = &m.leaves[i];
        let n = normal(l.normal);
        let n = if n.y < 0.0 { -n } else { n };
        let (at, along) = (Vec3::from(l.pos), normal(l.axis));
        // A winter's load: thick where boughs are broad, gone where they hang.
        let load = ((n.y - 0.34) * 1.7 + 1.5 * (noise(at * 2.6) - 0.56)).clamp(0.0, 1.0);
        let over = &mut left[((at.z - low.z) / COLUMN) as usize * wide + ((at.x - low.x) / COLUMN) as usize];
        let load = load * (0.12 + 0.88 * *over);
        *over *= 1.0 - 0.35 * load;
        if load > 0.3 {
            let thick = 0.02 + 0.10 * load;
            // From the twig outwards, so that the snow of one shoot reaches the next one's and covers the twig too.
            let size = [0.62 * l.size, 0.34 * l.size, thick].map(|e| e.max(2.0 * cell));
            pads.lay(at + along * (0.34 * l.size) + Vec3::Y * (0.5 * thick), along, size);
        }
        if i < m.leaves.len() / skip {
            let green = Vec3::from(sp.leaf_summer) * (0.55 + 0.9 * noise(at * 7.0 + i as f32 * 0.37));
            shoots.add(at, along, n, l.size * grow, sp.leaf_aspect, green, load, needles);
        }
    }
    let Shoots { at, n, c, tris } = shoots;
    s.add(&at, &n, &c, tris.into_iter(), |_| Stuff::Solid { rough: 0.8, coat: 0.25 });
    let (at, n, tris) = pads.skin();
    let c = vec![v(0.80, 0.84, 0.90); at.len()];
    s.add(&at, &n, &c, tris.into_iter(), |_| Stuff::Solid { rough: 0.8, coat: 0.0 });
    s.ready();
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two shoots side by side carry one pad without a hole, and its light side is outside.
    #[test]
    fn snow_grows_together() {
        let mut pads = Pads::new(Vec3::ZERO, v(0.4, 0.2, 0.2), 0.02);
        pads.lay(v(0.1, 0.1, 0.1), Vec3::X, [0.12, 0.08, 0.06]);
        pads.lay(v(0.25, 0.1, 0.1), Vec3::X, [0.12, 0.08, 0.06]);
        let (at, n, tris) = pads.skin();
        let mut edges = std::collections::HashMap::new();
        for t in &tris {
            for k in 0..3 {
                *edges.entry((t[k], t[(k + 1) % 3])).or_insert(0) += 1;
            }
            let [a, b, c] = t.map(|i| at[i as usize]);
            assert!((b - a).cross(c - a).dot(n[t[0] as usize]) > -1e-9);
        }
        assert!(edges.iter().all(|((a, b), many)| *many == 1 && edges.contains_key(&(*b, *a))));
        assert_eq!(at.len() as i64 - edges.len() as i64 / 2 + tris.len() as i64, 2, "one pad");
        let fir = grow::grow(&species::FIR, 32);
        // No air within its boughs, enough of it some metres away.
        let reach = Reach::of(&fir);
        assert!(!reach.free(v(0.8, 2.0, 0.0), 0.5) && reach.free(v(9.0, 2.0, 0.0), 0.5));
        let tip = |l: &grow::Leaf| Vec3::from(l.pos) + normal(l.axis) * l.size;
        assert!(fir.leaves.iter().step_by(997).all(|l| !reach.free(tip(l), 0.15)), "the tip of a shoot is no air");
        assert!(tree(&species::FIR, &fir, 2).len() > 10_000);
    }
}

