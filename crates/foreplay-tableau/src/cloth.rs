// SPDX-License-Identifier: MPL-2.0
//! Heavy cloth over people. A garment is cut as a loose shape around someone standing with arms
//! a little away from the body; then they take their pose and the cloth falls with them.

use crate::figure::{Joints, Stance, pose};
use crate::stage::normals;
use bevy_math::{Vec3, vec3};
use foreplay_people::{Person, PersonError};
use std::collections::HashMap;

/// Points in cells of one size.
#[derive(Debug, Default)]
pub struct Near {
    size: f32,
    start: Vec<u32>,
    items: Vec<u32>,
}

impl Near {
    fn slot(&self, x: i32, y: i32, z: i32) -> usize {
        let h = (x.wrapping_mul(73_856_093)) ^ (y.wrapping_mul(19_349_663)) ^ (z.wrapping_mul(83_492_791));
        h as u32 as usize % (self.start.len() - 1)
    }
    fn cell(&self, p: Vec3) -> [i32; 3] {
        (p / self.size).floor().to_array().map(|v| v as i32)
    }
    /// Sorts points into cells.
    #[must_use]
    pub fn new(at: &[Vec3], size: f32) -> Self {
        let mut s = Self { size, start: vec![0; at.len().max(16) * 2 + 1], items: vec![0; at.len()] };
        let slots: Vec<usize> = at
            .iter()
            .map(|p| {
                let [x, y, z] = s.cell(*p);
                s.slot(x, y, z)
            })
            .collect();
        slots.iter().for_each(|i| s.start[i + 1] += 1);
        for i in 1..s.start.len() {
            s.start[i] += s.start[i - 1];
        }
        let mut fill = s.start.clone();
        for (i, k) in slots.iter().enumerate() {
            s.items[fill[*k] as usize] = i as u32;
            fill[*k] += 1;
        }
        s
    }
    /// Calls for every point in the cells round `p` (some may be further than a cell away).
    pub fn each(&self, p: Vec3, mut f: impl FnMut(u32)) {
        let [x, y, z] = self.cell(p);
        for i in x - 1..=x + 1 {
            for j in y - 1..=y + 1 {
                for k in z - 1..=z + 1 {
                    let s = self.slot(i, j, k);
                    self.items[self.start[s] as usize..self.start[s + 1] as usize].iter().for_each(|i| f(*i));
                }
            }
        }
    }
    /// The nearest point within a cell's size.
    #[must_use]
    pub fn nearest(&self, at: &[Vec3], p: Vec3) -> Option<u32> {
        let mut best = (self.size * self.size, None);
        self.each(p, |i| {
            let d = at[i as usize].distance_squared(p);
            if d < best.0 {
                best = (d, Some(i));
            }
        });
        best.1
    }
}

/// A round bar that may be thicker at one end.
pub type Bar = (Vec3, f32, Vec3, f32);

fn bar(p: Vec3, (a, r, b, s): Bar) -> f32 {
    let d = b - a;
    let t = ((p - a).dot(d) / d.length_squared().max(1e-9)).clamp(0.0, 1.0);
    p.distance(a + d * t) - (r + (s - r) * t)
}

/// Says how far inside the wanted part of a surface a point lies; negative is cut away.
pub type Cut<'a> = Box<dyn Fn(Vec3) -> f32 + Send + Sync + 'a>;
/// How strongly something holds at a point, 0 to 1.
pub type Hold<'a> = Box<dyn Fn(Vec3) -> f32 + Send + Sync + 'a>;

/// One garment. Points are those of the person standing in [`Stance::default`].
pub struct Garment<'a> {
    /// The loose shape: bars melted together.
    pub bars: Vec<Bar>,
    /// How softly they melt together, metres.
    pub melt: f32,
    /// What is kept of the surface.
    pub keep: Cut<'a>,
    /// Where it is fastened to the body.
    pub pinned: Hold<'a>,
    /// How far threads are drawn together there: 0.4 leaves four tenths of the length.
    pub gather: Hold<'a>,
    /// How much larger the cloth is than the shape it was cut round: 1.15 crowds it with folds.
    pub ample: f32,
    /// Size of a mesh, metres.
    pub mesh: f32,
    /// 0 silk, 1 thick wool.
    pub stiff: f32,
    /// Distance kept from what lies beneath, metres.
    pub thick: f32,
    /// Steady push of the wind, metres per second squared.
    pub wind: Vec3,
    /// How strongly it clings to what it lies on, 0 to 1.
    pub cling: f32,
}

impl std::fmt::Debug for Garment<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Garment").field("bars", &self.bars.len()).field("mesh", &self.mesh).finish_non_exhaustive()
    }
}

impl Default for Garment<'_> {
    fn default() -> Self {
        Self { bars: Vec::new(), melt: 0.04, keep: Box::new(|_| 1.0), pinned: Box::new(|_| 0.0), gather: Box::new(|_| 1.0), ample: 1.0, mesh: 0.013, stiff: 0.5, thick: 0.006, wind: Vec3::ZERO, cling: 0.5 }
    }
}

/// A sheet of cloth or skin.
#[derive(Debug, Clone, Default)]
pub struct Sheet {
    pub at: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub tris: Vec<[u32; 3]>,
    /// Where each point was when the cloth was cut.
    pub cut: Vec<Vec3>,
}

impl Garment<'_> {
    fn field(&self, p: Vec3) -> f32 {
        // smooth least of all bars
        let k = self.melt.max(1e-4);
        let mut d = f32::MAX;
        for b in &self.bars {
            let e = bar(p, *b);
            let h = (k - (d - e).abs()).max(0.0) / k;
            d = d.min(e) - h * h * k * 0.25;
        }
        d
    }

    /// The cloth as cut: an even mesh over the loose shape.
    #[must_use]
    pub fn sew(&self) -> Sheet {
        let h = self.mesh;
        let (mut lo, mut hi) = (Vec3::MAX, Vec3::MIN);
        for (a, r, b, s) in &self.bars {
            lo = lo.min(*a - *r).min(*b - *s);
            hi = hi.max(*a + *r).max(*b + *s);
        }
        lo -= 3.0 * h;
        let n = ((hi - lo) / h).to_array().map(|v| v as usize + 4);
        let id = |x: usize, y: usize, z: usize| (y * n[2] + z) * n[0] + x;
        let at = |x: usize, y: usize, z: usize| lo + vec3(x as f32, y as f32, z as f32) * h;
        let mut f = vec![0.0f32; n[0] * n[1] * n[2]];
        for y in 0..n[1] {
            for z in 0..n[2] {
                for x in 0..n[0] {
                    f[id(x, y, z)] = self.field(at(x, y, z));
                }
            }
        }
        // one point for every cell the surface goes through
        let mut point = vec![u32::MAX; f.len()];
        let mut sheet = Sheet::default();
        for y in 0..n[1] - 1 {
            for z in 0..n[2] - 1 {
                for x in 0..n[0] - 1 {
                    let c: [f32; 8] = std::array::from_fn(|i| f[id(x + (i & 1), y + (i >> 1 & 1), z + (i >> 2))]);
                    let inside = c.iter().filter(|v| **v < 0.0).count();
                    if inside == 0 || inside == 8 {
                        continue;
                    }
                    let (mut sum, mut k) = (Vec3::ZERO, 0.0);
                    for i in 0..8usize {
                        for b in [1, 2, 4] {
                            if i & b == 0 && (c[i] < 0.0) != (c[i | b] < 0.0) {
                                let t = c[i] / (c[i] - c[i | b]);
                                let p = |i: usize| vec3((i & 1) as f32, (i >> 1 & 1) as f32, (i >> 2) as f32);
                                sum += p(i).lerp(p(i | b), t);
                                k += 1.0;
                            }
                        }
                    }
                    point[id(x, y, z)] = sheet.at.len() as u32;
                    sheet.at.push(at(x, y, z) + sum / k * h);
                }
            }
        }
        let mut quad = |a: u32, b: u32, c: u32, d: u32, flip: bool, odd: bool| {
            let q = if flip { [d, c, b, a] } else { [a, b, c, d] };
            // turn every other diagonal, so that the cloth has no grain
            if odd {
                sheet.tris.extend([[q[0], q[1], q[2]], [q[0], q[2], q[3]]]);
            } else {
                sheet.tris.extend([[q[1], q[2], q[3]], [q[1], q[3], q[0]]]);
            }
        };
        for y in 1..n[1] - 1 {
            for z in 1..n[2] - 1 {
                for x in 1..n[0] - 1 {
                    let s = f[id(x, y, z)] < 0.0;
                    let odd = (x + y + z) % 2 == 0;
                    let p = |x, y, z| point[id(x, y, z)];
                    if s != (f[id(x + 1, y, z)] < 0.0) {
                        quad(p(x, y - 1, z - 1), p(x, y, z - 1), p(x, y, z), p(x, y - 1, z), !s, odd);
                    }
                    if s != (f[id(x, y + 1, z)] < 0.0) {
                        quad(p(x - 1, y, z - 1), p(x - 1, y, z), p(x, y, z), p(x, y, z - 1), !s, odd);
                    }
                    if s != (f[id(x, y, z + 1)] < 0.0) {
                        quad(p(x - 1, y - 1, z), p(x, y - 1, z), p(x, y, z), p(x - 1, y, z), !s, odd);
                    }
                }
            }
        }
        // even the points out along the surface
        for _ in 0..6 {
            let mut sum = vec![(Vec3::ZERO, 0.0f32); sheet.at.len()];
            for t in &sheet.tris {
                for i in 0..3 {
                    let (a, b) = (t[i] as usize, t[(i + 1) % 3] as usize);
                    sum[a].0 += sheet.at[b];
                    sum[a].1 += 1.0;
                }
            }
            for (p, (s, k)) in sheet.at.iter_mut().zip(&sum) {
                if *k > 0.0 {
                    *p = p.lerp(*s / *k, 0.6);
                    let g = self.slope(&|q| self.field(q), *p);
                    *p -= g * self.field(*p) / g.length_squared().max(1e-6);
                }
            }
        }
        // the scissors
        let side: Vec<f32> = sheet.at.iter().map(|p| (self.keep)(*p)).collect();
        sheet.tris.retain(|t| t.iter().any(|i| side[*i as usize] > 0.0) && t.iter().all(|i| side[*i as usize] > -1.6 * h));
        for (p, s) in sheet.at.iter_mut().zip(&side) {
            if *s < 0.0 && *s > -1.6 * h {
                let g = self.slope(&|q| (self.keep)(q), *p);
                *p -= g * *s / g.length_squared().max(0.05);
            }
        }
        let mut new = vec![u32::MAX; sheet.at.len()];
        let mut kept = Vec::new();
        for t in &mut sheet.tris {
            for i in t {
                if new[*i as usize] == u32::MAX {
                    new[*i as usize] = kept.len() as u32;
                    kept.push(sheet.at[*i as usize]);
                }
                *i = new[*i as usize];
            }
        }
        sheet.cut.clone_from(&kept);
        sheet.at = kept;
        sheet.normals = normals(&sheet.at, &sheet.tris);
        sheet
    }

    fn slope(&self, f: &dyn Fn(Vec3) -> f32, p: Vec3) -> Vec3 {
        let e = self.mesh * 0.25;
        vec3(f(p + Vec3::X * e) - f(p - Vec3::X * e), f(p + Vec3::Y * e) - f(p - Vec3::Y * e), f(p + Vec3::Z * e) - f(p - Vec3::Z * e)) / (2.0 * e)
    }
}

struct Falling {
    sheet: Sheet,
    was: Vec<Vec3>,
    /// Pairs, their length, and how much they give.
    links: Vec<(u32, u32, f32, f32)>,
    /// Point of cloth, how strongly it is pinned.
    pins: Vec<(u32, f32)>,
    /// Nearest points beneath: layer, index.
    under: Vec<[u32; 2]>,
    near: Vec<(u32, u32)>,
    ids: Vec<u32>,
}

/// Someone in costume.
#[derive(Debug, Clone)]
pub struct Dressed {
    /// The skin.
    pub skin: Sheet,
    /// The garments, in the order given.
    pub clothes: Vec<Sheet>,
    /// Where the joints are.
    pub joints: Joints,
    /// Bones, to carry other things along.
    pub bones: Vec<foreplay_anatomy::pose::Affine>,
}

/// What the figure stands on: height of the ground at x, z.
pub type Ground<'a> = &'a (dyn Fn(f32, f32) -> f32 + Sync);

/// Dresses someone and lets them take their pose.
///
/// # Errors
/// If the skeleton lacks a bone.
pub fn dress(who: &Person, stance: &Stance, clothes: &[&Garment], ground: Ground, seconds: f32) -> Result<Dressed, PersonError> {
    const STEP: f32 = 1.0 / 1200.0;
    const LOOK: usize = 8;
    let start = Stance::default();
    let tris = who.triangles();
    let v = |p: &[[f32; 3]]| p.iter().map(|p| Vec3::from(*p)).collect::<Vec<_>>();
    let body = |t: f32| -> Result<_, PersonError> {
        let (m, j) = pose(who, &start.towards(stance, t))?;
        let at = v(&who.skin(&m));
        let n = normals(&at, tris);
        Ok((at, n, m, j))
    };
    let (mut skin, mut skin_n, mut bones, mut joints) = body(0.0)?;
    let mut falling: Vec<Falling> = clothes
        .iter()
        .map(|g| {
            let sheet = g.sew();
            let mut links = Vec::new();
            let mut edge: HashMap<(u32, u32), u32> = HashMap::new();
            let give = (1.0 - g.stiff).clamp(0.0, 1.0);
            for t in &sheet.tris {
                for i in 0..3 {
                    let (a, b, c) = (t[i], t[(i + 1) % 3], t[(i + 2) % 3]);
                    let key = (a.min(b), a.max(b));
                    let l = |a: u32, b: u32| {
                        let (p, q) = (sheet.at[a as usize], sheet.at[b as usize]);
                        p.distance(q) * (g.gather)((p + q) * 0.5) * g.ample
                    };
                    if let Some(o) = edge.insert(key, c) {
                        // across the edge: what makes cloth stiff to bend
                        links.push((o, c, l(o, c), 2e-4 * 60f32.powf(give)));
                    } else {
                        links.push((a, b, l(a, b), 0.0));
                    }
                }
            }
            // no order in which the threads pull may show
            let n = links.len();
            let mut k = 12345u32;
            for i in (1..n).rev() {
                k = k.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                if i % 3 == 0 {
                    links.swap(i, i - (k >> 8) as usize % 64.min(i + 1));
                }
            }
            let pins = sheet
                .at
                .iter()
                .enumerate()
                .filter_map(|(i, p)| {
                    let w = (g.pinned)(*p);
                    (w > 0.01).then_some((i as u32, w))
                })
                .collect();
            Falling { was: sheet.at.clone(), under: vec![[u32::MAX; 2]; sheet.at.len()], ids: Vec::new(), near: Vec::new(), links, pins, sheet }
        })
        .collect();
    // pins remember their place next to the skin
    let near = Near::new(&skin, 0.12);
    let holds: Vec<Vec<(u32, f32, u32, Vec3)>> = falling
        .iter()
        .map(|f| {
            f.pins
                .iter()
                .filter_map(|(i, w)| {
                    let p = f.sheet.at[*i as usize];
                    let k = near.nearest(&skin, p)?;
                    Some((*i, *w, k, p - skin[k as usize]))
                })
                .collect()
        })
        .collect();
    let frames: Vec<Vec3> = skin_n.clone();
    let steps = (seconds / STEP) as usize;
    let moving = 0.62;
    let mut under = Near::new(&skin, 0.05);
    for s in 0..steps {
        let time = s as f32 / steps as f32;
        if s % LOOK == 0 && time < moving + 0.02 {
            let t = (time / moving).min(1.0);
            let t = t * t * (3.0 - 2.0 * t);
            (skin, skin_n, bones, joints) = body(t)?;
            under = Near::new(&skin, 0.05);
        }
        let calm = if time < moving { 0.9985f32 } else { 0.992 };
        for k in 0..falling.len() {
            let (done, rest) = falling.split_at_mut(k);
            let f = &mut rest[0];
            let g = clothes[k];
            let pull = (vec3(0.0, -9.8, 0.0) + g.wind) * STEP * STEP;
            for (p, w) in f.sheet.at.iter_mut().zip(&mut f.was) {
                let v = (*p - *w) * calm;
                let l = v.length();
                *w = *p;
                *p += v * (0.004 / l.max(0.004)) + pull;
            }
            let at = &mut f.sheet.at;
            for (a, b, l, soft) in &f.links {
                let (a, b) = (*a as usize, *b as usize);
                let d = at[b] - at[a];
                let n = d.length().max(1e-6);
                let c = d * ((n - l) / n * if *soft > 0.0 { 0.5 / (1.0 + soft * 40.0) * if n < *l { 0.5 } else { 0.12 } } else { 0.5 });
                at[a] += c;
                at[b] -= c;
            }
            if s % LOOK == 0 {
                let maps: Vec<Near> = if k > 0 { done.iter().map(|d| Near::new(&d.sheet.at, 0.04)).collect() } else { Vec::new() };
                f.ids.clear();
                for (p, u) in at.iter().zip(&mut f.under) {
                    u[0] = under.nearest(&skin, *p).unwrap_or(u32::MAX);
                    u[1] = u32::MAX;
                    let mut best = f32::MAX;
                    for (i, (m, d)) in maps.iter().zip(done.iter()).enumerate() {
                        if let Some(j) = m.nearest(&d.sheet.at, *p) {
                            let e = d.sheet.at[j as usize].distance(*p);
                            if e < best {
                                best = e;
                                u[1] = (i as u32) << 24 | j;
                            }
                        }
                    }
                }
                // the cloth keeps off itself
                f.near.clear();
                let r = g.mesh * 0.95;
                let own = Near::new(at, r);
                for (i, p) in at.iter().enumerate() {
                    own.each(*p, |j| {
                        if (j as usize) > i && at[j as usize].distance_squared(*p) < r * r && f.sheet.cut[i].distance_squared(f.sheet.cut[j as usize]) > 6.0 * r * r {
                            f.near.push((i as u32, j));
                        }
                    });
                }
                for d in done.iter_mut() {
                    if s % (LOOK * 4) == 0 {
                        d.sheet.normals = normals(&d.sheet.at, &d.sheet.tris);
                    }
                }
            }
            let r = g.mesh * 0.85;
            for (a, b) in &f.near {
                let (a, b) = (*a as usize, *b as usize);
                let d = at[b] - at[a];
                let l = d.length().max(1e-6);
                if l < r {
                    let c = d * ((l - r) / l * 0.5);
                    at[a] += c;
                    at[b] -= c;
                }
            }
            let push = |p: &mut Vec3, was: &mut Vec3, q: Vec3, n: Vec3, thick: f32, cling: f32| {
                let d = (*p - q).dot(n) - thick;
                if d < 0.0 && d > -0.10 {
                    *p -= n * d.max(-0.004);
                    let slip = *p - *was;
                    let slip = slip - n * slip.dot(n);
                    *p -= slip * cling;
                }
            };
            for ((p, w), u) in at.iter_mut().zip(&mut f.was).zip(&f.under) {
                if u[1] != u32::MAX {
                    let d = &done[(u[1] >> 24) as usize];
                    let j = (u[1] & 0xff_ffff) as usize;
                    push(p, w, d.sheet.at[j], d.sheet.normals[j], g.thick, g.cling);
                }
                if u[0] != u32::MAX {
                    let j = u[0] as usize;
                    push(p, w, skin[j], skin_n[j], g.thick, g.cling);
                }
                let floor = ground(p.x, p.z) + 0.004;
                if p.y < floor {
                    p.y = floor;
                    p.x -= (p.x - w.x) * 0.7;
                    p.z -= (p.z - w.z) * 0.7;
                }
            }
            for (i, w, j, off) in &holds[k] {
                let j = *j as usize;
                let turn = bevy_math::Quat::from_rotation_arc(frames[j].normalize_or(Vec3::Y), skin_n[j].normalize_or(Vec3::Y));
                let to = skin[j] + turn * *off;
                at[*i as usize] = at[*i as usize].lerp(to, w * 0.5);
            }
        }
    }
    for f in &mut falling {
        f.sheet.normals = normals(&f.sheet.at, &f.sheet.tris);
    }
    Ok(Dressed { skin: Sheet { cut: skin.clone(), at: skin, normals: skin_n, tris: tris.to_vec() }, clothes: falling.into_iter().map(|f| f.sheet).collect(), joints, bones })
}
