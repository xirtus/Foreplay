// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A long paved walk between two rows of trees with a round place in the
//! middle, late in the afternoon. The sky, the trees, the grass and the way
//! light falls come from the skate film's world.

use crate::people::{Drawn, Stuff};
use crate::trace::{Hit, Placed, Scene, Solid};
use bevy_math::{Quat, Vec2, Vec3};
use foreplay_flora::{grow, species};
use matsynth::solid::{At, Matter, look};

/// Every core, or as many as `FILM_CORES` says.
pub fn threads() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("FILM_CORES")
            .ok()
            .and_then(|n| n.parse().ok())
            .or_else(|| std::thread::available_parallelism().ok().map(usize::from))
            .unwrap_or(4)
            .max(1)
    })
}

/// Runs `f` over `0..n` on every core.
pub fn spread<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut out: Vec<(usize, T)> = std::thread::scope(|s| {
        let work: Vec<_> = (0..threads())
            .map(|_| {
                s.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= n {
                            return mine;
                        }
                        mine.push((i, f(i)));
                    }
                })
            })
            .collect();
        work.into_iter()
            .flat_map(|w| w.join().expect("a worker thread"))
            .collect()
    });
    out.sort_by_key(|(i, _)| *i);
    out.into_iter().map(|(_, t)| t).collect()
}

fn hash(x: i32, y: i32, z: i32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x8DA6_B343)
        ^ (y as u32).wrapping_mul(0xD816_3841)
        ^ (z as u32).wrapping_mul(0xCB1A_B31F);
    h = (h ^ (h >> 15)).wrapping_mul(0x2C1B_3C6D);
    h = (h ^ (h >> 12)).wrapping_mul(0x297A_2D39);
    ((h ^ (h >> 15)) & 0xFF_FFFF) as f32 / 16_777_216.0
}

/// Value noise, 0..1.
pub fn noise(p: Vec3) -> f32 {
    let i = p.floor();
    let f = p - i;
    let f = f * f * (3.0 - 2.0 * f);
    let (x, y, z) = (i.x as i32, i.y as i32, i.z as i32);
    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let row = |y: i32, z: i32| mix(hash(x, y, z), hash(x + 1, y, z), f.x);
    mix(
        mix(row(y, z), row(y + 1, z), f.y),
        mix(row(y, z + 1), row(y + 1, z + 1), f.y),
        f.z,
    )
}

pub fn fbm(p: Vec3, octaves: u32) -> f32 {
    let (mut p, mut a, mut sum, mut all) = (p, 1.0, 0.0, 0.0);
    for _ in 0..octaves {
        sum += a * noise(p);
        all += a;
        a *= 0.5;
        p = p * 2.03 + 17.1;
    }
    sum / all
}

pub fn step(a: f32, b: f32, x: f32) -> f32 {
    let x = ((x - a) / (b - a)).clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Late afternoon.
pub struct Light {
    pub sun: Vec3,
    pub sun_colour: Vec3,
}

impl Default for Light {
    fn default() -> Self {
        Self {
            sun: Vec3::new(-0.62, 0.44, 0.55).normalize(),
            sun_colour: Vec3::new(1.0, 0.76, 0.50) * 3.5,
        }
    }
}

impl Light {
    /// The sky in a direction, without the sun's disc.
    pub fn sky(&self, d: Vec3, clouds: bool) -> Vec3 {
        let up = d.y.max(0.0);
        let near = d.dot(self.sun).max(0.0);
        let zenith = Vec3::new(0.10, 0.23, 0.58);
        let low = Vec3::new(0.62, 0.66, 0.78).lerp(Vec3::new(1.25, 0.82, 0.52), near.powi(3) * 0.8);
        let mut c = low.lerp(zenith, 1.0 - (-up * 3.6).exp());
        c += Vec3::new(1.0, 0.66, 0.36) * (0.35 * near.powi(12) + 0.9 * near.powi(180));
        if clouds && d.y > 0.02 {
            let q = Vec3::new(d.x, 0.0, d.z) / (d.y + 0.16) * 1.5;
            let thin = fbm(q * Vec3::new(1.0, 1.0, 1.9) + Vec3::new(3.0, 0.7, 5.0), 5);
            let k = step(0.50, 0.78, thin) * step(0.02, 0.16, d.y) * 0.85;
            let lit = Vec3::new(1.15, 0.98, 0.88) + Vec3::new(0.7, 0.35, 0.12) * near.powi(4);
            c = c.lerp(lit * (1.05 - 0.35 * step(0.6, 0.95, thin)), k);
        }
        c
    }
}

/// Something drawn on the stones to show what the feet do.
#[derive(Clone, Copy)]
pub enum Mark {
    /// A foot came down here, at this time.
    Print { at: Vec2, born: f32 },
    /// A foot that should stand slid along here, until this time.
    Slide { from: Vec2, to: Vec2, born: f32 },
}

/// The ground plan.
#[derive(Clone, Copy, Default)]
pub struct Walk;

/// Half the width and length of the straight part, and the round place.
const HALF: Vec2 = Vec2::new(3.9, 58.0);
const ROUND: f32 = 9.6;

impl Walk {
    /// Metres outside the paving, negative on it.
    pub fn lip(&self, p: Vec2) -> f32 {
        let q = p.abs() - HALF;
        let strip = q.max(Vec2::ZERO).length() + q.max_element().min(0.0);
        strip.min(p.length() - ROUND)
    }

    /// Height of the ground.
    pub fn base(&self, p: Vec2) -> f32 {
        let d = self.lip(p);
        if d <= 0.0 {
            return 0.0;
        }
        let far = step(4.0, 34.0, d);
        -0.035 * step(0.0, 0.10, d) + 0.10 * step(0.3, 3.0, d) * noise(Vec3::new(p.x * 0.5, 2.0, p.y * 0.5))
            + far * (0.5 + 3.4 * fbm(Vec3::new(p.x * 0.035, 8.0, p.y * 0.035), 3))
    }

    fn normal(&self, p: Vec2) -> Vec3 {
        let e = 0.05;
        let h = |x: f32, y: f32| self.base(p + Vec2::new(x, y));
        Vec3::new(h(-e, 0.0) - h(e, 0.0), 2.0 * e, h(0.0, -e) - h(0.0, e)).normalize()
    }

    fn mesh(&self, half: Vec2, cell: f32) -> Drawn {
        let (nx, nz) = ((2.0 * half.x / cell) as u32, (2.0 * half.y / cell) as u32);
        let (mut at, mut normal, mut tris) = (vec![], vec![], vec![]);
        for i in 0..=nx {
            for k in 0..=nz {
                let p = Vec2::new(i as f32 / nx as f32 * 2.0 - 1.0, k as f32 / nz as f32 * 2.0 - 1.0) * half;
                at.push(Vec3::new(p.x, self.base(p), p.y));
                normal.push(self.normal(p));
                if i < nx && k < nz {
                    let a = i * (nz + 1) + k;
                    tris.extend([[a, a + 1, a + nz + 2], [a, a + nz + 2, a + nz + 1]]);
                }
            }
        }
        let n = at.len();
        Drawn::new(Stuff::Ground, at, normal, vec![Vec3::ONE; n], tris)
    }
}

/// Everything that stands still, and the shapes that move are added per frame.
pub struct World {
    pub shape: Walk,
    pub light: Light,
    pub drawn: Vec<Drawn>,
    pub solids: Vec<Solid>,
    /// Which drawn mesh each still solid shows, and where.
    pub placed: Vec<Placed>,
    /// Without the grass, for the light on things.
    pub rough: Scene,
    dirs: Vec<Vec3>,
    pub marks: Vec<Mark>,
    pub now: f32,
    /// Everybody's shoes, for [`Stuff::Rubber`] with a colour below nought.
    pub shoes: Vec<Vec3>,
}

/// Evenly spread directions.
fn sphere(n: usize) -> Vec<Vec3> {
    (0..n)
        .map(|i| {
            let y = 1.0 - (2.0 * i as f32 + 1.0) / n as f32;
            let a = i as f32 * 2.399_963;
            let r = (1.0 - y * y).sqrt();
            Vec3::new(r * a.cos(), y, r * a.sin())
        })
        .collect()
}

fn unoct(v: u32) -> Vec3 {
    let (x, y) = (
        (v & 0xFFFF) as u16 as i16 as f32 / 32767.0,
        (v >> 16) as u16 as i16 as f32 / 32767.0,
    );
    let up = 1.0 - x.abs() - y.abs();
    let (x, z) = if up < 0.0 {
        ((1.0 - y.abs()) * x.signum(), (1.0 - x.abs()) * y.signum())
    } else {
        (x, y)
    };
    Vec3::new(x, up, z).normalize_or(Vec3::Y)
}

fn tree(sp: &species::Species, seed: u64, share: f32) -> [Drawn; 2] {
    let t = grow::grow(sp, seed);
    let at: Vec<Vec3> = t.bark.iter().map(|b| Vec3::from(b.pos)).collect();
    let normal: Vec<Vec3> = t.bark.iter().map(|b| unoct(b.normal)).collect();
    let tris = t.bark_index[..t.bark_counts[1] as usize]
        .chunks_exact(3)
        .map(|t| [t[0], t[1], t[2]])
        .collect();
    let n = at.len();
    let bark = Drawn::new(Stuff::Bark, at, normal, vec![Vec3::from(sp.bark); n], tris);
    let mut leaves = Drawn {
        stuff: Some(Stuff::Leaf),
        ..Drawn::default()
    };
    let keep = (t.leaves.len() as f32 * share) as usize;
    // Fewer leaves, each larger, cover the same.
    let grown = share.powf(-0.5);
    for (i, l) in t.leaves[..keep].iter().enumerate() {
        let (base, axis, n) = (Vec3::from(l.pos), unoct(l.axis), unoct(l.normal));
        let long = l.size * grown;
        let side = axis.cross(n).normalize_or(Vec3::X) * long * sp.leaf_aspect * 0.5;
        let k = leaves.at.len() as u32;
        let ao = ((l.rank_ao >> 16) & 255) as f32 / 255.0;
        let tint = 0.8 + 0.5 * hash(i as i32, 3, 9);
        let c = (Vec3::from(sp.leaf_summer) * 0.75 + Vec3::from(sp.leaf_spring) * 0.25) * tint;
        leaves.at.extend([
            base,
            base + axis * long * 0.45 + side,
            base + axis * long,
            base + axis * long * 0.45 - side,
        ]);
        // Leaves are lit as part of the crown, not one by one.
        let crown = (base - Vec3::Y * t.height * 0.6).normalize_or(Vec3::Y);
        leaves
            .normal
            .extend([(n * n.dot(crown).signum() + crown).normalize_or(crown); 4]);
        leaves.colour.extend([c; 4]);
        leaves.ambient.extend([Vec3::splat(0.35 + 0.65 * ao); 4]);
        leaves.tris.extend([[k, k + 1, k + 2], [k, k + 2, k + 3]]);
    }
    [bark, leaves]
}

const TUFT: f32 = 1.1;

/// A square of lawn.
fn lawn(seed: i32) -> Drawn {
    let mut d = Drawn {
        stuff: Some(Stuff::Grass),
        ..Drawn::default()
    };
    for i in 0..1500 {
        let r = |k: i32| hash(i, k, seed);
        let root = Vec3::new(r(0) - 0.5, 0.0, r(1) - 0.5) * TUFT;
        let high = 0.055 + 0.075 * r(2) * r(3) + 0.03 * r(4);
        let a = r(5) * 6.283;
        let bend = Vec3::new(a.cos(), 0.0, a.sin()) * high * (0.2 + 0.7 * r(6));
        let side = Vec3::new(-a.sin(), 0.0, a.cos()) * (0.0022 + 0.0022 * r(7));
        let k = d.at.len() as u32;
        let mid = root + Vec3::Y * high * 0.6 + bend * 0.35;
        d.at.extend([
            root - side - Vec3::Y * 0.02,
            root + side - Vec3::Y * 0.02,
            mid - side * 0.8,
            mid + side * 0.8,
            root + Vec3::Y * high + bend,
        ]);
        d.normal
            .extend([Vec3::new(bend.x * 3.0, 0.6, bend.z * 3.0).normalize(); 5]);
        let dry = r(8) * r(8);
        let c = Vec3::new(0.085, 0.19, 0.035).lerp(Vec3::new(0.30, 0.29, 0.10), dry * 0.6)
            * (0.75 + 0.6 * r(9));
        d.colour
            .extend([c * 0.4, c * 0.4, c * 0.9, c * 0.9, c * 1.25]);
        d.ambient.extend([
            Vec3::splat(0.35),
            Vec3::splat(0.35),
            Vec3::splat(0.8),
            Vec3::splat(0.8),
            Vec3::ONE,
        ]);
        d.tris
            .extend([[k, k + 1, k + 3], [k, k + 3, k + 2], [k + 2, k + 3, k + 4]]);
    }
    d
}

impl World {
    /// `props`: things that stand on the walk, already in their places.
    pub fn new(quick: bool, props: Vec<Drawn>) -> Self {
        let shape = Walk;
        let near = Vec2::new(16.0, 62.0);
        let mut drawn = vec![shape.mesh(near, if quick { 0.4 } else { 0.2 })];
        // Land further out, with a hole where the finer ground lies.
        let mut far = shape.mesh(Vec2::new(110.0, 130.0), 1.5);
        let p = far.at.clone();
        far.tris.retain(|t| {
            t.iter().any(|i| p[*i as usize].x.abs() > near.x - 0.1 || p[*i as usize].z.abs() > near.y - 0.1)
        });
        drawn.push(far);
        drawn.extend(props);
        let still = drawn.len();
        let kinds = [
            (&species::MAPLE, 11, 0.40),
            (&species::BIRCH, 5, 0.5),
            (&species::OAK, 8, 0.36),
            (&species::PINE, 3, 0.4),
        ];
        let kinds = &kinds[..if quick { 2 } else { 4 }];
        for t in spread(kinds.len(), |i| tree(kinds[i].0, kinds[i].1, kinds[i].2)) {
            drawn.extend(t);
        }
        let trees = still..drawn.len();
        let lawns = drawn.len()..drawn.len() + 3;
        drawn.extend((0..3).map(lawn));

        let solids = spread(drawn.len(), |i| Solid::new(&drawn[i].at, &drawn[i].tris));
        let here = |solid| Placed {
            solid,
            at: Vec3::ZERO,
            turn: Quat::IDENTITY,
            scale: 1.0,
        };
        let mut placed: Vec<Placed> = (0..still).map(here).collect();
        let mut stand: Vec<(Vec2, f32, usize)> = Vec::new();
        // Two rows along the walk, all of one kind.
        for i in -7i32..=7 {
            for side in [-1.0f32, 1.0] {
                let r = |k: i32| hash(i, k, side as i32 + 5);
                let mut p = Vec2::new(side * (6.6 + 0.4 * r(0)), i as f32 * 8.4 + 1.2 * r(1));
                if p.length() < ROUND + 3.0 {
                    p = p.normalize() * (ROUND + 3.0);
                }
                // The round place stays open to the evening sun.
                let sun = Light::default().sun;
                let shade = -Vec2::new(sun.x, sun.z) / sun.y;
                let k = (-p.dot(shade) / shade.length_squared()).clamp(0.0, 9.0);
                if (p + shade * k).length() < 7.4 {
                    continue;
                }
                stand.push((p, 0.50 + 0.10 * r(2), 0));
            }
        }
        // Woods beyond.
        for i in 0..1500 {
            let r = |k: i32| hash(i, k, 77);
            let p = Vec2::new((r(0) - 0.5) * 200.0, (r(1) - 0.5) * 240.0);
            let d = shape.lip(p);
            let sun = Light::default().sun;
            let shade = -Vec2::new(sun.x, sun.z) / sun.y;
            if (p + shade * (-p.dot(shade) / shade.length_squared()).clamp(0.0, 9.0)).length() < 5.0 || d < 13.0 || r(2) > step(10.0, 34.0, d) * 0.75 + 0.10 || stand.iter().any(|q| q.0.distance(p) < 5.5) {
                continue;
            }
            stand.push((p, (0.42 + 0.22 * r(5)) * if d > 28.0 { 1.35 } else { 1.0 }, (r(3) * kinds.len() as f32) as usize));
        }
        for (i, (p, scale, kind)) in stand.into_iter().enumerate() {
            let at = Vec3::new(p.x, shape.base(p) - 0.08, p.y);
            let turn = Quat::from_rotation_y(hash(i as i32, 4, 31) * 6.283);
            for part in 0..2 {
                placed.push(Placed { solid: trees.start + kind * 2 + part, at, turn, scale });
            }
        }
        let all: Vec<&Solid> = solids.iter().collect();
        let rough = Scene::new(&all, placed.clone());
        if !quick {
            let n = (72.0 / TUFT) as i32;
            for i in -n / 2..n / 2 {
                for k in -n..n {
                    let p = Vec2::new(i as f32 + 0.5, k as f32 + 0.5) * TUFT * 0.94;
                    let d = shape.lip(p);
                    let r = |k2: i32| hash(i, k, k2);
                    if d < 0.62 || d > 26.0 {
                        continue;
                    }
                    let n = shape.normal(p);
                    placed.push(Placed {
                        solid: lawns.start + (r(1) * 3.0) as usize,
                        at: Vec3::new(p.x, shape.base(p), p.y),
                        turn: Quat::from_rotation_arc(Vec3::Y, n)
                            * Quat::from_rotation_y(
                                (r(2) * 4.0).floor() * std::f32::consts::FRAC_PI_2,
                            ),
                        scale: 1.0,
                    });
                }
            }
        }
        let mut w = Self {
            shape,
            light: Light::default(),
            drawn,
            solids,
            placed,
            rough,
            dirs: sphere(96),
            marks: vec![],
            now: 0.0, shoes: vec![],
        };
        for i in 0..still {
            let light = w.ambient(&w.drawn[i], None);
            w.drawn[i].ambient = light;
        }
        w
    }

    /// Light from everywhere but the sun on each point of `d`, with `more` in the way.
    pub fn ambient(&self, d: &Drawn, more: Option<(&Scene, &[&Solid])>) -> Vec<Vec3> {
        let solids: Vec<&Solid> = self.solids.iter().collect();
        let sky: Vec<Vec3> = self
            .dirs
            .iter()
            .map(|s| self.light.sky(*s, false))
            .collect();
        // Sunlit concrete seen from anywhere.
        let ground = Vec3::new(0.40, 0.36, 0.31)
            * (self.light.sun_colour * self.light.sun.y * 0.75 + Vec3::new(0.35, 0.42, 0.55));
        const LOT: usize = 256;
        let mut used = vec![d.tris.is_empty(); d.at.len()];
        for i in d.tris.iter().flatten() {
            used[*i as usize] = d.between.get(*i as usize).is_none_or(|[a, b]| a == b);
        }
        let every = if more.is_some() { 2 } else { 1 };
        let mut light = spread(d.at.len().div_ceil(LOT), |lot| {
            (lot * LOT..((lot + 1) * LOT).min(d.at.len()))
                .map(|i| {
                    if !used[i] {
                        return Vec3::ZERO;
                    }
                    let (n, from) = (d.normal[i], d.at[i] + d.normal[i] * 0.004);
                    let (mut sum, mut all) = (Vec3::ZERO, 0.0);
                    for (s, sky) in self.dirs.iter().zip(&sky).step_by(every) {
                        let c = n.dot(*s);
                        if c <= 0.0 {
                            continue;
                        }
                        all += c;
                        if more
                            .is_some_and(|(m, solids)| m.hit(solids, from, *s, 1.5, true).is_some())
                        {
                            sum += ground * 0.22 * c;
                            continue;
                        }
                        // Things near a skater: only the ground matters beyond that.
                        let far = if more.is_some() { 6.0 } else { 40.0 };
                        let low = s.y < 0.0;
                        sum += c * match self.rough.hit(&solids, from, *s, far, true) {
                            None if low => ground,
                            None => *sky,
                            Some(_) => ground * if low { 0.85 } else { 0.5 },
                        };
                    }
                    sum / all.max(1e-3)
                })
                .collect::<Vec<_>>()
        })
        .concat();
        for (i, [a, b]) in d.between.iter().enumerate() {
            light[i] = (light[*a as usize] + light[*b as usize]) * 0.5;
        }
        light
    }

    /// Stone slabs, laid in courses along the walk and in rings on the round
    /// place, with joints, worn edges and cracks mended with gold: colour,
    /// normal, roughness, mirror strength.
    fn paving(&self, p: Vec3, px: f32) -> (Vec3, Vec3, f32, Vec3) {
        let q = Vec2::new(p.x, p.z);
        let r = q.length();
        let on_round = r < ROUND;
        // Slab: which one, distance to its nearest edge, and the way out over that edge.
        let (id, edge, out, band, centre) = if on_round {
            const RING: f32 = 0.60;
            let k = (r / RING).floor().max(0.0);
            if k < 1.0 {
                ((0, 0), RING - r, Vec2::ZERO, 0, Vec2::ZERO)
            } else {
                let parts = (k * 6.0).min(66.0).floor();
                let a = (q.y.atan2(q.x) / std::f32::consts::TAU + 0.5 + 0.5 * (k % 2.0) / parts).rem_euclid(1.0) * parts;
                let (i, f) = (a.floor(), a.fract());
                let arc = std::f32::consts::TAU * r / parts;
                let (across, along) = ((r / RING).fract() * RING, f * arc);
                let radial = q / r;
                let round = Vec2::new(-radial.y, radial.x);
                let e = [(across, -radial), (RING - across, radial), (along, -round), (arc - along, round)];
                let near = e.iter().min_by(|a, b| a.0.total_cmp(&b.0)).copied().unwrap_or((1.0, Vec2::ZERO));
                let mid = ((i + 0.5) / parts - 0.5 - 0.5 * (k % 2.0) / parts) * std::f32::consts::TAU;
                ((k as i32, i as i32), near.0, near.1, k as i32, Vec2::from_angle(mid) * (k + 0.5) * RING)
            }
        } else {
            const COURSE: f32 = 0.78;
            const LONG: f32 = 1.17;
            let row = (q.y / COURSE).floor();
            let x = q.x / LONG + 0.5 * row.rem_euclid(2.0) + 0.17 * hash(row as i32, 1, 4);
            let (i, f) = (x.floor(), x - x.floor());
            let across = (q.y / COURSE).fract().rem_euclid(1.0) * COURSE;
            let e = [(across, Vec2::NEG_Y), (COURSE - across, Vec2::Y), (f * LONG, Vec2::NEG_X), ((1.0 - f) * LONG, Vec2::X)];
            let near = e.iter().min_by(|a, b| a.0.total_cmp(&b.0)).copied().unwrap_or((1.0, Vec2::ZERO));
            let mid = Vec2::new((i + 0.5 - 0.5 * row.rem_euclid(2.0) - 0.17 * hash(row as i32, 1, 4)) * LONG, (row + 0.5) * COURSE);
            ((i as i32, row as i32 + 500), near.0, near.1, -1, mid)
        };
        let h = |k: i32| hash(id.0, id.1, k);
        let a = At {
            p: [p.x * 0.9 + h(1) * 7.0, p.z * 0.9 + h(2) * 7.0, p.y * 0.8],
            n: [0.0, 0.0, 1.0],
            half: [40.0, 40.0, 1.0],
            seed: 3,
            px,
            ..At::default()
        };
        let l = look(Matter::Concrete, &a);
        let grey = Vec3::from(l.albedo).element_sum() / 3.0 / 0.36;
        let fine = Vec3::new(l.normal[0], l.normal[2], l.normal[1]);
        // Warm sandstone, every slab its own tone, bedding in the stone.
        let bed = fbm(Vec3::new(q.x * 1.4 + h(3) * 9.0, h(4) * 9.0, q.y * 6.0), 4);
        let cloud = fbm(p * 0.8 + 3.0, 3);
        let tone = Vec3::new(0.40, 0.315, 0.235).lerp(Vec3::new(0.33, 0.30, 0.28), h(5));
        let mut c = tone * (0.80 + 0.34 * h(6)) * (0.70 + 0.34 * bed + 0.24 * cloud) * (0.62 + 0.38 * grey);
        let (mut rough, mut shine) = (0.62, Vec3::splat(0.035));
        // Two rings of glazed tile on the round place.
        if band == 6 || band == 13 {
            let glaze = if band == 6 { Vec3::new(0.0, 0.36, 0.44) } else { Vec3::new(0.62, 0.03, 0.24) };
            let worn = step(0.56, 0.70, fbm(p * 5.0, 4));
            let k = 0.92 * (1.0 - 0.6 * worn);
            c = c.lerp(glaze * (0.7 + 0.6 * h(7)) * (0.75 + 0.5 * cloud), k);
            rough = 0.62 - 0.38 * k;
        }
        let mut n = Vec3::Y.lerp(fine, 0.42).normalize_or(Vec3::Y);
        // No two slabs lie quite level; their edges are worn round.
        let tilt = Vec2::new(h(8) - 0.5, h(9) - 0.5) * 0.030;
        let wear = 0.012 + 0.010 * noise(p * 6.0);
        let round = step(wear * 1.9, 0.004, edge);
        let lean = out * 0.62 * round + tilt;
        n = (n + Vec3::new(lean.x, 0.0, lean.y)).normalize();
        c *= 1.0 - 0.25 * round;
        // Joint: sand, here and there moss.
        let gap = 1.0 - step(0.0035, 0.0065 + px * 0.6, edge + 0.0015 * (noise(p * 40.0) - 0.5));
        if gap > 0.0 {
            let moss = step(0.52, 0.66, fbm(p * 0.7 + 21.0, 3));
            let sand = Vec3::new(0.085, 0.068, 0.050).lerp(Vec3::new(0.045, 0.085, 0.022), moss);
            c = c.lerp(sand * (0.7 + 0.6 * noise(p * 160.0)), gap);
            n = n.lerp(Vec3::Y, gap).normalize();
            rough += 0.3 * gap;
        }
        // Some slabs broke once. The crack is filled with gold.
        if h(10) > 0.84 {
            // Straight across the slab, breaking off to the side here and there.
            let way = Vec2::from_angle(h(11) * std::f32::consts::PI);
            let (along, over) = ((q - centre).dot(way), (q - centre).dot(way.perp()));
            let walk = |x: f32| {
                let n = |f: f32, k: f32| noise(Vec3::new(x * f + 40.0 * h(12), k, 3.0)) - 0.5;
                0.17 * n(2.6, 1.0) + 0.055 * n(11.0, 2.0) + 0.012 * n(47.0, 5.0)
            };
            // A second crack leaves the first halfway.
            let fork = along - 0.04;
            let side = if h(13) > 0.45 && fork > 0.0 { (over - walk(0.04) - fork * (0.75 + 0.7 * h(14)) - walk(fork + 9.0) + walk(9.0)).abs() * 0.72 } else { 9.0 };
            let off = (over - walk(along)).abs().min(side);
            let half = 0.0046 + 0.0050 * noise(p * 7.0);
            let gold = (1.0 - step(half - 0.0006, half + 0.0006 + px * 0.6, off)) * (1.0 - gap);
            if gold > 0.0 {
                shine = shine.lerp(Vec3::new(1.0, 0.70, 0.27) * (0.8 + 0.3 * noise(p * 70.0)), gold);
                c = c.lerp(Vec3::new(0.30, 0.17, 0.035), gold);
                rough = rough * (1.0 - gold) + 0.30 * gold;
                let bump = Vec3::new(noise(p * 55.0) - 0.5, 0.0, noise(p * 55.0 + 9.0) - 0.5) * 0.5;
                n = (n + bump * gold).normalize();
            }
        }
        // Dust and grass clippings blown in from the sides.
        let side = step(0.9, 0.0, -self.shape.lip(q)) * step(0.42, 0.66, fbm(p * 2.6, 4));
        c = c.lerp(Vec3::new(0.10, 0.085, 0.045), 0.6 * side);
        (c, n, rough, shine)
    }

    /// Light the marks give off at `p`.
    fn glow(&self, p: Vec3, px: f32) -> Vec3 {
        let q = Vec2::new(p.x, p.z);
        let mut sum = Vec3::ZERO;
        for m in &self.marks {
            match *m {
                Mark::Print { at, born } => {
                    let age = self.now - born;
                    let d = q.distance(at);
                    if !(0.0..2.6).contains(&age) || d > 0.42 {
                        continue;
                    }
                    let fade = step(2.6, 1.0, age);
                    // A ring that opens as the foot lands, and a soft light in it.
                    let r = 0.105 + 0.085 * (1.0 - (-age * 9.0).exp());
                    let line = 1.0 - step(0.007, 0.012 + px, (d - r).abs());
                    let soft = (-(d / 0.15).powi(2)).exp();
                    sum += Vec3::new(0.05, 1.5, 1.35) * fade * (line * 1.5 + soft * (0.07 + 1.0 * (-age * 6.0).exp()));
                }
                Mark::Slide { from, to, born } => {
                    let age = self.now - born;
                    if !(0.0..3.2).contains(&age) {
                        continue;
                    }
                    let along = to - from;
                    let k = ((q - from).dot(along) / along.length_squared().max(1e-9)).clamp(0.0, 1.0);
                    let d = q.distance(from + along * k);
                    if d > 0.16 {
                        continue;
                    }
                    let line = 1.0 - step(0.020, 0.028 + px, d);
                    // Pieces of one streak meet, so the brightest counts, not the sum.
                    let c = Vec3::new(2.3, 0.10, 0.16) * step(3.2, 2.0, age) * (line + 0.20 * (-(d / 0.07).powi(2)).exp());
                    sum = sum.max(c);
                }
            }
        }
        sum
    }

    /// Ground colour away from the concrete.
    fn earth(&self, p: Vec3) -> Vec3 {
        let k = fbm(p * 0.35, 4);
        Vec3::new(0.055, 0.105, 0.028).lerp(Vec3::new(0.125, 0.135, 0.050), k)
            * (0.8 + 0.4 * noise(p * 6.0))
    }
}

/// A shaded point: reflectance, bent normal, roughness, mirror strength, how much
/// light goes through.
pub struct Surface {
    pub at: Vec3,
    pub colour: Vec3,
    pub normal: Vec3,
    pub ambient: Vec3,
    pub rough: f32,
    pub shine: Vec3,
    pub through: f32,
    pub glow: Vec3,
}

impl World {
    /// What is at a hit on `d`, as it stands at `place`.
    pub fn surface(
        &self,
        d: &Drawn,
        place: &Placed,
        h: &Hit,
        o: Vec3,
        dir: Vec3,
        px: f32,
    ) -> Surface {
        let t = d.tris[h.tri as usize].map(|i| i as usize);
        let w = [1.0 - h.u - h.v, h.u, h.v];
        let mix = |v: &[Vec3]| v[t[0]] * w[0] + v[t[1]] * w[1] + v[t[2]] * w[2];
        let at = o + dir * h.t;
        let mut n = (place.turn * mix(&d.normal)).normalize_or(-dir);
        let mut colour = mix(&d.colour);
        let stuff = d.stuff.unwrap_or(Stuff::Block);
        let mut ambient = mix(&d.ambient);
        let (mut rough, mut shine, mut through, mut glow) = (0.8, Vec3::splat(0.035), 0.0, Vec3::ZERO);
        match stuff {
            Stuff::Ground => {
                let lip = self.shape.lip(Vec2::new(at.x, at.z));
                if lip < 0.0 {
                    (colour, n, rough, shine) = self.paving(at, px);
                    glow = self.glow(at, px);
                } else {
                    colour = self.earth(at);
                }
            }
            Stuff::Block => {}
            Stuff::Steel => {
                // Polished: it shows the sky, the woods and the sunlit stone.
                let k = fbm(at * 40.0, 3);
                shine = colour;
                colour *= 0.04;
                rough = 0.16 + 0.10 * k;
                let r = dir - n * 2.0 * dir.dot(n);
                let woods = Vec3::new(0.05, 0.075, 0.04);
                let stone = Vec3::new(0.95, 0.70, 0.46);
                let seen = if r.y > 0.0 {
                    woods.lerp(self.light.sky(r, true) * 1.15, step(0.16, 0.42, r.y))
                } else {
                    woods.lerp(stone, step(-0.03, -0.30, r.y))
                };
                glow = seen * shine;
                ambient *= 0.02;
            }
            Stuff::Skin => {
                rough = 0.50;
                through = 0.35;
            }
            Stuff::Cloth => {
                // Jersey: a fine rib, a little sheen at the edge.
                let rib = noise(at * 900.0) * step(0.0016, 0.0004, px);
                colour *= 0.90 + 0.2 * rib;
                rough = 0.95;
                shine = Vec3::splat(0.02);
            }
            Stuff::Rubber => {
                rough = 0.55;
                if colour.z < 0.0 {
                    let upper = self.shoes.get(colour.y.round() as usize).copied().unwrap_or(Vec3::splat(0.2));
                    colour = Vec3::splat(0.72).lerp(upper, step(-0.4, 0.4, colour.x));
                }
            }
            Stuff::Eye => {
                rough = 0.06;
                shine = Vec3::splat(0.05);
            }
            Stuff::Hair => {
                rough = 0.42;
                through = 0.3;
                shine = Vec3::splat(0.05);
            }
            Stuff::Grip => {
                let k = noise(at * 1500.0);
                colour = Vec3::splat(0.022 + 0.020 * k);
                rough = 0.9;
            }
            Stuff::Wood => {}
            Stuff::Bark => {
                // Furrows that run up the trunk, plates between them.
                let up = |p: Vec3| {
                    let q = p + Vec3::new(noise(p * 3.0), 0.0, noise(p * 3.0 + 5.0)) * 0.10;
                    let ridge = 1.0 - (2.0 * noise(q * Vec3::new(17.0, 2.6, 17.0)) - 1.0).abs();
                    0.7 * ridge + 0.3 * noise(q * Vec3::new(46.0, 13.0, 46.0))
                };
                let (h, e) = (up(at), 0.006);
                let steep = Vec3::new(up(at + Vec3::X * e) - h, up(at + Vec3::Y * e) - h, up(at + Vec3::Z * e) - h) / e;
                let k = step(0.012, 0.003, px);
                n = (n - steep * 0.022 * k).normalize_or(n);
                colour *= 0.52 + 0.75 * h * (0.75 + 0.5 * noise(at * 1.3));
                let green = step(0.5, 0.7, fbm(at * 1.7, 3)) * step(2.4, 0.2, at.y);
                colour = colour.lerp(Vec3::new(0.055, 0.085, 0.025), 0.45 * green);
                rough = 0.92;
            }
            Stuff::Paint => rough = 0.30,
            Stuff::Leaf | Stuff::Grass => {
                through = 0.55;
                rough = 0.6;
                // The crown's own shade times the open sky.
                let sky = Vec3::new(0.42, 0.50, 0.62);
                ambient *= sky * 0.9;
                if n.dot(dir) > 0.0 && stuff == Stuff::Grass {
                    n = -n;
                }
                if stuff == Stuff::Grass {
                    n = (n + Vec3::Y * 1.2).normalize();
                }
            }
        }
        if stuff == Stuff::Bark {
            ambient = Vec3::new(0.30, 0.33, 0.38);
        }
        if stuff == Stuff::Hair && n.dot(dir) > 0.0 {
            // The inside of the hair, seen past the face: little light gets there.
            n = -n;
            ambient *= 0.30;
            colour *= 0.55;
            through = 0.1;
            (shine, rough) = (Vec3::ZERO, 1.0);
        }
        if n.dot(dir) > 0.0 && !matches!(stuff, Stuff::Leaf | Stuff::Grass) {
            n = (n - dir * n.dot(dir) * 1.02).normalize_or(-dir);
        }
        Surface {
            at,
            colour,
            normal: n,
            ambient,
            rough,
            shine,
            through,
            glow,
        }
    }

    /// Light a surface sends along `-dir`; `sun` is how much of the sun reaches it.
    pub fn shade(&self, s: &Surface, dir: Vec3, sun: f32) -> Vec3 {
        let (n, l, v) = (s.normal, self.light.sun, -dir);
        let nl = n.dot(l);
        let wrap = 0.35 * s.through;
        let lit = ((nl + wrap) / (1.0 + wrap)).max(0.0)
            + if s.through > 0.5 {
                0.45 * (-nl).max(0.0)
            } else {
                0.0
            };
        let direct = self.light.sun_colour * sun;
        let mut c = s.colour * (direct * lit + s.ambient);
        // GGX highlight.
        let h = (l + v).normalize_or(n);
        let (nh, nv, vh) = (n.dot(h).max(0.0), n.dot(v).max(0.05), v.dot(h).max(0.0));
        let a = (s.rough * s.rough).max(0.004);
        let d = a * a / (std::f32::consts::PI * (nh * nh * (a * a - 1.0) + 1.0).powi(2));
        let fresnel =
            |c: f32| s.shine + (Vec3::ONE - s.shine) * (1.0 - c).powi(5) * (1.0 - s.rough * 0.7);
        if nl > 0.0 {
            let k = (s.rough + 1.0).powi(2) / 8.0;
            let g = 1.0 / ((nl * (1.0 - k) + k) * (nv * (1.0 - k) + k) * 4.0);
            c += direct * nl * fresnel(vh) * (d * g).min(40.0);
        }
        // The sky mirrored, dimmed where little sky is seen.
        let r = dir - n * 2.0 * dir.dot(n);
        let open = (s.ambient.element_sum() / 1.6).min(1.0);
        let up = self
            .light
            .sky(Vec3::new(r.x, r.y.abs().max(0.02), r.z).normalize(), false);
        let seen = if r.y > 0.0 {
            up
        } else {
            Vec3::new(0.40, 0.36, 0.31)
        };
        c + seen * fresnel(nv) * open * (1.0 - 0.75 * s.rough)
    }
}
