// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The park as a place: concrete, paint, steel, grass, trees, sky and light,
//! and what a ray sees of it.

use crate::people::{Drawn, Stuff};
use crate::trace::{Hit, Placed, Scene, Solid};
use bevy_math::{Quat, Vec2, Vec3};
use foreplay_flora::{grow, species};
use foreplay_skate::SkateMesh;
use foreplay_skate::park::{ObstacleKind, Park};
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
            sun: Vec3::new(-0.52, 0.52, 0.62).normalize(),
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

/// Everything that stands still, and the shapes that move are added per frame.
pub struct World {
    pub park: Park,
    pub light: Light,
    pub drawn: Vec<Drawn>,
    pub solids: Vec<Solid>,
    /// Which drawn mesh each still solid shows, and where.
    pub placed: Vec<Placed>,
    /// Without the grass, for the light on things.
    pub rough: Scene,
    dirs: Vec<Vec3>,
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

fn concrete(m: SkateMesh, stuff: Stuff, colour: Vec3) -> Drawn {
    let n = m.positions.len();
    Drawn::new(stuff, m.positions, m.normals, vec![colour; n], m.triangles)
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
    pub fn new(park: Park, quick: bool) -> Self {
        // Fine ground a little way past the deck.
        let near = park.shape.spec.half + Vec2::new(5.5, 5.0);
        let steel = Vec3::new(0.56, 0.57, 0.60);
        let mut drawn = vec![
            concrete(
                park.ground_mesh(near, if quick { 0.12 } else { 0.06 }),
                Stuff::Ground,
                Vec3::ONE,
            ),
            concrete(park.steel_mesh(), Stuff::Steel, steel),
        ];
        for kind in [ObstacleKind::Ledge, ObstacleKind::ManualPad] {
            if let Some(obstacle) = park.obstacle(kind) {
                drawn.push(concrete(
                    park.block_mesh(&obstacle),
                    Stuff::Block,
                    Vec3::ONE,
                ));
            }
        }
        // Land further out, with a hole where the fine ground lies.
        let mut far = park.ground_mesh(Vec2::new(90.0, 90.0), 0.75);
        let p = far.positions.clone();
        far.triangles.retain(|t| {
            t.iter().any(|i| {
                p[*i as usize].x.abs() > near.x - 0.1 || p[*i as usize].z.abs() > near.y - 0.1
            })
        });
        drawn.push(concrete(far, Stuff::Ground, Vec3::ONE));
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
        let shape = park.shape.clone();
        // Trees in loose rows round the park, more of them further out.
        let mut stand: Vec<Vec2> = Vec::new();
        for i in 0..900 {
            let r = |k: i32| hash(i, k, 77);
            let p = Vec2::new(r(0) - 0.5, r(1) - 0.5) * (131.5 + park.shape.spec.half.x);
            let d = shape.lip(p);
            if d < 9.5
                || r(2) > step(6.0, 30.0, d) * 0.7 + 0.12
                || stand.iter().any(|q| q.distance(p) < 5.5)
            {
                continue;
            }
            stand.push(p);
            let kind = (r(3) * kinds.len() as f32) as usize;
            let at = Vec3::new(p.x, shape.base(p) - 0.08, p.y);
            let turn = Quat::from_rotation_y(r(4) * 6.283);
            let scale = (0.42 + 0.22 * r(5)) * if d > 25.0 { 1.35 } else { 1.0 };
            for part in 0..2 {
                placed.push(Placed {
                    solid: trees.start + kind * 2 + part,
                    at,
                    turn,
                    scale,
                });
            }
        }
        let all: Vec<&Solid> = solids.iter().collect();
        let rough = Scene::new(&all, placed.clone());
        if !quick {
            let n = (62.0 / TUFT) as i32;
            for i in -n..n {
                for k in -n..n {
                    let p = Vec2::new(i as f32 + 0.5, k as f32 + 0.5) * TUFT * 0.94;
                    let d = shape.lip(p);
                    let r = |k2: i32| hash(i, k, k2);
                    if d < 4.0 || d > 34.0 {
                        continue;
                    }
                    let n = park.field.normal(p.x, p.y);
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
            park,
            light: Light::default(),
            drawn,
            solids,
            placed,
            rough,
            dirs: sphere(96),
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

    /// Paint on the concrete: colour and how much of it is left.
    fn paint(&self, p: Vec3, d: f32) -> (Vec3, f32) {
        let q = Vec2::new(p.x, p.z);
        let edge = |x: f32, half: f32| 1.0 - step(half - 0.006, half + 0.006, x.abs());
        let (pink, cyan, lime, violet) = (
            Vec3::new(0.86, 0.02, 0.28),
            Vec3::new(0.0, 0.52, 0.72),
            Vec3::new(0.52, 0.80, 0.02),
            Vec3::new(0.24, 0.05, 0.72),
        );
        let mut c = (Vec3::ZERO, 0.0f32);
        let mut lay = |colour: Vec3, k: f32| {
            if k > 0.0 {
                c = (c.0.lerp(colour, k), c.1.max(k));
            }
        };
        let (bowl, r) = self.park.shape.circles[0];
        let from = q.distance(bowl);
        if d < 0.0 {
            // Three bands run round the walls and swell towards the deep end.
            let swell = 0.5 + 0.9 * step(16.0, 3.0, from);
            let bent = d + 0.10 * swell * (p.x * 0.55 + p.z * 0.35).sin();
            lay(pink, edge(bent + 0.55, 0.115 * swell));
            lay(cyan, edge(bent + 0.55 + 0.27 * swell, 0.105 * swell));
            lay(lime, edge(bent + 0.55 + 0.50 * swell, 0.060 * swell));
            // Rings on the floor of the bowl, cut by a wave.
            let k = from / r + 0.035 * (q.x * 1.3 + q.y * 0.9).sin();
            if q.y - bowl.y < 0.45 * (q.x * 0.8).sin() {
                lay(violet, step(0.445, 0.44, k));
                lay(pink, step(0.335, 0.33, k));
                lay(cyan, step(0.225, 0.22, k));
                lay(lime, step(0.115, 0.11, k));
            }
        }
        // Wheels and weather take it off.
        let worn = fbm(p * Vec3::new(2.1, 2.1, 2.1), 4) * 0.6 + fbm(p * 11.0, 3) * 0.4;
        c.1 *= 1.0 - step(0.50, 0.66, worn) * 0.75;
        c
    }

    /// Colour, normal, roughness of poured concrete; `px` is a pixel's width there.
    fn concrete(&self, p: Vec3, n: Vec3, px: f32, block: bool) -> (Vec3, Vec3, f32) {
        let a = At {
            p: [p.x * 0.8, p.z * 0.8, p.y * 0.8],
            n: [n.x, n.z, n.y],
            half: [40.0, 40.0, 1.0],
            seed: if block { 5 } else { 3 },
            px,
            ..At::default()
        };
        let l = look(Matter::Concrete, &a);
        let mut c = Vec3::from(l.albedo);
        let fine = Vec3::new(l.normal[0], l.normal[2], l.normal[1]);
        // Smooth trowel: the pattern of the broom only just shows.
        let mut n = n.lerp(fine, if block { 0.0 } else { 0.35 }).normalize_or(n);
        let grey = c.element_sum() / 3.0;
        let cloudy = fbm(p * 0.55 + 4.0, 4);
        let blotch = fbm(p * 2.7 + 9.0, 3);
        c = Vec3::new(0.415, 0.385, 0.345)
            * (if block {
                0.90 + 0.10 * grey / 0.36
            } else {
                0.55 + 0.45 * grey / 0.36
            })
            * (0.72 + 0.38 * cloudy + 0.20 * blotch);
        let mut rough = 0.62;
        let d = self.park.shape.lip(Vec2::new(p.x, p.z));
        if !block {
            let (paint, left) = self.paint(p, d);
            c = c.lerp(paint * (0.75 + 0.35 * blotch), left * 0.93);
            rough -= 0.18 * left;
            // Saw cuts, and the pour's edge under the pipe.
            let cut = |x: f32, every: f32| {
                let x = (x / every - (x / every).round()) * every;
                1.0 - step(0.0025, 0.0045 + px * 0.6, x.abs())
            };
            let bend = 0.02 * (p.x * 1.1).sin();
            let line = if d < -2.0 {
                cut(p.x + bend, 3.3).max(cut(p.z, 3.1))
            } else if d > 0.0 {
                cut(p.x + p.z * 0.1, 2.9).max(1.0 - step(0.003, 0.006 + px, (d - 1.6).abs()))
            } else {
                cut(p.x * 0.9 - p.z * 0.7, 3.7)
            };
            c *= 1.0 - 0.62 * line;
            // A few cracks wander off the cuts.
            let vein = |p: Vec3| noise(p * 0.55) + 0.22 * noise(p * 2.3) + 0.05 * noise(p * 11.0);
            let (w, e) = (vein(p), 0.02);
            let steep =
                Vec2::new(vein(p + Vec3::X * e) - w, vein(p + Vec3::Z * e) - w).length() / e;
            let crack = 1.0
                - step(
                    0.0010,
                    0.0024 + px * 0.7,
                    (w - 0.62).abs() / steep.max(0.15),
                );
            c *= 1.0
                - 0.55 * crack * step(0.54, 0.60, noise(p * 0.19 + 30.0)) * step(0.15, 0.3, steep);
            // Black rubber where everybody turns: under the lip and in the bowl.
            let lane = step(-1.5, -0.35, d) * step(0.10, -0.05, d);
            let streak = fbm(
                Vec3::new(p.x * 0.9 + p.z * 0.4, p.y * 6.0, p.z * 0.9 - p.x * 0.4) * 2.2,
                4,
            );
            c *= 1.0 - (0.42 * lane + 0.10) * step(0.50, 0.70, streak);
            // Water stains run down the walls.
            if d < -0.02 && d > -1.8 {
                let run = fbm(Vec3::new(p.x * 5.0, p.y * 0.4, p.z * 5.0), 3);
                c *= 1.0 - 0.30 * step(0.55, 0.75, run) * step(-1.8, -0.2, d);
            }
        } else {
            // Waxed and blackened edges.
            let o = self
                .park
                .shape
                .obstacles
                .iter()
                .min_by(|a, b| {
                    a.at.distance(Vec2::new(p.x, p.z))
                        .total_cmp(&b.at.distance(Vec2::new(p.x, p.z)))
                })
                .copied();
            if let Some(o) = o {
                let q = Vec2::new(p.x, p.z) - o.at;
                let side = (q.dot(Vec2::new(-o.along().y, o.along().x))).abs();
                let top = p.y - self.park.shape.base(Vec2::new(p.x, p.z)) - o.height;
                let edge = step(0.07, 0.0, o.half.y - side) * step(-0.075, -0.004, top);
                let wax = edge
                    * (0.55
                        + 0.45
                            * fbm(
                                Vec3::new(q.dot(o.along()) * 5.0, top * 30.0, side * 30.0),
                                3,
                            ));
                c = c.lerp(Vec3::new(0.055, 0.050, 0.055), wax * 0.75);
                rough -= 0.30 * wax;
                // Cast in a form: small air holes, a joint every 1.2 m, drips.
                let l = q.dot(o.along());
                let hole = step(0.80, 0.86, noise(Vec3::new(l, p.y, side) * 70.0))
                    * step(0.45, 0.6, noise(Vec3::new(l, p.y, side) * 7.0));
                let joint = 1.0
                    - step(
                        0.0025,
                        0.0045 + px * 0.6,
                        ((l / 1.2).fract() - 0.5).abs() * 1.2,
                    );
                let run = step(0.52, 0.74, fbm(Vec3::new(l * 9.0, p.y * 0.8, side), 3))
                    * step(-0.38, -0.02, top);
                c *= (1.0 - 0.45 * hole) * (1.0 - 0.5 * joint) * (1.0 - 0.28 * run);
                // One end painted.
                let band = step(o.half.x - 0.34, o.half.x - 0.33, q.dot(o.along()).abs());
                // Chipped in small flakes, more of them near the edge.
                let flake =
                    0.6 * fbm(p * 9.0, 4) + 0.4 * fbm(p * 45.0, 3) + 0.07 * step(-0.10, 0.0, top);
                let kept = 1.0 - 0.9 * step(0.56, 0.62, flake);
                c = c.lerp(
                    Vec3::new(0.86, 0.02, 0.28) * (0.85 + 0.15 * noise(p * 3.0)),
                    band * 0.9 * kept * (1.0 - wax),
                );
            }
        }
        if n.y < 0.0 {
            n = -n;
        }
        (c, n, rough)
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
        let (mut rough, mut shine, mut through) = (0.8, Vec3::splat(0.035), 0.0);
        match stuff {
            Stuff::Ground => {
                let lip = self.park.shape.lip(Vec2::new(at.x, at.z));
                let edge = 3.75 + 0.10 * (at.x * 1.3).sin();
                if lip < edge {
                    (colour, n, rough) = self.concrete(at, n, px, false);
                    colour = colour.lerp(
                        self.earth(at),
                        step(edge - 0.10, edge, lip + 0.05 * noise(at * 9.0)),
                    );
                } else {
                    colour = self.earth(at);
                }
            }
            Stuff::Block => (colour, n, rough) = self.concrete(at, n, px, true),
            Stuff::Steel => {
                // Ground bright by trucks on top, dull below.
                let k = fbm(at * Vec3::new(30.0, 60.0, 30.0), 3);
                shine = colour * (0.75 + 0.3 * k);
                colour *= 0.10;
                rough = 0.28 + 0.25 * k;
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
            Stuff::Rubber => rough = 0.55,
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
            Stuff::Wood | Stuff::Bark => {}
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
