// SPDX-License-Identifier: MPL-2.0
//! Light in a finished cave, baked from its distance grid: how much of the sky each place sees,
//! what the lamps give it, and what comes back off the walls. A game stores it per vertex.

use bevy_math::Vec3;
use foreplay_quarry::grid::{Grid, layers};

/// A lamp with a power such that `power / distance²` is the light on a face turned to it, from about a metre away.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lamp {
    pub at: Vec3,
    pub power: f32,
}

/// Baked light. Ask it with [`Light::at`].
#[derive(Clone, Debug)]
pub struct Light<'c> {
    grid: &'c Grid,
    lamps: Vec<Lamp>,
    origin: Vec3,
    n: [usize; 3],
    /// Sky seen and light off the walls at each probe; NaN in rock.
    probe: Vec<[f32; 2]>,
}

/// What reaches a point of the wall.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Lit {
    /// Share of the open sky that reaches it, directly or off the walls, 0..1.
    pub sky: f32,
    /// Light from the lamps, directly and off the walls.
    pub lamp: f32,
}

const STEP: f32 = 0.6;
const RAYS: usize = 64;

/// Directions, hit points and lamp visibility are fixed for all three rounds. Only the probe
/// samples at the wall change. Keep rays in their original order, including sky contributions.
#[derive(Clone, Copy)]
enum Path {
    Dark,
    Sky,
    Wall { at: Vec3, direct: f32 },
}

#[derive(Default)]
struct TracedLayer {
    /// The remaining cells use the original per-round traversal.
    through: usize,
    paths: Vec<(usize, Box<[Path; RAYS]>)>,
}

/// Where a ray meets rock: distance, or none when it leaves the cave.
fn march(g: &Grid, from: Vec3, d: Vec3, far: f32) -> Option<f32> {
    let end = g.origin + Vec3::new(g.n[0] as f32, g.n[1] as f32, g.n[2] as f32) * g.h;
    let mut t = 0.0;
    while t < far {
        let p = from + d * t;
        if p.cmplt(g.origin).any() || p.cmpgt(end).any() {
            return None;
        }
        let s = g.sample(p);
        if s <= 0.0 {
            return Some(t);
        }
        t += (s * 0.9).max(g.h * 0.4);
    }
    None
}

fn ray(k: usize) -> Vec3 {
    let y = 1.0 - (2.0 * k as f32 + 1.0) / RAYS as f32;
    let r = (1.0 - y * y).sqrt();
    let a = k as f32 * 2.399_963;
    Vec3::new(libm::cosf(a) * r, y, libm::sinf(a) * r)
}

impl<'c> Light<'c> {
    /// `albedo` is the share of light the walls give back.
    #[must_use]
    pub fn bake(grid: &'c Grid, lamps: &[Lamp], albedo: f32) -> Self {
        // Very large, open caves may exceed this temporary budget. Trace excess probes on
        // demand so peak scratch space stays bounded and all probes keep all rays.
        const PATH_BUDGET: usize = 64 * 1024 * 1024;
        // Allow for layer headers, indices and spare pointer capacity.
        Self::bake_bounded(
            grid,
            lamps,
            albedo,
            PATH_BUDGET / (size_of::<[Path; RAYS]>() + 192),
        )
    }

    fn bake_bounded(grid: &'c Grid, lamps: &[Lamp], albedo: f32, max_cached: usize) -> Self {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let size = Vec3::new(grid.n[0] as f32, grid.n[1] as f32, grid.n[2] as f32) * grid.h;
        let n = [size.x, size.y, size.z].map(|s| (s / STEP) as usize + 2);
        let mut l = Self {
            grid,
            lamps: lamps.to_vec(),
            origin: grid.origin,
            n,
            probe: vec![[f32::NAN; 2]; n[0] * n[1] * n[2]],
        };
        let top = grid.origin.y + size.y;
        let rays: [Vec3; RAYS] = std::array::from_fn(ray);
        let plane = n[0] * n[1];
        let mut air: Vec<_> = (0..n[2].min(max_cached))
            .map(|_| TracedLayer::default())
            .collect();
        let used = AtomicUsize::new(0);
        let point = |index: usize, z: usize| {
            grid.origin + Vec3::new((index % n[0]) as f32, (index / n[0]) as f32, z as f32) * STEP
        };
        layers(&mut air, 1, |z, slice| {
            let layer = &mut slice[0];
            for index in 0..plane {
                if used.load(Ordering::Relaxed) >= max_cached {
                    break;
                }
                let at = point(index, z);
                if !(at.y > top || grid.sample(at) <= 0.05) {
                    if used.fetch_add(1, Ordering::Relaxed) >= max_cached {
                        break;
                    }
                    layer
                        .paths
                        .push((index, Box::new(rays.map(|d| l.trace(at, d, true)))));
                }
                layer.through = index + 1;
            }
        });

        let mut next = l.probe.clone();
        for round in 0..3 {
            layers(&mut next, plane, |z, row| {
                let mut through = 0;
                if let Some(layer) = air.get(z) {
                    for (index, paths) in &layer.paths {
                        row[*index] = l.gather(paths, round, albedo);
                    }
                    through = layer.through;
                }
                for (index, value) in row.iter_mut().enumerate().skip(through) {
                    let at = point(index, z);
                    if at.y > top || grid.sample(at) <= 0.05 {
                        continue;
                    }
                    let paths = rays.map(|d| l.trace(at, d, round > 0));
                    *value = l.gather(&paths, round, albedo);
                }
            });
            std::mem::swap(&mut next, &mut l.probe);
        }
        l
    }

    fn gather(&self, paths: &[Path; RAYS], round: usize, albedo: f32) -> [f32; 2] {
        let mut sum = [0.0f32; 2];
        for &path in paths {
            match path {
                Path::Sky => sum[0] += 1.0,
                Path::Wall { at, direct } if round > 0 => {
                    let [s, w] = self.near(at);
                    sum[0] += albedo * s;
                    sum[1] += albedo * (w + direct);
                }
                _ => {}
            }
        }
        sum.map(|s| s / RAYS as f32)
    }

    fn trace(&self, p: Vec3, d: Vec3, walls: bool) -> Path {
        match march(self.grid, p, d, 80.0) {
            Some(t) if walls => {
                let q = p + d * (t - self.grid.h).max(0.0);
                let m = self.grid.gradient(q).normalize_or_zero();
                Path::Wall {
                    at: q + m * 0.3,
                    direct: self.direct(q, m),
                }
            }
            None if d.y > -0.05 => Path::Sky,
            _ => Path::Dark,
        }
    }

    fn near(&self, p: Vec3) -> [f32; 2] {
        let q = (p - self.origin) / STEP;
        let i: [usize; 3] =
            std::array::from_fn(|a| (q[a].max(0.0) as usize).min(self.n[a].saturating_sub(2)));
        let weights: [[f32; 2]; 3] = std::array::from_fn(|a| {
            let t = (q[a] - i[a] as f32).clamp(0.0, 1.0);
            [1.0 - t, t]
        });
        let (mut s, mut all) = ([0.0f32; 2], 1.0e-6f32);
        for k in 0..8 {
            let c = [k & 1, k >> 1 & 1, k >> 2 & 1];
            let id = i[0] + c[0] + self.n[0] * (i[1] + c[1] + self.n[1] * (i[2] + c[2]));
            let v = self.probe[id];
            if v[0].is_nan() {
                continue;
            }
            let w = weights[0][c[0]] * weights[1][c[1]] * weights[2][c[2]] + 1.0e-3;
            s[0] += v[0] * w;
            s[1] += v[1] * w;
            all += w;
        }
        s.map(|v| v / all)
    }

    fn direct(&self, p: Vec3, n: Vec3) -> f32 {
        let from = p + n * (1.5 * self.grid.h);
        self.lamps
            .iter()
            .map(|l| {
                let e = l.at - from;
                let d2 = e.length_squared().max(0.04);
                let far = d2.sqrt();
                let face = n.dot(e / far);
                // a lamp is not a point: right beside one it does not burn the wall white
                let full = l.power / (d2 + 0.25) * face;
                if full < 0.002 || march(self.grid, from, e / far, far - 0.15).is_some() {
                    0.0
                } else {
                    full
                }
            })
            .sum()
    }

    /// Light on a face at `p` turned to `n`.
    #[must_use]
    pub fn at(&self, p: Vec3, n: Vec3) -> Lit {
        let [sky, back] = self.near(p + n * 0.35);
        Lit {
            sky,
            lamp: back + self.direct(p, n),
        }
    }
}

#[cfg(test)]
#[test]
fn cached_and_retraced_light_paths_have_identical_probe_bits() {
    let mut grid = Grid::new(Vec3::splat(-2.0), Vec3::splat(2.0), 0.2);
    // An open shaft through a larger dome gives sky, shadow and multiple lamp bounces.
    grid.update(|p, _, _| (1.75 - p.length()).max(0.8 - (p.x * p.x + p.z * p.z).sqrt()));
    let lamps = [
        Lamp {
            at: Vec3::new(0.3, -0.1, 0.4),
            power: 2.5,
        },
        Lamp {
            at: Vec3::new(-0.6, -0.3, -0.2),
            power: 0.1,
        },
    ];
    let traced = Light::bake_bounded(&grid, &lamps, 0.6, 0);
    assert!(traced.probe.iter().any(|p| p[0] > 0.0 && p[1] > 0.0));
    assert!(traced.probe.iter().any(|p| p[0].is_nan()));
    for budget in [3, usize::MAX] {
        let cached = Light::bake_bounded(&grid, &lamps, 0.6, budget);
        for (a, b) in traced.probe.iter().zip(&cached.probe) {
            assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
        }
    }
}
