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
        // each round adds one more bounce
        for round in 0..3 {
            let mut next = l.probe.clone();
            let old = &l;
            layers(&mut next, n[0] * n[1], |z, row| {
                for (k, v) in row.iter_mut().enumerate() {
                    let p = old.origin
                        + Vec3::new((k % n[0]) as f32, (k / n[0]) as f32, z as f32) * STEP;
                    if p.y > top || grid.sample(p) <= 0.05 {
                        continue;
                    }
                    let mut sum = [0.0f32; 2];
                    for r in 0..RAYS {
                        let d = ray(r);
                        if let Some(t) = march(grid, p, d, 80.0) {
                            if round > 0 {
                                let q = p + d * (t - grid.h).max(0.0);
                                let m = grid.gradient(q).normalize_or_zero();
                                let [s, w] = old.near(q + m * 0.3);
                                sum[0] += albedo * s;
                                sum[1] += albedo * (w + old.direct(q, m));
                            }
                        } else if d.y > -0.05 {
                            sum[0] += 1.0;
                        }
                    }
                    *v = sum.map(|s| s / RAYS as f32);
                }
            });
            l.probe = next;
        }
        l
    }

    fn near(&self, p: Vec3) -> [f32; 2] {
        let q = (p - self.origin) / STEP;
        let i: [usize; 3] =
            std::array::from_fn(|a| (q[a].max(0.0) as usize).min(self.n[a].saturating_sub(2)));
        let (mut s, mut all) = ([0.0f32; 2], 1.0e-6f32);
        for k in 0..8 {
            let c = [k & 1, k >> 1 & 1, k >> 2 & 1];
            let id = i[0] + c[0] + self.n[0] * (i[1] + c[1] + self.n[1] * (i[2] + c[2]));
            let v = self.probe[id];
            if v[0].is_nan() {
                continue;
            }
            let w: f32 = (0..3)
                .map(|a| {
                    let t = (q[a] - i[a] as f32).clamp(0.0, 1.0);
                    if c[a] == 1 { t } else { 1.0 - t }
                })
                .product::<f32>()
                + 1.0e-3;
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
