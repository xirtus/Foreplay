// SPDX-License-Identifier: MPL-2.0
//! A single height field across traverses. Each 2 m tile shares its edge
//! samples with the next tile, including where the grid pitch changes.
use super::*;
use std::collections::HashMap;

pub(super) struct Field {
    lo: Vec2,
    w: i32,
    h: i32,
    cells: Vec<Cell>,
    line: Vec<Vec2>,
}
struct Cell {
    elevation: f32,
    near: Vec<usize>,
    dist: f32,
    objects: Vec<usize>,
}
#[derive(Default, Clone, Copy)]
pub(super) struct Hit {
    pub s: f32,
    pub side: f32,
    pub d: f32,
}

impl Field {
    pub fn new(route: Route, sheet: &Sheet, path: &CatmullRomSpline3D) -> Self {
        let length = route.length();
        let line: Vec<_> = (-32..=length as i32 * 4 + 32)
            .map(|i| {
                let s = i as f32 * 0.25;
                let d = s.clamp(0., length) * path.total_length() / length;
                (path.sample_position(d) + path.sample_tangent(d) * (s - s.clamp(0., length))).xz()
            })
            .collect();
        let lo = line.iter().copied().fold(Vec2::ZERO, Vec2::min).floor() - Vec2::splat(56.);
        let size = (line.iter().copied().fold(Vec2::ZERO, Vec2::max) - lo + Vec2::splat(56.)) * 0.5;
        let (w, h) = (size.x.ceil() as i32, size.y.ceil() as i32);
        let mut cells = Vec::with_capacity((w * h) as usize);
        let heights: Vec<_> = (0..line.len())
            .step_by(4)
            .map(|i| {
                sheet
                    .profile((i as f32 * 0.25 - 8.).clamp(0., length), route)
                    .0
            })
            .collect();
        for z in 0..h {
            for x in 0..w {
                let center = lo + Vec2::new(x as f32, z as f32) * 2. + Vec2::ONE;
                let (mut sum, mut weight, mut dist) = (0., 0., f32::INFINITY);
                let mut near = vec![];
                for (i, &y) in heights.iter().enumerate() {
                    let d2 = center.distance_squared(line[4 * i]);
                    dist = dist.min(d2);
                    if d2 < 64. {
                        near.push(4 * i);
                    }
                    let a = (d2 + 4.).recip();
                    let k = a * a * a;
                    sum += y * k;
                    weight += k;
                }
                cells.push(Cell {
                    elevation: sum / weight,
                    near,
                    dist: dist.sqrt(),
                    objects: vec![],
                });
            }
        }
        Self {
            lo,
            w,
            h,
            cells,
            line,
        }
    }
    fn index(&self, x: i32, z: i32) -> usize {
        (z.clamp(0, self.h - 1) * self.w + x.clamp(0, self.w - 1)) as usize
    }
    fn cell(&self, p: Vec2) -> &Cell {
        let v = ((p - self.lo) * 0.5).floor();
        &self.cells[self.index(v.x as i32, v.y as i32)]
    }
    pub fn cache(&mut self, i: usize, p: Vec2) {
        let v = ((p - self.lo) * 0.5).floor();
        for z in -3..=3 {
            for x in -3..=3 {
                let k = self.index(x + v.x as i32, z + v.y as i32);
                self.cells[k].objects.push(i);
            }
        }
    }
    pub fn obstacles(&self, p: Vec2) -> &[usize] {
        &self.cell(p).objects
    }
    pub fn hit(&self, p: Vec2) -> Hit {
        let cell = self.cell(p);
        let Some(&j) = cell.near.iter().min_by(|&&a, &&b| {
            p.distance_squared(self.line[a])
                .total_cmp(&p.distance_squared(self.line[b]))
        }) else {
            return Hit {
                d: cell.dist,
                ..Default::default()
            };
        };
        let mut hit = Hit {
            d: f32::INFINITY,
            ..Default::default()
        };
        for i in j.saturating_sub(4)..(j + 4).min(self.line.len() - 1) {
            let line = self.line[i + 1] - self.line[i];
            let delta = p - self.line[i];
            let t = (delta.dot(line) / line.length_squared()).clamp(0., 1.);
            let err = delta - line * t;
            let d = err.length();
            if d < hit.d {
                hit = Hit {
                    s: (i as f32 + t) * 0.25 - 8.,
                    side: d * line.perp_dot(err).signum(),
                    d,
                };
            }
        }
        hit
    }
    fn base(&self, p: Vec2) -> f32 {
        let uv = (p - self.lo) * 0.5 - Vec2::splat(0.5);
        let x = uv.x.floor() as i32;
        let y = uv.y.floor() as i32;
        let a = uv - uv.floor();
        let row = |j| {
            mix(
                self.cells[self.index(x, j)].elevation,
                self.cells[self.index(x + 1, j)].elevation,
                a.x,
            )
        };
        mix(row(y), row(y + 1), a.y)
    }
}

pub(super) fn noise(p: Vec2) -> f32 {
    let ij = p.floor().as_ivec2();
    let u = p - p.floor();
    let point = |x: i32, z: i32| {
        let h = ((ij.x + x) as u64) << 32 | (ij.y + z) as u32 as u64;
        (splitmix64(h) >> 40) as f32 * (1. / 8_388_608.) - 1.
    };
    mix(
        mix(point(0, 0), point(1, 0), ease(u.x)),
        mix(point(0, 1), point(1, 1), ease(u.x)),
        ease(u.y),
    )
}

impl World {
    pub(super) fn slab(&self, s: f32) -> f32 {
        match self.route {
            Route::Alder => 0.,
            Route::Hemlock => ramp(6., 3., (s - 220.).abs()),
            Route::Ravine => [110., 185., 258., 390., 560.]
                .into_iter()
                .map(|k| ramp(4., 1.8, (s - k).abs()))
                .fold(0., f32::max),
        }
    }

    pub(super) fn surface(&self, p: Vec2, support: bool) -> (f32, Hit) {
        let hit = self.ground.hit(p);
        let Hit { s, side, d } = hit;
        let q = p + Vec2::splat((self.data.seed % 97) as f32);
        let rough = 1. + 0.35 * matches!(self.route, Route::Ravine) as u8 as f32;
        let uplift = noise(q * 0.046) * 4.4;
        let gullies = (0.4 - noise(q * 0.126 + Vec2::splat(uplift * 0.06)).abs()) * 2.6;
        let ambient = self.ground.base(p)
            + rough
                * (uplift
                    + gullies
                    + 0.56 * noise(q * 0.34)
                    + 0.22 * noise(q * 1.14)
                    + 0.08 * noise(q * 3.4));
        if d >= 5.8 {
            return (ambient, hit);
        }
        let y = self
            .data
            .profile(s.clamp(0., self.route.length()), self.route)
            .0;
        let bank = self.bank(s).tan();
        let high = (bank * side).max(0.);
        let mut bench = y + side * bank + high * 0.85 * ramp(0.25, 1.15, d);
        bench += ramp(0.02, 0.42, d) * (0.035 + 0.04 * noise(q * 4.2))
            + ramp(0.4, 1.7, d) * (0.38 * noise(q * 0.52) + 0.19 * noise(q * 1.65));
        // Hard-packed centre, then a shallow tire shoulder, scoured
        // clay and exposed roots on the outer bench.
        let rut = mound(d - 0.21 - 0.035 * noise(q * 1.4), 0.13);
        let wash = noise(q * 2.8 + Vec2::splat(noise(q * 1.5) * 0.49));
        let soil = 1. - self.slab(s) * ramp(1.2, 0.52, d);
        bench += soil
            * (0.023 * rut
                + ramp(0.28, 0.97, d)
                    * (0.092 * wash + 0.068 * noise(q * 5.3) - 0.104 * mound(wash, 0.24)));
        if support {
            bench += self.data.root_lift(s, side) * ramp(1.1, 0.6, d);
            if self.data.on_deck(s) && d < 0.40 {
                return (y, hit);
            }
        }
        if let Some((start, len)) = self.data.deck {
            let channel = (s - start - len * 0.5).abs();
            let depth = if matches!(self.route, Route::Ravine) {
                1.14
            } else {
                0.62
            };
            bench -= depth * ramp(len * 0.5 + 0.12, len * 0.22, channel);
        }
        let apron = 0.78 + noise(q * 0.5) * 0.21 + high * 0.6;
        // Let benches cut asymmetrically into a hillside. A trail
        // centered on a narrow raised spine for an entire traverse reads
        // like a causeway, especially on the approach to a switchback.
        let shoulder = (0.17 + 0.69 * noise(q * 0.061)) * side + 0.36 * d;
        let into_bank = ramp(0.57, 1.86, d) * ramp(5.8, 2.8, d);
        let mut h = mix(bench, ambient, ramp(apron, 6.4 + noise(q * 0.21) * 0.53, d))
            + shoulder * into_bank;
        h = mix(h, ambient, ramp(4.1, 5.8, d));
        if matches!(self.route, Route::Ravine) && (s - 390.).abs() < 2.5 {
            h = mix(
                h,
                -76. + side * 0.069 + 0.026 * noise(q * 5.1) * ramp(0.1, 0.4, d),
                ramp(2.5, 0.75, (s - 390.).abs()) * ramp(5.8, 3.4, d) * ramp(0., 0.28, d),
            );
        }
        if matches!(self.route, Route::Ravine) && (s - 560.).abs() < 10. && side > 0.48 {
            use super::crossings::{FALL_STATION, POOL_Y};
            // Continue the approach cut into the plunge pool. Leave the
            // graded tread and the grade below the pin rocks intact.
            let weight = ramp(0.48, 1.93, side)
                * ramp(5.74, 3.58, side)
                * ramp(8., 2.6, (s - FALL_STATION).abs());
            h = mix(h, POOL_Y - 0.17 + 0.14 * noise(q * 2.6), weight);
        }
        (h, hit)
    }

    fn soil(&self, p: Vec2, hit: Hit) -> (Vec3, f32) {
        let wet = matches!(self.route, Route::Ravine);
        let loam = match self.route {
            Route::Alder => Vec3::new(0.46, 0.33, 0.23),
            Route::Hemlock => Vec3::new(0.44, 0.31, 0.22),
            Route::Ravine => Vec3::new(0.36, 0.28, 0.22),
        };
        let fleck = noise(p * 6.7);
        let patch = noise(p * 1.2);
        let moss = Vec3::new(0.25, 0.30, 0.16).lerp(Vec3::new(0.20, 0.29, 0.21), wet as u8 as f32);
        let floor = (loam * 0.63).lerp(
            moss,
            ramp(-0.60, 0.49, noise(p * 0.38) + patch * 0.52 + fleck * 0.29),
        );
        let edge = hit.d + patch * 0.14 + fleck * 0.10;
        let t = ramp(0.59, 0.14, edge);
        let clay = ramp(0.26, 0.82, patch - 0.52 * fleck) * ramp(0.28, 0.68, hit.d);
        let floor = floor.lerp(loam * 0.83, clay * 0.91);
        let slab = self.slab(hit.s) * ramp(1.8, 0.61, edge);
        let stone = Vec3::new(0.33, 0.34, 0.33);
        let tint = floor.lerp(loam, t).lerp(stone, slab)
            * (0.95
                + 0.22 * fleck
                + 0.13 * patch
                + 0.18 * noise(p * 0.29)
                + 0.09 * ramp(0.17, 0., hit.d));
        let mat = match (slab > 0.5, t > 0.27, wet) {
            (true, _, true) => 9.,
            (true, _, false) => 3.,
            (_, true, true) => 11.,
            (_, true, false) => 1.,
            _ => 2.,
        };
        (tint, mat)
    }

    pub(super) fn terrain(&self, mesh: &mut Mesh) {
        let g = &self.ground;
        // Coordinates in eighth-metres. Reuse the finer tile's midpoint on
        // coarse edges, so there are no cracks under oblique chase views.
        let mut map = HashMap::new();
        let mut samples = vec![];
        let mut faces = vec![];
        for z in 0..g.h {
            for x in 0..g.w {
                let dist = g.cells[g.index(x, z)].dist;
                if dist > 53. {
                    continue;
                }
                let step = if dist < 2.2 {
                    1
                } else if dist < 5. {
                    2
                } else if dist < 10. {
                    4
                } else if dist < 21. {
                    8
                } else {
                    16
                };
                for i in 0..=16 / step {
                    for j in 0..=16 / step {
                        let coord = (x * 16 + i * step, z * 16 + j * step);
                        map.entry(coord).or_insert_with(|| {
                            let p = g.lo + Vec2::new(coord.0 as f32, coord.1 as f32) * 0.125;
                            let (h, hit) = self.surface(p, false);
                            let (c, m) = self.soil(p, hit);
                            let idx = samples.len() as u32;
                            samples.push((Vec3::new(p.x, h, p.y), Vec3::ZERO, c, m));
                            idx
                        });
                        if i * step < 16 && j * step < 16 {
                            faces.push((coord, step))
                        }
                    }
                }
            }
        }
        for ((x, z), d) in faces {
            let corners = [(x, z), (x, z + d), (x + d, z + d), (x + d, z)];
            let mut ring = [0; 8];
            let mut n = 0;
            for i in 0..4 {
                let a = corners[i];
                let b = corners[(i + 1) % 4];
                ring[n] = map[&a];
                n += 1;
                if d > 1
                    && let Some(&j) = map.get(&((a.0 + b.0) / 2, (a.1 + b.1) / 2))
                {
                    ring[n] = j;
                    n += 1;
                }
            }
            let center = if n > 4 {
                let p = g.lo + Vec2::new((x + d / 2) as f32, (z + d / 2) as f32) * 0.125;
                let (h, hit) = self.surface(p, false);
                let (c, m) = self.soil(p, hit);
                samples.push((Vec3::new(p.x, h, p.y), Vec3::ZERO, c, m));
                samples.len() as u32 - 1
            } else {
                ring[0]
            };
            for k in if n > 4 { 0..n } else { 1..3 } {
                let tri = [center, ring[k], ring[(k + 1) % n]];
                let [a, b, c] = tri.map(|j| samples[j as usize].0);
                let normal = (b - a).cross(c - a).normalize_or_zero();
                for j in tri {
                    samples[j as usize].1 += normal;
                }
                mesh.indices.extend_from_slice(&tri);
            }
        }
        for (p, n, c, m) in samples {
            vertex(mesh, p, n.normalize_or(Vec3::Y), c, m);
        }
    }
}
