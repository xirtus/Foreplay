//! The island's skate park: `foreplay_skate::Park` poured into the meadow
//! under the escarpment, with street floors, a deep bowl and a gap to jump.
//!
//! The park's own height function is the ground here. What is drawn, skated and
//! walked on is the same surface; past the deck it runs into the island's
//! terrain, which is dug out underneath.

use crate::layout::{Grid, Road, Layout};
use crate::mesh::{mat, Mesh, Paint};
use bevy_math::{Vec2, Vec3};
use foreplay_physics::skate_v2::GrindRail;
use foreplay_skate::park::{ObstacleKind, Park, ParkSpec};
use std::sync::Arc;

/// Middle of the park (xz, m).
const AT: Vec2 = Vec2::new(-186.0, 32.0);
/// Metres past the lip where the concrete deck ends and the meadow begins.
const DECK: f32 = 3.6;
const MEADOW: f32 = 7.5;
/// The slab's edge, a little into the grass (m past the lip).
const SLAB: f32 = 4.4;
/// The dug-out terrain stays this far under the concrete (m).
const UNDER: f32 = 0.15;
/// Drawn cell (m).
const DRAWN: f32 = 0.2;

/// The park's ground in world space.
#[derive(Debug)]
pub struct Ground {
    pub park: Park,
    /// World point of the park's own origin.
    pub origin: Vec3,
    /// Half extents of the place it takes (m).
    pub half: Vec2,
    meadow: Meadow,
}

/// The island's terrain around the park, from before it was dug out.
#[derive(Debug)]
struct Meadow {
    low: Vec2,
    nx: usize,
    heights: Vec<f32>,
}

impl Meadow {
    fn copy(grid: &Grid<f32>, half: Vec2) -> Self {
        let low = (AT - half).floor();
        let (nx, nz) = ((2.0 * half.x).ceil() as usize + 3, (2.0 * half.y).ceil() as usize + 3);
        let at = |k: usize| low + Vec2::new((k % nx) as f32, (k / nx) as f32);
        let heights = (0..nx * nz).map(|k| grid.sample(at(k).x, at(k).y)).collect();
        Self { low, nx, heights }
    }

    fn sample(&self, p: Vec2) -> f32 {
        let last = Vec2::new((self.nx - 1) as f32, (self.heights.len() / self.nx - 1) as f32) - 0.001;
        let q = (p - self.low).clamp(Vec2::ZERO, last);
        let (i, t) = (q.floor(), q.fract());
        let k = i.y as usize * self.nx + i.x as usize;
        let row = |k: usize| self.heights[k] + (self.heights[k + 1] - self.heights[k]) * t.x;
        row(k) + (row(k + self.nx) - row(k)) * t.y
    }
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl Ground {
    fn new(grid: &Grid<f32>) -> Self {
        let spec = ParkSpec::big(4);
        let park = Park::grow(&spec);
        let half = spec.half + Vec2::splat(MEADOW + 1.0);
        let meadow = Meadow::copy(grid, half);
        // Level with the meadow around it.
        let lip = &park.coping;
        let around: f32 = lip.iter().map(|p| meadow.sample(AT + Vec2::new(p.x, p.z)) - p.y).sum();
        let origin = Vec3::new(AT.x, around / lip.len().max(1) as f32 + 0.1, AT.y);
        Self { park, origin, half, meadow }
    }

    fn local(&self, x: f32, z: f32) -> Option<Vec2> {
        let p = Vec2::new(x - self.origin.x, z - self.origin.z);
        (p.x.abs() < self.half.x && p.y.abs() < self.half.y).then_some(p)
    }

    /// Metres past the lip, negative inside the basin; `None` away from the park.
    pub fn lip(&self, x: f32, z: f32) -> Option<f32> {
        self.local(x, z).map(|p| self.park.shape.lip(p)).filter(|d| *d < MEADOW)
    }

    /// The surface to stand and ride on, `None` away from the park.
    pub fn height(&self, x: f32, z: f32) -> Option<f32> {
        let p = self.local(x, z)?;
        let d = self.park.shape.lip(p);
        (d < MEADOW).then(|| self.blend(p, d, self.park.shape.height(p)))
    }

    /// The park's `y` run into the meadow, `d` metres past the lip.
    fn blend(&self, p: Vec2, d: f32, y: f32) -> f32 {
        let y = self.origin.y + y;
        if d <= DECK {
            return y;
        }
        y + (self.meadow.sample(p + AT) - y) * smooth(DECK, MEADOW, d)
    }

    fn to_world(&self, p: Vec3) -> Vec3 {
        p + self.origin
    }

    /// Lips to grind in world space: ledge edges and the rail.
    pub fn rails(&self) -> Vec<GrindRail> {
        let mut rails = self.park.rails.clone();
        for r in &mut rails {
            r.points.iter_mut().for_each(|p| *p = self.to_world(*p));
        }
        rails
    }

    /// Where to drop in: on the deck at the street end, and the way down the long run.
    pub fn start(&self) -> (Vec3, Vec2) {
        // From the middle line outward until the deck is reached.
        let mut p = Vec2::ZERO;
        while self.park.shape.lip(p) < 0.9 && p.x.abs() < self.half.x {
            p.x -= 0.1;
        }
        let w = p + AT;
        (Vec3::new(w.x, self.height(w.x, w.y).unwrap_or(self.origin.y), w.y), Vec2::X)
    }

    /// Everything that is drawn.
    pub fn mesh(&self) -> Mesh {
        let concrete = Paint::new(mat::CONCRETE, [0.66, 0.66, 0.68]);
        let steel = Paint::new(mat::METAL, [0.62, 0.64, 0.68]);
        let ledge = Paint::new(mat::GLOSS_PAINT, [0.05, 0.62, 0.66]);
        let pad = Paint::new(mat::GLOSS_PAINT, [0.86, 0.10, 0.42]);
        let mut out = Mesh::new();

        let mut slab = self.park.ground_mesh(self.half, DRAWN);
        let past: Vec<f32> = slab.positions.iter().map(|p| self.park.shape.lip(Vec2::new(p.x, p.z))).collect();
        slab.triangles.retain(|t| t.iter().any(|&i| past[i as usize] < SLAB));
        for (p, &d) in slab.positions.iter_mut().zip(&past) {
            let y = self.blend(Vec2::new(p.x, p.z), d, p.y) - self.origin.y;
            // The slab's edge goes down into the grass.
            p.y = y - 0.3 * smooth(SLAB - DRAWN, SLAB + DRAWN, d);
        }
        out.append_skate(&slab, self.origin, &concrete);
        for (kind, paint) in [(ObstacleKind::Ledge, &ledge), (ObstacleKind::ManualPad, &pad)] {
            for o in self.park.shape.obstacles.iter().filter(|o| o.kind == kind) {
                out.append_skate(&self.park.block_mesh(o), self.origin, paint);
            }
        }
        out.append_skate(&self.park.steel_mesh(), self.origin, &steel);
        out
    }
}

impl Layout {
    /// Digs the park into the terrain and keeps the plants off it.
    pub(crate) fn build_skatepark(&mut self, fields: &[crate::layout::Field]) {
        let g = Arc::new(Ground::new(&self.height));
        // Trails and dirt roads end where the grass runs up to the slab.
        let on = |p: &Vec3| g.lip(p.x, p.z).is_some_and(|d| d < SLAB + 1.0);
        let off = |line: &[Vec3]| -> Vec<Vec<Vec3>> {
            line.chunk_by(|a, b| on(a) == on(b)).filter(|r| r.len() > 1 && !on(&r[0])).map(<[Vec3]>::to_vec).collect()
        };
        self.trails = std::mem::take(&mut self.trails).iter().flat_map(|t| off(t)).collect();
        self.roads = std::mem::take(&mut self.roads)
            .into_iter()
            .flat_map(|r| if r.pts.iter().any(on) { off(&r.pts).into_iter().map(|pts| Road { pts, closed: false, ..r.clone() }).collect() } else { vec![r] })
            .collect();
        let (lo, hi) = (AT - g.half, AT + g.half);
        self.edit(lo, hi, |old, p| {
            let Some(d) = g.lip(p.x, p.y) else { return old };
            if d > SLAB + 1.0 {
                return g.height(p.x, p.y).unwrap_or(old);
            }
            // Under the lowest concrete of the cells that share this corner.
            let mut low = f32::MAX;
            for i in -4..=4 {
                for j in -4..=4 {
                    let q = p + Vec2::new(i as f32, j as f32) * 0.25;
                    low = low.min(g.height(q.x, q.y).unwrap_or(old));
                }
            }
            low - UNDER * (1.0 - smooth(SLAB - 1.0, SLAB + 1.0, d))
        });
        self.paint(lo, hi, |_, clear, p| {
            if let Some(d) = g.lip(p.x, p.y) {
                *clear = clear.max(1.0 - 0.9 * smooth(SLAB, MEADOW, d));
            }
        });
        self.skatepark = Some(g);
        self.paint_forest(fields);
    }

    /// The ground to stand on: the terrain, or the concrete of the skate park.
    pub fn ground(&self, x: f32, z: f32) -> f32 {
        self.skatepark.as_ref().and_then(|g| g.height(x, z)).unwrap_or_else(|| self.h(x, z))
    }
}

/// The park for the static scene.
pub fn mesh(lay: &Layout) -> Mesh {
    lay.skatepark.as_ref().map(|g| g.mesh()).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::play::world::test_layout;

    #[test]
    fn the_terrain_stays_under_the_concrete_and_meets_the_meadow() {
        let lay = test_layout();
        let g = lay.skatepark.as_ref().unwrap();
        let (mut over, mut step) = (f32::MIN, 0.0f32);
        for i in 0..400 {
            for j in 0..240 {
                let (x, z) = (AT.x - g.half.x + i as f32 * 0.21, AT.y - g.half.y + j as f32 * 0.2);
                match g.lip(x, z) {
                    Some(d) if d < SLAB - 0.4 => over = over.max(lay.h(x, z) - g.height(x, z).unwrap()),
                    Some(d) if d > MEADOW - 0.3 => step = step.max((lay.h(x, z) - g.height(x, z).unwrap()).abs()),
                    _ => {}
                }
            }
        }
        assert!(over < -0.01, "terrain {over} m over the concrete");
        assert!(step < 0.25, "{step} m step into the meadow");
    }

    #[test]
    fn the_park_fits_into_the_grown_land() {
        let lay = crate::wild::layout(1);
        let g = lay.skatepark.as_ref().unwrap();
        let (mut step, mut low, mut high) = (0.0f32, f32::MAX, f32::MIN);
        for i in 0..400 {
            for j in 0..240 {
                let (x, z) = (AT.x - g.half.x + i as f32 * 0.21, AT.y - g.half.y + j as f32 * 0.2);
                if g.lip(x, z).is_some_and(|d| d > MEADOW - 0.3) {
                    let h = lay.h(x, z);
                    (step, low, high) = (step.max((h - g.height(x, z).unwrap()).abs()), low.min(h), high.max(h));
                }
            }
        }
        eprintln!("grass around the park {low:.2}..{high:.2} m, step {step:.2}");
        assert!(step < 0.3 && high - low < 4.0, "{step} m step, grass {low}..{high} m");
        let near = |p: &Vec3| g.lip(p.x, p.z).is_some_and(|d| d < SLAB);
        assert!(!lay.trails.iter().flatten().chain(lay.roads.iter().flat_map(|r| &r.pts)).any(near));
    }

    #[test]
    fn nothing_stands_in_the_park() {
        use foreplay_gameplay::WorldQuery;
        let lay = test_layout();
        let g = lay.skatepark.as_ref().unwrap();
        let world = crate::play::world::IslandWorld::apart(lay);
        for p in &g.park.coping {
            let p = p * 0.9 + g.origin;
            let y = lay.ground(p.x, p.z);
            assert!(!world.blocked(Vec3::new(p.x, y + 0.1, p.z), 0.3), "blocked at {p}");
            assert!((world.ground_below(Vec3::new(p.x, y + 0.2, p.z)) - y).abs() < 1e-3);
        }
        let m = g.mesh();
        assert!(m.triangle_count() > 50_000);
        assert!(m.vertices.iter().all(|v| Vec3::from(v.pos).is_finite()));
    }
}
