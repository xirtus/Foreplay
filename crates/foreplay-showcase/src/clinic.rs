//! The small hospital of the harbour town: where it stands, and what there is in it for those
//! who work or lie there. Its shape and its rooms are `foreplay_riviera::hospital`.

use crate::layout::{Layout, coast_s};
use crate::noise::smoothstep;
use bevy_math::{DVec3, Vec2, Vec3};
use foreplay_riviera::hospital::{COURT, DEEP, HALF, Spots, blocks, spots};

/// How far its floor lies over the ground around it (m).
const STEP: f32 = 0.14;

/// Where the hospital stands.
#[derive(Clone, Copy, Debug)]
pub struct Clinic {
    /// Middle of its front, on the floor.
    pub at: Vec3,
    /// Which way its front looks, as in `Quat::from_rotation_y` of +z.
    pub yaw: f32,
}

impl Clinic {
    /// Finds it a lot at the edge of the harbour town, levels the ground there and keeps it free.
    pub(crate) fn form(lay: &mut Layout) -> Option<Self> {
        let c = Self::site(lay)?;
        let mid = c.out(0.0, 0.0);
        let far = Vec2::splat(30.0);
        let ground = c.at.y - STEP;
        // out from its walls and its forecourt
        let past = |p: Vec2| {
            let q = c.within(p);
            Vec2::new((q.x.abs() - HALF as f32).max(0.0), (q.y - COURT as f32).max(-DEEP as f32 - q.y).max(0.0)).length()
        };
        lay.edit(mid - far, mid + far, |old, p| old + (ground - old) * (1.0 - smoothstep(0.8, 6.0, past(p))));
        lay.paint(mid - far, mid + far, |m, clear, p| {
            let d = past(p);
            *clear = clear.max(1.0 - smoothstep(0.8, 2.4, d));
            // under its floor nothing grows
            let q = c.within(p);
            if q.x.abs() < HALF as f32 - 1.3 && (1.3 - DEEP as f32..-1.3).contains(&q.y) {
                m[1] = 1.0;
            }
            m[3] *= smoothstep(1.0, 4.0, d);
        });
        Some(c)
    }

    fn site(lay: &Layout) -> Option<Self> {
        let hb = &lay.harbor;
        let v2 = |p: Vec3| Vec2::new(p.x, p.z);
        let plaza = v2(hb.plaza);
        let mut best: Option<(f32, Self)> = None;
        // beside every road and lane near the town, its front along it
        for r in &lay.roads {
            for w in r.pts.windows(2) {
                let (a, b) = (v2(w[0]), v2(w[1]));
                let from = a.distance(plaza);
                if !(30.0..130.0).contains(&from) || a.distance(b) < 0.2 {
                    continue;
                }
                let along = (b - a).normalize();
                for side in [Vec2::new(-along.y, along.x), Vec2::new(along.y, -along.x)] {
                    // `side` points from the lot to the road
                    let front = a - side * (0.5 * r.width + 2.6 + COURT as f32);
                    let yaw = side.x.atan2(side.y);
                    let mut c = Self { at: Vec3::new(front.x, 0.0, front.y), yaw };
                    let (mut low, mut high, mut free) = (f32::MAX, f32::MIN, true);
                    for i in 0..=6 {
                        for j in 0..=8 {
                            let x = (HALF as f32 + 1.0) * (i as f32 / 3.0 - 1.0);
                            let z = COURT as f32 - (COURT + DEEP + 1.0) as f32 * j as f32 / 8.0;
                            let p = c.out(x, z);
                            let h = lay.h(p.x, p.y);
                            (low, high) = (low.min(h), high.max(h));
                            let m = lay.masks(p.x, p.y);
                            free &= coast_s(p.x, p.y) > 0.008 && h > 1.4 && m.road.max(m.paved).max(m.dirt) < 0.4 && p.distance(plaza) > 26.0;
                        }
                    }
                    let quay = hb.boardwalk.iter().map(|q| v2(*q).distance(front)).fold(f32::MAX, f32::min);
                    if !free || high - low > 4.5 || quay < 24.0 {
                        continue;
                    }
                    let cost = (high - low) * 14.0 + from * 0.5;
                    if best.is_none_or(|(b, _)| cost < b) {
                        c.at.y = w[0].y.clamp(low, high) * 0.5 + (low + high) * 0.25 + STEP;
                        best = Some((cost, c));
                    }
                }
            }
        }
        best.map(|(_, c)| c)
    }

    /// A place on its floor in the world: `x` along its front, `z` out from it.
    pub fn out(&self, x: f32, z: f32) -> Vec2 {
        let (s, c) = self.yaw.sin_cos();
        Vec2::new(self.at.x + x * c + z * s, self.at.z - x * s + z * c)
    }

    /// The reverse of [`Self::out`].
    pub fn within(&self, p: Vec2) -> Vec2 {
        let (s, c) = self.yaw.sin_cos();
        let d = p - Vec2::new(self.at.x, self.at.z);
        Vec2::new(d.x * c - d.y * s, d.x * s + d.y * c)
    }

    /// A point of the building in the world.
    pub fn point(&self, p: DVec3) -> Vec3 {
        let q = self.out(p.x as f32, p.z as f32);
        Vec3::new(q.x, self.at.y + p.y as f32, q.y)
    }

    /// Seats, beds, desks and the ways between them. Their places and `yaw`s are the building's
    /// own: [`Self::point`] and `self.yaw +` bring them into the world.
    pub fn spots(&self) -> Spots {
        spots()
    }

    /// What nobody walks through: corners on the ground, foot and top.
    pub fn solids(&self) -> Vec<(Vec<Vec2>, f32, f32)> {
        let box_of = |[a, b]: [DVec3; 2]| {
            let pts = [(a.x, a.z), (b.x, a.z), (b.x, b.z), (a.x, b.z)].map(|(x, z)| self.out(x as f32, z as f32)).to_vec();
            (pts, self.at.y + a.y as f32, self.at.y + b.y as f32)
        };
        blocks().into_iter().map(box_of).collect()
    }

    /// Circles that hold its lot.
    pub fn lot(&self) -> Vec<(Vec2, f32)> {
        [-4.6f32, 4.6].iter().flat_map(|x| [-8.0f32, -1.5, 5.0].map(|z| (self.out(*x, z), 6.4))).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_stands_by_a_road_on_level_ground() {
        let lay = Layout::bare();
        let c = lay.clinic.expect("no lot for the hospital");
        println!("hospital at {:.1} yaw {:.2}, {:.0} m from the square", c.at, c.yaw, c.at.distance(lay.harbor.plaza));
        for i in 0..=16 {
            for j in 0..=20 {
                let q = Vec2::new(i as f32 * 1.05 - 8.4, COURT as f32 - j as f32);
                let p = c.out(q.x, q.y);
                assert!((c.within(p) - q).length() < 1e-3);
                let up = c.at.y - lay.h(p.x, p.y);
                assert!((0.02..0.4).contains(&up), "the floor lies {up:.2} m over the ground at {q}");
            }
        }
        let gate = c.out(0.0, COURT as f32);
        let near = lay.roads.iter().map(|r| r.pts.iter().map(|p| Vec2::new(p.x, p.z).distance(gate) - r.width * 0.5).fold(f32::MAX, f32::min)).fold(f32::MAX, f32::min);
        assert!(near < 7.0, "{near:.1} m to the next road");
    }
}
