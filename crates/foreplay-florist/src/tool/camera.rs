// SPDX-License-Identifier: MPL-2.0
//! The camera: it turns around a point on the ground.

use crate::look::Eye;
use crate::map::Map;
use bevy_math::{Vec2, Vec3, Vec4Swizzles as _};
use foreplay_bouquet::Ground;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Look {
    /// What it turns around.
    pub at: Vec3,
    pub yaw: f32,
    /// Below 0 it looks down.
    pub pitch: f32,
    pub away: f32,
}

impl Look {
    /// From above and aside, at the middle of the map.
    #[must_use]
    pub fn over(map: &Map) -> Self {
        let mut at = Vec2::ZERO;
        // rather at the shore than out on the water
        if let Some(w) = map.water_m {
            let (n, side) = (40, map.size_m());
            let best = (0..n * n)
                .map(|i| map.origin + Vec2::new((i % n) as f32 + 0.5, (i / n) as f32 + 0.5) * side / n as f32)
                .min_by(|a, b| {
                    let far = |p: &Vec2| (map.height(p.x, p.y) - w - 1.0).abs() + p.length() * 0.05;
                    far(a).total_cmp(&far(b))
                });
            at = best.unwrap_or_default();
        }
        let mut l = Self { at: Vec3::new(at.x, 0.0, at.y), yaw: 0.7, pitch: -0.42, away: 42.0 };
        l.settle(map);
        l
    }

    #[must_use]
    pub fn way(&self) -> Vec3 {
        let (s, c) = self.pitch.sin_cos();
        Vec3::new(self.yaw.sin() * c, s, self.yaw.cos() * c)
    }

    #[must_use]
    pub fn eye(&self) -> Eye {
        Eye { at: self.at - self.way() * self.away, target: self.at, fov: 45.0 }
    }

    /// Keeps the point on the ground and the eye above it.
    pub(super) fn settle(&mut self, map: &Map) {
        let [lo, hi] = map.bounds();
        self.at.x = self.at.x.clamp(lo[0], hi[0]);
        self.at.z = self.at.z.clamp(lo[1], hi[1]);
        self.at.y = map.height(self.at.x, self.at.z) + 0.8;
        self.pitch = self.pitch.clamp(-1.5, 0.35);
        // where a hill is in the way it looks from higher up
        for _ in 0..40 {
            let e = self.eye().at;
            if e.y > map.height(e.x, e.z) + 0.6 {
                break;
            }
            self.pitch -= 0.03;
        }
    }

    /// Where a point of the world is in the picture, 0 to 1 from its upper left corner.
    #[must_use]
    pub fn on_screen(&self, p: Vec3, aspect: f32) -> Option<Vec2> {
        let e = self.eye();
        let f = self.way();
        let r = f.cross(Vec3::Y).normalize_or(Vec3::X);
        let v = p - e.at;
        let deep = v.dot(f);
        let t = (e.fov.to_radians() * 0.5).tan() * deep;
        let q = Vec3::new(v.dot(r) / (t * aspect), v.dot(r.cross(f)) / t, 0.0).extend(0.0).xy();
        (deep > 0.1).then(|| Vec2::new(0.5 + q.x * 0.5, 0.5 - q.y * 0.5))
    }
}
