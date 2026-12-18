//! `IslandWorld`: the island's [`Layout`] seen through `foreplay_gameplay::WorldQuery`.
//! (Owned by the gameplay worker; this is the agreed starting point.)

use crate::layout::{Layout, LAKE_LEVEL, POOL_LEVEL};
use bevy_math::{Vec2, Vec3};
use foreplay_gameplay::{Surface, WaterSample, WorldQuery};

pub struct IslandWorld<'a> {
    pub lay: &'a Layout,
}

impl<'a> IslandWorld<'a> {
    pub fn new(lay: &'a Layout) -> Self {
        Self { lay }
    }
}

impl WorldQuery for IslandWorld<'_> {
    fn height(&self, x: f32, z: f32) -> f32 {
        self.lay.h(x, z)
    }
    fn blocked(&self, p: Vec3, r: f32) -> bool {
        self.push_out(p, r) != Vec2::ZERO
    }
    fn push_out(&self, p: Vec3, r: f32) -> Vec2 {
        let mut out = Vec2::ZERO;
        for &(base, top, rad) in &self.lay.sea_stacks {
            if p.y > top {
                continue;
            }
            let d = Vec2::new(p.x - base.x, p.z - base.z);
            let l = d.length();
            if l < rad + r && l > 1e-4 {
                out += d / l * (rad + r - l);
            }
        }
        out
    }
    fn surface(&self, x: f32, z: f32) -> Surface {
        let m = self.lay.masks(x, z);
        if self.lay.h(x, z) < 1.2 {
            Surface::Sand
        } else if m.road > 0.5 {
            Surface::Asphalt
        } else if m.paved > 0.5 {
            Surface::Cobble
        } else if m.dirt > 0.5 {
            Surface::Dirt
        } else if self.lay.slope_deg(x, z) > 38.0 {
            Surface::Rock
        } else {
            Surface::Grass
        }
    }
    fn water(&self, x: f32, z: f32, _t: f32) -> Option<WaterSample> {
        let flat = |h: f32| WaterSample { height: h, normal: Vec3::Y, flow: Vec2::ZERO, breaking: 0.0 };
        let g = self.lay.h(x, z);
        if g < 0.0 {
            return Some(flat(0.0));
        }
        if Vec2::new(x - self.lay.lake_center.x, z - self.lay.lake_center.z).length() < 60.0 && g < LAKE_LEVEL {
            return Some(flat(LAKE_LEVEL));
        }
        if Vec2::new(x - self.lay.pool_center.x, z - self.lay.pool_center.z).length() < self.lay.pool_radius && g < POOL_LEVEL {
            return Some(flat(POOL_LEVEL));
        }
        None
    }
}
