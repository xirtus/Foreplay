//! The ground the feet stand on, as the player *sees* it.
//!
//! `IslandWorld::ground_below` answers with the gameplay floor (carved
//! terrain, decks, walkable solids). The asphalt and lane ribbons are drawn
//! on top of that floor (`scene::build_roads`: centre-line height + 0.10 m
//! over a carve 0.05-0.12 m deep: measured 0.20 m mean, 0.35 m max above
//! `ground_below`), so feet planted on the gameplay floor
//! sink into the visible road. [`FootGround`] adds the ribbon tops back for
//! foot placement only; the simulation keeps its own floor.

use crate::layout::{Layout, RoadKind};
use bevy_math::{Vec2, Vec3};
use foreplay_gameplay::{Surface, WaterSample, WorldQuery};
use std::collections::HashMap;

/// Height of the drawn ribbon over its centre-line points (`scene::build_roads`).
pub const RIBBON_LIFT: f32 = 0.10;
const CELL: f32 = 8.0;

/// Asphalt / lane ribbon segments bucketed on a coarse grid.
#[derive(Debug, Default)]
pub struct RoadIndex {
    /// Both ends, half the width, and which road.
    segs: Vec<(Vec3, Vec3, f32, u32)>,
    cells: HashMap<(i32, i32), Vec<u32>>,
}

impl RoadIndex {
    pub fn new(lay: &Layout) -> Self {
        let mut idx = RoadIndex::default();
        for (r, road) in lay.roads.iter().enumerate() {
            if !matches!(road.kind, RoadKind::Asphalt | RoadKind::Lane) || road.pts.len() < 2 {
                continue;
            }
            let n = road.pts.len();
            let segs = if road.closed { n } else { n - 1 };
            for s in 0..segs {
                let (a, b) = (road.pts[s], road.pts[(s + 1) % n]);
                let half = road.width * 0.5;
                let k = idx.segs.len() as u32;
                idx.segs.push((a, b, half, r as u32));
                let lo = Vec2::new(a.x.min(b.x), a.z.min(b.z)) - Vec2::splat(half);
                let hi = Vec2::new(a.x.max(b.x), a.z.max(b.z)) + Vec2::splat(half);
                for cx in (lo.x / CELL).floor() as i32..=(hi.x / CELL).floor() as i32 {
                    for cz in (lo.y / CELL).floor() as i32..=(hi.y / CELL).floor() as i32 {
                        idx.cells.entry((cx, cz)).or_default().push(k);
                    }
                }
            }
        }
        idx
    }

    /// Top of the drawn road ribbon at x, z (None off the asphalt).
    pub fn top(&self, x: f32, z: f32) -> Option<f32> {
        let p = Vec2::new(x, z);
        let list = self.cells.get(&((x / CELL).floor() as i32, (z / CELL).floor() as i32))?;
        let mut best: Option<f32> = None;
        // the nearest piece of each road, as `play::world` has it
        let mut near: Option<(u32, f32, f32)> = None;
        for &k in list {
            let (a, b, half, road) = self.segs[k as usize];
            let (a2, b2) = (Vec2::new(a.x, a.z), Vec2::new(b.x, b.z));
            let ab = b2 - a2;
            let t = ((p - a2).dot(ab) / ab.length_squared().max(1e-6)).clamp(0.0, 1.0);
            let d = (a2 + ab * t).distance(p);
            if d > half {
                continue;
            }
            if let Some((r, _, y)) = near
                && r != road
            {
                best = Some(best.map_or(y, |o: f32| o.max(y)));
                near = None;
            }
            if near.is_none_or(|n| d < n.1) {
                near = Some((road, d, a.y + (b.y - a.y) * t + RIBBON_LIFT));
            }
        }
        if let Some((_, _, y)) = near {
            best = Some(best.map_or(y, |o: f32| o.max(y)));
        }
        best
    }

    pub fn is_empty(&self) -> bool {
        self.segs.is_empty()
    }
}

/// A world view for foot placement: the gameplay world plus the visible
/// road ribbons. Every other query is forwarded unchanged.
pub struct FootGround<'a> {
    pub world: &'a dyn WorldQuery,
    pub roads: &'a RoadIndex,
}

impl std::fmt::Debug for FootGround<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FootGround").field("segments", &self.roads.segs.len()).finish()
    }
}

impl FootGround<'_> {
    fn ribbon(&self, p: Vec3, floor: f32) -> f32 {
        match self.roads.top(p.x, p.z) {
            // a ribbon reachable from here (not a road on a level above)
            Some(top) if top > floor && top <= p.y + 0.05 && top - floor < 0.45 => top,
            _ => floor,
        }
    }
}

impl WorldQuery for FootGround<'_> {
    fn height(&self, x: f32, z: f32) -> f32 {
        let h = self.world.height(x, z);
        self.ribbon(Vec3::new(x, h + 0.4, z), h)
    }
    fn normal(&self, x: f32, z: f32) -> Vec3 {
        self.world.normal(x, z)
    }
    fn blocked(&self, p: Vec3, r: f32) -> bool {
        self.world.blocked(p, r)
    }
    fn push_out(&self, p: Vec3, r: f32) -> Vec2 {
        self.world.push_out(p, r)
    }
    fn surface(&self, x: f32, z: f32) -> Surface {
        self.world.surface(x, z)
    }
    fn water(&self, x: f32, z: f32, t: f32) -> Option<WaterSample> {
        self.world.water(x, z, t)
    }
    fn ground_below(&self, p: Vec3) -> f32 {
        let g = self.world.ground_below(p);
        self.ribbon(p, g)
    }
}

static ROADS: std::sync::OnceLock<RoadIndex> = std::sync::OnceLock::new();

/// The road index of the shared island layout (built once).
pub fn island_roads(lay: &Layout) -> &'static RoadIndex {
    ROADS.get_or_init(|| RoadIndex::new(lay))
}

/// The island road index if the game has built it.
pub fn built_roads() -> Option<&'static RoadIndex> {
    ROADS.get()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::play::world::IslandWorld;

    /// How far the drawn asphalt sits above the gameplay floor (why feet sank
    /// into the road), and that [`FootGround`] puts the feet back on top.
    #[test]
    fn ribbon_sits_above_the_gameplay_floor_and_foot_ground_follows_it() {
        let lay = Layout::new();
        let world = IslandWorld::new(&lay);
        let roads = RoadIndex::new(&lay);
        assert!(!roads.is_empty());
        let fg = FootGround { world: &world, roads: &roads };
        let (mut n, mut sum, mut max, mut err) = (0, 0.0f32, 0.0f32, 0.0f32);
        for road in lay.roads.iter().filter(|r| matches!(r.kind, RoadKind::Asphalt | RoadKind::Lane)) {
            for p in road.pts.iter().step_by(3) {
                let q = Vec3::new(p.x, p.y + 0.4, p.z);
                let floor = world.ground_below(q);
                let top = p.y + RIBBON_LIFT;
                if top - floor > 0.4 || top < floor {
                    continue; // bridge decks, tunnels
                }
                let gap = top - floor;
                sum += gap;
                max = max.max(gap);
                n += 1;
                // junctions and crossings overlap: compare where this ribbon is the top one
                if roads.top(p.x, p.z).is_some_and(|t| (t - top).abs() < 0.02) {
                    err = err.max((fg.ground_below(q) - top).abs());
                }
            }
        }
        let mean = sum / n.max(1) as f32;
        eprintln!("[ground] asphalt ribbon above gameplay floor: mean {:.3} m, max {:.3} m over {n} points; foot ground error {err:.4} m", mean, max);
        assert!(n > 50);
        assert!(err < 0.01, "{err}");
    }
}
