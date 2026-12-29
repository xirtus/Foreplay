//! The ground the feet stand on, as the player *sees* it.
//!
//! `IslandWorld::ground_below` answers with the gameplay floor (carved
//! terrain, decks, walkable solids). The asphalt and lane ribbons are drawn
//! on top of that floor (`road::mesh`: about the centre-line height + 0.10 m
//! over a carve 0.05-0.12 m deep: measured 0.20 m mean, 0.35 m max above
//! `ground_below`), so feet planted on the gameplay floor
//! sink into the visible road. [`FootGround`] adds the ribbon tops back for
//! foot placement only; the simulation keeps its own floor.

use crate::layout::Layout;
use bevy_math::{Vec2, Vec3};
use foreplay_gameplay::{Surface, WaterSample, WorldQuery};

/// The drawn asphalt, without the gravel beside it.
#[derive(Debug, Default)]
pub struct RoadIndex(std::sync::Arc<crate::road::Decks>);

impl RoadIndex {
    pub fn new(lay: &Layout) -> Self {
        Self(std::sync::Arc::new(crate::road::Decks::new(lay)))
    }

    /// Top of the drawn road at x, z (None off the asphalt).
    pub fn top(&self, x: f32, z: f32) -> Option<f32> {
        self.0.top(Vec2::new(x, z), 0.0, false, |_| true)
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// A world view for foot placement: the gameplay world plus the visible
/// road ribbons. Every other query is forwarded unchanged.
pub struct FootGround<'a> {
    pub world: &'a (dyn WorldQuery + Sync),
    pub roads: &'a RoadIndex,
}

impl std::fmt::Debug for FootGround<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FootGround").field("none", &self.roads.is_empty()).finish()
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
    ROADS.get_or_init(|| crate::play::world::built_road_decks().map(RoadIndex).unwrap_or_else(|| RoadIndex::new(lay)))
}

/// The island road index if the game has built it.
pub fn built_roads() -> Option<&'static RoadIndex> {
    ROADS.get()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::RoadKind;
    use crate::play::world::IslandWorld;

    /// How far the drawn asphalt sits above the gameplay floor (why feet sank
    /// into the road), and that [`FootGround`] puts the feet back on top.
    #[test]
    fn ribbon_sits_above_the_gameplay_floor_and_foot_ground_follows_it() {
        let lay = Layout::new();
        let world = IslandWorld::new(&lay);
        let roads = RoadIndex::new(&lay);
        let shared = island_roads(&lay);
        let physics = crate::play::world::built_road_decks().unwrap();
        assert!(std::sync::Arc::ptr_eq(&shared.0, &physics));
        assert!(!std::sync::Arc::ptr_eq(&roads.0, &physics));
        assert!(!roads.is_empty());
        let fg = FootGround { world: &world, roads: &roads };
        let (mut n, mut sum, mut max, mut err) = (0, 0.0f32, 0.0f32, 0.0f32);
        for road in lay.roads.iter().filter(|r| matches!(r.kind, RoadKind::Asphalt | RoadKind::Lane)) {
            for p in road.pts.iter().step_by(3) {
                let q = Vec3::new(p.x, p.y + 0.4, p.z);
                let floor = world.ground_below(q);
                let Some(top) = roads.top(p.x, p.z) else { continue };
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
