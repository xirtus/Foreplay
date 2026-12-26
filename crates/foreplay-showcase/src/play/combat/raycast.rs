//! Rays and segments against the island: terrain heightfield march, solid
//! props (through [`WorldQuery::blocked`]) and water surfaces.
//!
//! Every shot, tracer, line-of-sight check and weapon-obstruction probe goes
//! through [`raycast_world`], so bullets stop on exactly the ground the
//! player walks on.

use bevy_math::{Vec2, Vec3};
use foreplay_fps::ballistics::{BallisticObstacle, SurfaceMaterial};
use foreplay_gameplay::{Surface, WorldQuery};

/// What a ray hit in the world (targets and enemies are tested separately).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WorldHitKind {
    Terrain(Surface),
    /// A solid prop: building, wall, sea stack, tree trunk.
    Solid,
    Water,
}

#[derive(Clone, Copy, Debug)]
pub struct WorldHit {
    /// Distance along the (unit) ray.
    pub t: f32,
    pub point: Vec3,
    /// Unit surface normal facing the ray origin side.
    pub normal: Vec3,
    pub kind: WorldHitKind,
}

impl WorldHit {
    /// Ballistic material used for penetration / ricochet physics.
    pub fn material(&self) -> SurfaceMaterial {
        match self.kind {
            WorldHitKind::Terrain(Surface::Rock) | WorldHitKind::Terrain(Surface::Asphalt) | WorldHitKind::Terrain(Surface::Cobble) => SurfaceMaterial::Concrete,
            WorldHitKind::Terrain(_) => SurfaceMaterial::Wood, // soil: soaks energy, shallow ricochet
            WorldHitKind::Solid => SurfaceMaterial::Concrete,
            WorldHitKind::Water => SurfaceMaterial::Flesh, // no ricochet, stops fast
        }
    }

    /// A slab the ballistic solver can resolve (penetrate, ricochet or stop).
    /// Ground and rock are treated as metres-thick so nothing tunnels through.
    pub fn obstacle(&self) -> BallisticObstacle {
        let thickness = match self.kind {
            WorldHitKind::Water => 1.5,
            _ => 4.0,
        };
        BallisticObstacle { center: self.point, normal: self.normal, face_radius: 2.0, thickness, material: self.material() }
    }
}

/// Max terrain slope (rise / run) the march assumes between samples. Cliffs
/// steeper than this are caught by the sign change + bisection.
const SLOPE_K: f32 = 1.4;

/// The stride over open ground is as long as the ray is high, longer than a garden wall is thick.
/// So rays up to this long (one step of a bullet, a blade, a look across a room) feel for solids
/// every [`THIN`] metres on the way. Longer ones only choose where to aim and whom to notice.
const NEAR: f32 = 12.0;
const THIN: f32 = 0.12;

/// March a ray from `o` along unit `d` up to `max_t` metres. `time` feeds the
/// water query. Returns the first terrain, solid or water hit.
pub fn raycast_world(world: &dyn WorldQuery, o: Vec3, d: Vec3, max_t: f32, time: f32) -> Option<WorldHit> {
    let d = d.normalize_or_zero();
    if d == Vec3::ZERO || !o.is_finite() || max_t <= 0.0 {
        return None;
    }
    let horiz = Vec2::new(d.x, d.z).length();
    let denom = (d.y.abs() + SLOPE_K * horiz).max(0.05);
    let above = |p: Vec3| p.y - world.height(p.x, p.z);
    let water_above = |p: Vec3| -> Option<f32> { world.water(p.x, p.z, time).map(|w| p.y - w.height) };

    let mut t = 0.0f32;
    let mut prev_t = 0.0f32;
    let mut prev_clear = above(o);
    let mut prev_water = water_above(o);
    // A ray that starts under ground (e.g. muzzle poking into a slope) hits at once.
    if prev_clear < 0.0 {
        let n = world.normal(o.x, o.z);
        return Some(WorldHit { t: 0.0, point: o, normal: n, kind: WorldHitKind::Terrain(world.surface(o.x, o.z)) });
    }
    while t < max_t {
        let step = (prev_clear.max(0.0) / denom * 0.8).clamp(0.12, 6.0);
        t = (t + step).min(max_t);
        let p = o + d * t;
        let clear = above(p);
        let water = water_above(p);
        if clear < 0.0 {
            // bisection on the sign change of (y - h)
            let (mut lo, mut hi) = (prev_t, t);
            for _ in 0..14 {
                let mid = 0.5 * (lo + hi);
                if above(o + d * mid) < 0.0 {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            let hit_t = 0.5 * (lo + hi);
            let hp = o + d * hit_t;
            // water above the ground at the hit point wins if the ray crossed it first
            if let Some(w) = water_crossing(o, d, prev_t, hit_t, prev_water, &water_above) {
                return Some(w);
            }
            let mut n = world.normal(hp.x, hp.z);
            if n.dot(d) > 0.0 {
                n = -n;
            }
            return Some(WorldHit { t: hit_t, point: hp, normal: n, kind: WorldHitKind::Terrain(world.surface(hp.x, hp.z)) });
        }
        if let Some(w) = water_crossing(o, d, prev_t, t, prev_water, &water_above) {
            return Some(w);
        }
        let feel = if max_t <= NEAR { ((t - prev_t) / THIN).ceil().max(1.0) } else { 1.0 };
        let at = |i: f32| prev_t + (t - prev_t) * i / feel;
        if let Some(i) = (1..=feel as u32).map(|i| i as f32).find(|&i| world.blocked(o + d * at(i), 0.02)) {
            // refine the entry into the solid
            let (mut lo, mut hi) = (at(i - 1.0), at(i));
            for _ in 0..10 {
                let mid = 0.5 * (lo + hi);
                if world.blocked(o + d * mid, 0.02) {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            let hp = o + d * lo;
            let push = world.push_out(o + d * hi, 0.3);
            let mut n = if push.length_squared() > 1e-8 { Vec3::new(push.x, 0.0, push.y).normalize() } else { -d };
            if n.dot(d) > 0.0 {
                n = -n;
            }
            return Some(WorldHit { t: lo, point: hp, normal: n, kind: WorldHitKind::Solid });
        }
        prev_t = t;
        prev_clear = clear;
        prev_water = water;
    }
    None
}

fn water_crossing(o: Vec3, d: Vec3, t0: f32, t1: f32, w0: Option<f32>, water_above: &dyn Fn(Vec3) -> Option<f32>) -> Option<WorldHit> {
    let w1 = water_above(o + d * t1)?;
    let w0 = w0?;
    if w0 >= 0.0 && w1 < 0.0 {
        let f = (w0 / (w0 - w1)).clamp(0.0, 1.0);
        let t = t0 + (t1 - t0) * f;
        return Some(WorldHit { t, point: o + d * t, normal: Vec3::Y, kind: WorldHitKind::Water });
    }
    None
}

/// Segment `a -> b` against the world (projectile steps, line of sight).
pub fn segment_world(world: &dyn WorldQuery, a: Vec3, b: Vec3, time: f32) -> Option<WorldHit> {
    let d = b - a;
    let len = d.length();
    if len < 1e-5 {
        return None;
    }
    raycast_world(world, a, d / len, len, time)
}

/// Clear line of sight between two points (eyes / sensors).
pub fn line_of_sight(world: &dyn WorldQuery, a: Vec3, b: Vec3, time: f32) -> bool {
    match segment_world(world, a, b, time) {
        None => true,
        // water does not block sight
        Some(h) => matches!(h.kind, WorldHitKind::Water) && segment_world_no_water(world, h.point + (b - a).normalize() * 0.05, b),
    }
}

fn segment_world_no_water(world: &dyn WorldQuery, a: Vec3, b: Vec3) -> bool {
    let d = b - a;
    let n = (d.length() / 1.0).ceil().max(1.0) as usize;
    (1..=n).all(|i| {
        let p = a + d * (i as f32 / n as f32);
        p.y >= world.height(p.x, p.z) && !world.blocked(p, 0.02)
    })
}

/// Ray / sphere: distance along unit `d` to the first intersection, if any within `max_t`.
pub fn ray_sphere(o: Vec3, d: Vec3, max_t: f32, c: Vec3, r: f32) -> Option<f32> {
    let oc = o - c;
    let b = oc.dot(d);
    let cc = oc.length_squared() - r * r;
    if cc > 0.0 && b > 0.0 {
        return None;
    }
    let disc = b * b - cc;
    if disc < 0.0 {
        return None;
    }
    let t = (-b - disc.sqrt()).max(0.0);
    (t <= max_t).then_some(t)
}

#[cfg(test)]
pub(crate) mod test_world {
    //! Small analytic worlds for unit tests (no Layout build needed).
    use super::*;
    use foreplay_gameplay::WaterSample;

    /// Flat ground at `ground`, optional solid pillar, optional water level.
    pub struct FlatWorld {
        pub ground: f32,
        pub pillar: Option<(Vec2, f32)>,
        pub water: Option<f32>,
    }

    impl FlatWorld {
        pub fn new(ground: f32) -> Self {
            Self { ground, pillar: None, water: None }
        }
    }

    impl WorldQuery for FlatWorld {
        fn height(&self, _x: f32, _z: f32) -> f32 {
            self.ground
        }
        fn blocked(&self, p: Vec3, r: f32) -> bool {
            self.push_out(p, r) != Vec2::ZERO
        }
        fn push_out(&self, p: Vec3, r: f32) -> Vec2 {
            if let Some((c, rad)) = self.pillar {
                let d = Vec2::new(p.x, p.z) - c;
                let l = d.length();
                if l < rad + r && l > 1e-5 {
                    return d / l * (rad + r - l);
                }
            }
            Vec2::ZERO
        }
        fn surface(&self, _x: f32, _z: f32) -> Surface {
            Surface::Dirt
        }
        fn water(&self, _x: f32, _z: f32, _t: f32) -> Option<WaterSample> {
            self.water.map(|h| WaterSample { height: h, normal: Vec3::Y, flow: Vec2::ZERO, breaking: 0.0 })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::test_world::FlatWorld;
    use super::*;

    #[test]
    fn ray_hits_flat_ground_exactly() {
        let w = FlatWorld::new(2.0);
        let o = Vec3::new(0.0, 12.0, 0.0);
        let d = Vec3::new(1.0, -1.0, 0.0).normalize();
        let h = raycast_world(&w, o, d, 100.0, 0.0).expect("hit");
        assert!((h.point.y - 2.0).abs() < 1e-3, "{:?}", h.point);
        assert!((h.point.x - 10.0).abs() < 1e-2);
        assert!(h.normal.dot(Vec3::Y) > 0.99);
    }

    #[test]
    fn ray_stops_at_pillar_before_ground() {
        let mut w = FlatWorld::new(0.0);
        w.pillar = Some((Vec2::new(20.0, 0.0), 1.0));
        let h = raycast_world(&w, Vec3::new(0.0, 1.5, 0.0), Vec3::X, 100.0, 0.0).expect("hit");
        assert_eq!(h.kind, WorldHitKind::Solid);
        assert!((h.t - 19.0).abs() < 0.05, "t = {}", h.t);
        assert!(h.normal.x < -0.9);
    }

    #[test]
    fn a_thin_wall_stops_a_bullet_wherever_it_stands() {
        use foreplay_gameplay::testworld::{SolidBox, TestWorld};
        for i in 0..300 {
            let x = 0.3 + i as f32 * 0.03;
            let mut w = TestWorld::flat();
            w.boxes.push(SolidBox { min: Vec3::new(x, 0.0, -2.0), max: Vec3::new(x + 0.1, 3.0, 2.0) });
            let h = segment_world(&w, Vec3::new(0.0, 1.5, 0.0), Vec3::new(10.0, 1.4, 0.0), 0.0).unwrap_or_else(|| panic!("through the wall at {x} m"));
            assert!((h.point.x - x).abs() < 0.05, "wall at {x}, hit at {}", h.point.x);
        }
    }

    #[test]
    fn water_surface_is_hit_before_the_bed() {
        let mut w = FlatWorld::new(-3.0);
        w.water = Some(0.0);
        let h = raycast_world(&w, Vec3::new(0.0, 5.0, 0.0), Vec3::new(1.0, -1.0, 0.0).normalize(), 100.0, 0.0).expect("hit");
        assert_eq!(h.kind, WorldHitKind::Water);
        assert!(h.point.y.abs() < 0.05);
    }
}
