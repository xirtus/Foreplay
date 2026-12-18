//! Target range below the lookout: hinged steel plates at 10 to 150 m plus
//! one plate on a sliding rail. Plates swing as damped pendulums when hit.

use super::weapons::{HitSphere, DT, PLATE_ID_BASE};
use bevy_math::{Mat4, Quat, Vec2, Vec3};
use foreplay_fps::ballistics::{HitZone, SurfaceMaterial};
use foreplay_gameplay::WorldQuery;

/// Pendulum length from hinge to plate centre (m).
pub const PLATE_ARM: f32 = 0.4;
pub const PLATE_RADIUS: f32 = 0.3;

#[derive(Clone, Debug)]
pub struct Plate {
    /// Post foot.
    pub base: Vec3,
    /// Facing yaw (plate faces the firing line).
    pub yaw: f32,
    /// Swing angle about the hinge (rad, + = pushed away) and rate.
    pub angle: f32,
    pub rate: f32,
    pub hits: u32,
    /// Lateral rail travel amplitude (0 = static).
    pub rail: f32,
    pub rail_phase: f32,
    pub distance: f32,
}

impl Plate {
    pub fn offset(&self, t: f32) -> Vec3 {
        if self.rail == 0.0 {
            return Vec3::ZERO;
        }
        let side = Quat::from_rotation_y(self.yaw) * Vec3::X;
        side * self.rail * (t * 0.7 + self.rail_phase).sin()
    }
    pub fn hinge(&self, t: f32) -> Vec3 {
        self.base + self.offset(t) + Vec3::Y * 1.0 + (Quat::from_rotation_y(self.yaw) * Vec3::Z) * 0.02
    }
    /// Hinge frame with the swing applied (plate hangs along -Y).
    pub fn plate_xf(&self, t: f32) -> Mat4 {
        Mat4::from_rotation_translation(Quat::from_rotation_y(self.yaw) * Quat::from_rotation_x(-self.angle), self.hinge(t))
    }
    pub fn center(&self, t: f32) -> Vec3 {
        self.plate_xf(t).transform_point3(Vec3::new(0.0, -PLATE_ARM, 0.0))
    }
}

#[derive(Clone, Debug, Default)]
pub struct Range {
    pub plates: Vec<Plate>,
    /// Firing point, on the ground just outside the lookout tower.
    pub stand: Vec3,
    pub total_hits: u32,
    pub last_hit: Option<(usize, f32)>,
}

/// Firing point distance from the tower centre (its legs splay to ~5 m).
pub const STAND_OFFSET: f32 = 8.0;

impl Range {
    /// Lay the range out from `anchor` (the lookout tower) along the most open
    /// downhill bearing; the firing point sits just outside the tower's legs.
    pub fn new(world: &dyn WorldQuery, anchor: Vec3) -> Self {
        let stand = anchor;
        let mut best = (0.0f32, f32::MIN);
        for k in 0..24 {
            let a = k as f32 / 24.0 * std::f32::consts::TAU;
            let d = Vec2::new(a.sin(), a.cos());
            // score: flat-ish lane that stays below eye height with no big bumps
            let mut score = 0.0;
            for s in [10.0f32, 25.0, 50.0, 100.0, 150.0] {
                let p = Vec2::new(stand.x, stand.z) + d * (s + STAND_OFFSET);
                let h = world.height(p.x, p.y);
                let rel = h - stand.y;
                score -= (rel + s * 0.08).abs() * 0.5 + if rel > 0.5 { 50.0 } else { 0.0 };
                if world.water(p.x, p.y, 0.0).is_some() {
                    score -= 100.0;
                }
            }
            if score > best.1 {
                best = (a, score);
            }
        }
        let a = best.0;
        let d = Vec3::new(a.sin(), 0.0, a.cos());
        let p = anchor + d * STAND_OFFSET;
        let stand = Vec3::new(p.x, world.height(p.x, p.z), p.z);
        let side = Vec3::new(d.z, 0.0, -d.x);
        let mut plates = Vec::new();
        for (i, s) in [10.0f32, 25.0, 50.0, 100.0, 150.0, 35.0].into_iter().enumerate() {
            let lateral = if i == 5 { 0.0 } else { (i as f32 - 2.0) * 1.6 };
            let p = stand + d * s + side * lateral;
            let base = Vec3::new(p.x, world.height(p.x, p.z), p.z);
            plates.push(Plate { base, yaw: a + std::f32::consts::PI, angle: 0.0, rate: 0.0, hits: 0, rail: if i == 5 { 4.0 } else { 0.0 }, rail_phase: 0.0, distance: s });
        }
        Self { plates, stand, total_hits: 0, last_hit: None }
    }

    pub fn hit_spheres(&self, t: f32, out: &mut Vec<HitSphere>) {
        for (i, p) in self.plates.iter().enumerate() {
            out.push(HitSphere { id: PLATE_ID_BASE + i as u64, center: p.center(t), radius: PLATE_RADIUS, zone: HitZone::Torso, surface: SurfaceMaterial::Metal });
        }
    }

    /// A hit with momentum `impulse` (kg m/s-ish) along `dir`.
    pub fn hit(&mut self, id: u64, dir: Vec3, impulse: f32, t: f32) -> Option<usize> {
        let i = id.checked_sub(PLATE_ID_BASE)? as usize;
        let p = self.plates.get_mut(i)?;
        let n = Quat::from_rotation_y(p.yaw) * Vec3::Z;
        // plate swings away from the shooter
        p.rate += -dir.dot(n) * impulse;
        p.hits += 1;
        self.total_hits += 1;
        self.last_hit = Some((i, t));
        Some(i)
    }

    pub fn step(&mut self) {
        for p in &mut self.plates {
            // damped pendulum: I th'' = -m g L sin th - c th'
            let g_over_l = 9.81 / PLATE_ARM;
            p.rate += (-g_over_l * p.angle.sin() - 1.8 * p.rate) * DT;
            p.angle = (p.angle + p.rate * DT).clamp(-1.4, 1.4);
        }
    }
}
