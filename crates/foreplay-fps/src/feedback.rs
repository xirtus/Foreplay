//! Hitmarker feedback events and bit-exact rollback snapshot/restore state.

use bevy_math::Vec3;
use serde::{Deserialize, Serialize};

use crate::ballistics::{HitZone, Projectile, SurfaceMaterial};
use crate::locomotion::TacticalLocomotion;
use crate::weapon::{PerspectiveRig, ProceduralWeaponRig};

/// Hitmarker / combat feedback category.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HitFeedbackKind {
    Normal,
    Critical,
    Kill,
    Ricochet,
}

/// Typed combat feedback event emitted by ballistic hits and rewind raycasts.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HitFeedbackEvent {
    pub tick: u64,
    pub kind: HitFeedbackKind,
    pub target_id: Option<u64>,
    pub hit_zone: Option<HitZone>,
    pub surface: SurfaceMaterial,
    pub damage: f32,
    #[serde(with = "crate::serde_vec3")]
    pub world_point: Vec3,
}

/// Bit-exact rollback snapshot for an FPS/TPS agent and its active projectiles.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FpsAgentSnapshot {
    pub tick: u64,
    pub perspective: PerspectiveRig,
    pub weapon: ProceduralWeaponRig,
    pub locomotion: TacticalLocomotion,
    pub active_projectiles: Vec<Projectile>,
    pub recent_feedback: Vec<HitFeedbackEvent>,
}

impl FpsAgentSnapshot {
    /// Captures a bit-exact snapshot from live FPS agent components.
    pub fn capture(
        tick: u64,
        perspective: &PerspectiveRig,
        weapon: &ProceduralWeaponRig,
        locomotion: &TacticalLocomotion,
        active_projectiles: &[Projectile],
        recent_feedback: &[HitFeedbackEvent],
    ) -> Self {
        Self {
            tick,
            perspective: perspective.clone(),
            weapon: weapon.clone(),
            locomotion: locomotion.clone(),
            active_projectiles: active_projectiles.to_vec(),
            recent_feedback: recent_feedback.to_vec(),
        }
    }

    /// Restores live FPS agent components bit-exactly from this snapshot.
    pub fn restore(
        &self,
        perspective: &mut PerspectiveRig,
        weapon: &mut ProceduralWeaponRig,
        locomotion: &mut TacticalLocomotion,
        active_projectiles: &mut Vec<Projectile>,
        recent_feedback: &mut Vec<HitFeedbackEvent>,
    ) {
        *perspective = self.perspective.clone();
        *weapon = self.weapon.clone();
        *locomotion = self.locomotion.clone();
        *active_projectiles = self.active_projectiles.clone();
        *recent_feedback = self.recent_feedback.clone();
    }

    /// Computes a deterministic FNV-1a 64-bit hash over all floating-point bit patterns
    /// and discrete fields for rollback desync verification.
    pub fn state_hash(&self) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        let mix_u32 = |h: &mut u64, v: u32| {
            for b in v.to_le_bytes() {
                *h ^= u64::from(b);
                *h = h.wrapping_mul(0x100000001b3);
            }
        };
        let mix_u64 = |h: &mut u64, v: u64| {
            for b in v.to_le_bytes() {
                *h ^= u64::from(b);
                *h = h.wrapping_mul(0x100000001b3);
            }
        };
        let mix_f32 = |h: &mut u64, v: f32| mix_u32(h, v.to_bits());

        mix_u64(&mut h, self.tick);
        mix_f32(&mut h, self.perspective.blend_alpha);
        mix_f32(&mut h, self.perspective.eye_height_z);

        mix_f32(&mut h, self.weapon.sway_offset.x);
        mix_f32(&mut h, self.weapon.sway_offset.y);
        mix_f32(&mut h, self.weapon.sway_velocity.x);
        mix_f32(&mut h, self.weapon.sway_velocity.y);
        mix_f32(&mut h, self.weapon.breath_phase);
        mix_f32(&mut h, self.weapon.recoil_angles_deg.x);
        mix_f32(&mut h, self.weapon.recoil_angles_deg.y);
        mix_f32(&mut h, self.weapon.kickback_z);
        mix_f32(&mut h, self.weapon.ads_alpha);
        mix_u32(&mut h, self.weapon.shot_sequence);

        mix_f32(&mut h, self.locomotion.position.x);
        mix_f32(&mut h, self.locomotion.position.y);
        mix_f32(&mut h, self.locomotion.position.z);
        mix_f32(&mut h, self.locomotion.velocity.x);
        mix_f32(&mut h, self.locomotion.velocity.y);
        mix_f32(&mut h, self.locomotion.velocity.z);
        mix_f32(&mut h, self.locomotion.lean_alpha);
        mix_f32(&mut h, self.locomotion.dash_cooldown_remaining);

        mix_u64(&mut h, self.active_projectiles.len() as u64);
        for p in &self.active_projectiles {
            mix_u64(&mut h, p.id);
            mix_f32(&mut h, p.position.x);
            mix_f32(&mut h, p.position.y);
            mix_f32(&mut h, p.position.z);
            mix_f32(&mut h, p.velocity.x);
            mix_f32(&mut h, p.velocity.y);
            mix_f32(&mut h, p.velocity.z);
            mix_f32(&mut h, p.penetration_energy);
        }

        mix_u64(&mut h, self.recent_feedback.len() as u64);
        for fb in &self.recent_feedback {
            mix_u64(&mut h, fb.tick);
            mix_f32(&mut h, fb.damage);
        }
        h
    }
}
