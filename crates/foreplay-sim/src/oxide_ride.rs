// SPDX-License-Identifier: MPL-2.0
//! Oxide's rider in a Threadline activity. The bike owns motion, while one
//! real MST world owns the player, inventory, survival, clock and persistence.
//! Like mst_pro, the renderer passes Y-up metres and looks down -Z at yaw 0.

use bevy_math::Vec3;
use oxide_mst::{
    MstWorld, MstWorldConfig, MstWorldSaveEnvelope, PlayerId, SimTick, vitals::PlayerVitals,
};
use serde::{Deserialize, Serialize};

const MAP_PREFIX: &str = "threadline/";
const _: () = assert!(crate::DEFAULT_SIM_HZ == 2 * SimTick::FIXED_HZ);

#[derive(Debug)]
pub struct OxideRide {
    world: MstWorld,
    player: PlayerId,
    half_step: bool,
}

impl OxideRide {
    /// Create one rider in a fresh, deterministic MST session.
    pub fn new(route: &str, position: Vec3, forward: Vec3) -> Result<Self, String> {
        if route.is_empty() {
            return Err("Expected a route slug".into());
        }
        let mut world = MstWorld::with_config(MstWorldConfig {
            map_name: format!("{MAP_PREFIX}{route}"),
            ..Default::default()
        })
        .map_err(|e| e.to_string())?;
        let player = world.join_player("Rider").map_err(|e| e.to_string())?;
        let mut ride = Self {
            world,
            player,
            half_step: false,
        };
        ride.move_player(position, forward)?;
        Ok(ride)
    }

    fn move_player(&mut self, position: Vec3, forward: Vec3) -> Result<(), String> {
        if !position.is_finite() || !forward.is_finite() || (forward.x == 0.0 && forward.z == 0.0) {
            return Err("Invalid Oxide rider transform".into());
        }
        let yaw = (-forward.x).atan2(-forward.z).to_degrees();
        self.world
            .move_player(self.player, position, yaw)
            .map_err(|e| e.to_string())
    }

    /// Reposition on the same trail. Keep the rider's survival progress and clock.
    pub fn restart_at(&mut self, route: &str, position: Vec3, forward: Vec3) -> Result<(), String> {
        if self.route() != route {
            return Err(format!(
                "Oxide save is for {}, expected {route}",
                self.route()
            ));
        }
        self.move_player(position, forward)
    }

    /// Publish every 120 Hz bike pose. Oxide's 60 Hz world samples vitals
    /// every 250 ms. Latch effort until that sample so a short sprint counts
    /// even if released before the sample boundary.
    pub fn step(&mut self, position: Vec3, forward: Vec3, sprinting: bool) -> Result<(), String> {
        self.move_player(position, forward)?;
        let sprint = sprinting && self.can_sprint();
        let entity = self
            .world
            .player_entity(self.player)
            .ok_or("Missing Oxide rider")?;
        let mut vitals = self
            .world
            .ecs
            .get_mut::<PlayerVitals>(entity)
            .ok_or("Missing Oxide vitals")?;
        // A small residual may remain after subtracting the 250 ms pulse.
        let pending = self.half_step || vitals.accumulator_s >= SimTick::FIXED_DT * 0.5;
        vitals.sprinting = sprint || (pending && vitals.sprinting);
        self.half_step = !self.half_step;
        if !self.half_step {
            self.world.tick_fixed();
        }
        Ok(())
    }

    fn vitals(&self) -> &PlayerVitals {
        self.world
            .player_vitals(self.player)
            .expect("rider present for the life of this activity")
    }

    /// Exhaustion ends a sprint. Wait for Oxide's low-stamina threshold
    /// before starting another one, avoiding alternating sprint/regen ticks.
    pub fn can_sprint(&self) -> bool {
        let v = self.vitals();
        !v.dead
            && !v.downed
            && v.stamina > 0.0
            && (v.sprinting || v.stamina >= v.low_stamina_threshold)
    }

    pub fn stamina(&self) -> f32 {
        self.vitals().stamina
    }

    /// Elapsed whole MST ticks (60 Hz).
    pub fn ticks(&self) -> u64 {
        self.world.current_tick().0
    }

    pub fn position(&self) -> Vec3 {
        self.world
            .player_pos(self.player)
            .expect("rider present for the life of this activity")
    }

    pub fn route(&self) -> &str {
        self.world
            .map_name()
            .strip_prefix(MAP_PREFIX)
            .expect("Threadline map")
    }

    /// Write a native save readable by MstWorld::from_save_envelope. The
    /// Foreplay clock phase is an extension outside MST's SHA-256 payload.
    pub fn checkpoint_json(&self) -> Result<String, String> {
        #[derive(Serialize)]
        struct Checkpoint {
            #[serde(flatten)]
            world: MstWorldSaveEnvelope,
            threadline_half_step: bool,
        }
        let world = self.world.to_save_envelope();
        world.verify_integrity().map_err(|e| e.to_string())?;
        serde_json::to_string(&Checkpoint {
            world,
            threadline_half_step: self.half_step,
        })
        .map_err(|e| e.to_string())
    }

    /// Restore a single-rider activity after verifying the native envelope.
    pub fn from_checkpoint_json(json: &str) -> Result<Self, String> {
        #[derive(Deserialize)]
        struct Phase {
            #[serde(default)]
            threadline_half_step: bool,
        }
        let save: MstWorldSaveEnvelope = serde_json::from_str(json).map_err(|e| e.to_string())?;
        let phase: Phase = serde_json::from_str(json).map_err(|e| e.to_string())?;
        if save
            .map_name
            .strip_prefix(MAP_PREFIX)
            .is_none_or(str::is_empty)
            || save.players.len() != 1
        {
            return Err("Expected a single-rider Threadline save".into());
        }
        let (&id, rider) = save
            .players
            .first_key_value()
            .ok_or("Missing Oxide rider")?;
        if id != rider.id.0 {
            return Err("Invalid Oxide rider id".into());
        }
        let world = MstWorld::from_save_envelope(&save).map_err(|e| e.to_string())?;
        Ok(Self {
            world,
            player: rider.id,
            half_step: phase.threadline_half_step,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thirty_seconds_of_biking_advance_thirty_seconds_of_oxide() -> Result<(), String> {
        let mut rider = OxideRide::new("alder-slot", Vec3::ZERO, Vec3::NEG_Z)?;
        for i in 1..=3600 {
            let pos = Vec3::NEG_Z * (i as f32 / 10.0);
            rider.step(pos, Vec3::NEG_Z, i <= 1200)?;
            assert_eq!(rider.ticks(), i / 2);
            assert_eq!(rider.position(), pos);
            match i {
                120 => assert!((rider.stamina() - 85.0).abs() < 0.001),
                810 => assert!(!rider.can_sprint()),
                _ => {}
            }
        }
        assert_eq!(rider.ticks(), 1800);
        assert_eq!(rider.stamina(), 100.0);
        assert!(rider.can_sprint());
        assert!(rider.vitals().food < PlayerVitals::default().food);
        Ok(())
    }

    #[test]
    fn native_save_roundtrip_keeps_clock_phase_and_pending_effort() -> Result<(), String> {
        let mut rider = OxideRide::new("alder-slot", Vec3::ZERO, Vec3::NEG_Z)?;
        for i in 0..149 {
            rider.step(Vec3::X, Vec3::NEG_X, i <= 120)?;
        }
        let save = rider.checkpoint_json()?;
        let native: MstWorldSaveEnvelope = serde_json::from_str(&save).unwrap();
        native.verify_integrity().unwrap();
        assert_eq!(native.players[&rider.player.0].yaw_deg, 90.0);
        let mut restored = OxideRide::from_checkpoint_json(&save)?;
        assert_eq!(restored.route(), "alder-slot");
        assert_eq!(restored.position(), Vec3::X);
        assert_eq!(restored.ticks(), 74);
        assert_eq!(restored.stamina(), rider.stamina());
        restored.step(Vec3::Z, Vec3::Z, false)?;
        assert_eq!(restored.ticks(), 75);
        assert!(restored.stamina() < rider.stamina());
        assert!(
            restored
                .restart_at("hemlock-chute", Vec3::ZERO, Vec3::X)
                .is_err()
        );
        assert_eq!(restored.position(), Vec3::Z);
        restored.restart_at("alder-slot", Vec3::ZERO, Vec3::X)?;
        assert_eq!(restored.ticks(), 75);
        assert_eq!(restored.position(), Vec3::ZERO);
        let corrupt = save.replace("threadline/alder-slot", "threadline/hemlock-chute");
        assert!(OxideRide::from_checkpoint_json(&corrupt).is_err());
        Ok(())
    }
}
