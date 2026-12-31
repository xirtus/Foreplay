// SPDX-License-Identifier: MPL-2.0
//! Dedicated native journal for the shared winter sandbox.

use super::{
    BowWave, COLS, DeepPlay, DeepTruck, Field, Lane, PARTICLE_CAP, Particle, ROWS, TruckReceipt,
    Vec3,
};
use crate::rainline::{
    mud_k10::K10,
    snow_tools::{SnowTools, SnowToolsCheckpoint},
    snowman_play::{SnowmanCheckpoint, SnowmanPlay},
    walk::Walking,
};
use foreplay_platform::save_slot::SaveSlot;
use serde::{Deserialize, Serialize};
use std::path::Path;

const FORMAT: u32 = 1;
const SLOT: &str = "shared-snow";

pub(crate) struct SharedSnowJournal {
    slot: SaveSlot,
    revision: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SnowPlayerPose {
    eye_m: [u32; 3],
    yaw_rad: u32,
    pitch_rad: u32,
    fov_deg: u32,
    in_truck: bool,
    third_person: bool,
}

impl SnowPlayerPose {
    fn new(eye: Vec3, yaw: f32, pitch: f32, fov: f32, scene: &DeepPlay) -> Self {
        Self {
            eye_m: eye.to_array().map(f32::to_bits),
            yaw_rad: yaw.to_bits(),
            pitch_rad: pitch.to_bits(),
            fov_deg: fov.to_bits(),
            in_truck: scene.in_truck,
            third_person: scene.third_person,
        }
    }

    pub(crate) fn view(self) -> (Vec3, f32, f32, f32) {
        (
            Vec3::from_array(self.eye_m.map(f32::from_bits)),
            f32::from_bits(self.yaw_rad),
            f32::from_bits(self.pitch_rad),
            f32::from_bits(self.fov_deg),
        )
    }

    fn validate(self) -> Result<(), String> {
        let (eye, yaw, pitch, fov) = self.view();
        if !eye.is_finite()
            || eye.abs().max_element() > 500.0
            || !yaw.is_finite()
            || !(-std::f32::consts::FRAC_PI_2..=std::f32::consts::FRAC_PI_2).contains(&pitch)
            || !(1.0..179.0).contains(&fov)
        {
            return Err("invalid saved Rainline shared-snow player view".into());
        }
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SharedSnowState {
    truck: DeepTruckCheckpoint,
    tools: SnowToolsCheckpoint,
    snowman: SnowmanCheckpoint,
    pub(crate) player: SnowPlayerPose,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Payload {
    version: u32,
    state: SharedSnowState,
}

#[derive(Serialize)]
struct PayloadRef<'a> {
    version: u32,
    state: &'a SharedSnowState,
}

pub(crate) struct LoadedSnow {
    pub(crate) state: SharedSnowState,
    pub(crate) payload: Vec<u8>,
}

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct DeepTruckCheckpoint {
    rig: K10,
    field: Field,
    powder: Vec<Particle>,
    bow: BowWave,
    previous_bumper: [Vec3; 2],
    receipt: TruckReceipt,
    tick: u32,
}

impl DeepTruck {
    pub(super) fn checkpoint(&self) -> DeepTruckCheckpoint {
        DeepTruckCheckpoint {
            rig: self.rig.clone(),
            field: self.field.clone(),
            powder: self.powder.clone(),
            bow: self.bow.clone(),
            previous_bumper: self.previous_bumper,
            receipt: self.receipt.clone(),
            tick: self.tick,
        }
    }

    pub(super) fn restore(checkpoint: DeepTruckCheckpoint) -> Result<Self, String> {
        let saved = checkpoint.field;
        let count = ROWS * COLS;
        if saved.cells.len() != count
            || saved.bed.len() != count
            || saved.snow.len() != count
            || saved.bow_m.len() != count
        {
            return Err("Rainline shared-snow field has the wrong dimensions".into());
        }
        let lane = Lane::new()?;
        if saved.lane.start.to_array() != lane.start.to_array()
            || saved.lane.forward.to_array() != lane.forward.to_array()
        {
            return Err("Rainline shared-snow field does not match this drift".into());
        }
        if saved.cells.iter().enumerate().any(|(index, cell)| {
            !cell.cut_m.is_finite()
                || !cell.rim_m.is_finite()
                || !cell.packed_m.is_finite()
                || !cell.placed_m.is_finite()
                || !cell.placed_kg.is_finite()
                || cell.cut_m < 0.0
                || cell.rim_m < 0.0
                || cell.packed_m < 0.0
                || cell.placed_m < 0.0
                || cell.placed_kg < 0.0
                || cell.cut_m > saved.snow[index] + 1.0e-5
                || !saved.bed[index].is_finite()
                || !saved.snow[index].is_finite()
        }) || saved
            .bow_m
            .iter()
            .any(|depth| !depth.is_finite() || *depth < 0.0)
            || !saved.bow_kg.is_finite()
            || saved.bow_kg < 0.0
            || !saved.removed_m3.is_finite()
            || saved.removed_m3 < 0.0
            || !saved.rim_m3.is_finite()
            || saved.rim_m3 < 0.0
        {
            return Err("Rainline shared-snow field contains invalid material".into());
        }
        if checkpoint.powder.len() > PARTICLE_CAP
            || checkpoint.powder.iter().any(|particle| {
                !particle.p.is_finite()
                    || !particle.velocity.is_finite()
                    || !particle.age.is_finite()
                    || !particle.radius.is_finite()
                    || particle.age < 0.0
                    || particle.radius <= 0.0
            })
            || checkpoint
                .previous_bumper
                .iter()
                .any(|point| !point.is_finite())
        {
            return Err("Rainline shared-snow save contains invalid snow spray".into());
        }
        checkpoint.rig.validate_checkpoint()?;
        checkpoint.bow.validate_checkpoint()?;
        Ok(Self {
            rig: checkpoint.rig,
            field: saved,
            powder: checkpoint.powder,
            bow: checkpoint.bow,
            previous_bumper: checkpoint.previous_bumper,
            receipt: checkpoint.receipt,
            tick: checkpoint.tick,
        })
    }
}

impl SharedSnowJournal {
    pub(crate) fn open(directory: Option<&Path>) -> Result<(Self, Option<LoadedSnow>), String> {
        let slot = match directory {
            Some(path) => SaveSlot::in_directory(path, SLOT),
            None => SaveSlot::user("Rainline", SLOT),
        }
        .map_err(|error| error.to_string())?;
        let saved = slot
            .candidates()
            .map_err(|error| error.to_string())?
            .into_iter()
            .next();
        let revision = saved.as_ref().map_or(0, |item| item.revision);
        let loaded = if let Some(item) = saved {
            let saved: Payload =
                serde_json::from_slice(&item.payload).map_err(|error| error.to_string())?;
            if saved.version != FORMAT {
                return Err(format!(
                    "unsupported Rainline shared-snow save version {}",
                    saved.version
                ));
            }
            saved.state.player.validate()?;
            Some(LoadedSnow {
                state: saved.state,
                payload: item.payload,
            })
        } else {
            None
        };
        Ok((Self { slot, revision }, loaded))
    }

    pub(crate) fn revision(&self) -> u64 {
        self.revision
    }

    pub(crate) fn save(&mut self, state: &SharedSnowState) -> Result<Vec<u8>, String> {
        let payload = state.encode()?;
        self.revision = self
            .slot
            .publish(self.revision, &payload)
            .map_err(|error| error.to_string())?;
        Ok(payload)
    }
}

impl SharedSnowState {
    pub(crate) fn encode(&self) -> Result<Vec<u8>, String> {
        self.player.validate()?;
        serde_json::to_vec(&PayloadRef {
            version: FORMAT,
            state: self,
        })
        .map_err(|error| error.to_string())
    }
}

impl DeepPlay {
    pub(crate) fn checkpoint(&self, eye: Vec3, yaw: f32, pitch: f32, fov: f32) -> SharedSnowState {
        SharedSnowState {
            truck: self.truck.checkpoint(),
            tools: self.tools.checkpoint(),
            snowman: self.snowman.checkpoint(),
            player: SnowPlayerPose::new(eye, yaw, pitch, fov, self),
        }
    }

    pub(crate) fn restore(&mut self, saved: SharedSnowState) -> Result<SnowPlayerPose, String> {
        saved.player.validate()?;
        let truck = DeepTruck::restore(saved.truck)?;
        let tools = SnowTools::from_checkpoint(saved.tools, &truck.field)?;
        let snowman = SnowmanPlay::from_checkpoint(saved.snowman, &truck.field)?;

        self.truck = truck;
        self.tools = tools;
        self.snowman = snowman;
        self.in_truck = saved.player.in_truck;
        self.third_person = saved.player.third_person;
        self.walking = Walking::default();
        self.boots = super::boot_rig::BootRig::default();
        if let Some(locomotion) = &mut self.locomotion {
            locomotion.reset();
        }
        self.fixed_time = 0.0;
        self.mesh_age = 1.0;
        self.mesh_dirty = true;
        self.tool_effort = 0.0;
        Ok(saved.player)
    }
}

pub(crate) fn snapshot_fingerprint(payload: &[u8]) -> String {
    // Stable receipt identifier for comparing two captured save payloads.
    let digest = payload
        .iter()
        .fold(0xcbf2_9ce4_8422_2325_u64, |state, &byte| {
            (state ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
        });
    format!("{digest:016x}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rainline::snow_tools::SnowAction;
    use crate::rainline::walk::WalkInput;
    use bevy_math::Vec2;
    use foreplay_physics::vehicle::VehicleInput;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn scratch_directory(label: &str) -> std::path::PathBuf {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock before epoch")
            .as_nanos();
        std::env::temp_dir().join(format!("rainline-{label}-{}-{stamp}", std::process::id()))
    }

    #[test]
    fn shared_snow_journal_reopens_the_exact_field_and_midair_snowball() {
        let directory = scratch_directory("shared-snow-journal");
        fs::create_dir_all(&directory).unwrap();

        let mut scene = DeepPlay::simulation(false).unwrap();
        let lane = scene.truck.field.lane;
        let mut eye = scene.entry_view().eye;
        scene.toggle_truck();
        for _ in 0..420 {
            let drive = scene.truck.scripted_input();
            scene.tick(&mut eye, WalkInput::default(), drive).unwrap();
        }

        // Save while the K10 is moving, with a live bow crest and airborne
        // snow spray, then continue the same input on both copies.
        let mid_drive = scene.checkpoint(eye, 0.05, -0.08, 60.0);
        let mid_payload = mid_drive.encode().unwrap();
        assert!(mid_payload.len() <= foreplay_platform::save_slot::MAX_PAYLOAD);
        eprintln!(
            "shared-snow mid-drive save: {} bytes, fingerprint {}",
            mid_payload.len(),
            snapshot_fingerprint(&mid_payload)
        );
        let (mut journal, loaded) = SharedSnowJournal::open(Some(&directory)).unwrap();
        assert!(loaded.is_none());
        assert_eq!(journal.save(&mid_drive).unwrap(), mid_payload);
        let first_revision = journal.revision();
        drop(journal);

        let (journal, loaded) = SharedSnowJournal::open(Some(&directory)).unwrap();
        assert_eq!(journal.revision(), first_revision);
        let loaded = loaded.expect("shared-snow generation was not reopened");
        assert_eq!(loaded.payload, mid_payload);
        let (restored_eye, yaw, pitch, fov) = loaded.state.player.view();
        assert_eq!(restored_eye.to_array(), eye.to_array());
        let mut restored = DeepPlay::simulation(false).unwrap();
        let pose = restored.restore(loaded.state).unwrap();
        assert_eq!(pose, mid_drive.player);
        assert_eq!(
            restored
                .checkpoint(restored_eye, yaw, pitch, fov)
                .encode()
                .unwrap(),
            mid_payload
        );

        let mut eye_a = eye;
        let mut eye_b = restored_eye;
        for _ in 0..42 {
            let drive = scene.truck.scripted_input();
            scene.tick(&mut eye_a, WalkInput::default(), drive).unwrap();
            restored
                .tick(&mut eye_b, WalkInput::default(), drive)
                .unwrap();
        }
        assert_eq!(eye_a.to_array(), eye_b.to_array());
        assert_eq!(
            scene.checkpoint(eye_a, 0.05, -0.08, 60.0).encode().unwrap(),
            restored
                .checkpoint(eye_b, 0.05, -0.08, 60.0)
                .encode()
                .unwrap()
        );

        // Continue the same take, leave the truck, and create material carried
        // by the tools. A throw is checkpointed while its flight is airborne.
        for _ in 0..640 {
            let drive = scene.truck.scripted_input();
            scene.tick(&mut eye_a, WalkInput::default(), drive).unwrap();
        }
        let view = scene.toggle_truck();
        let _ = view;
        let spot = lane.point(5.20, 0.55);
        let mut eye = Vec3::new(spot.x, scene.truck.field.support_at(spot) + 1.68, spot.y);
        let forward = lane.forward;
        let mut dug = false;
        for index in 0..24 {
            let turn = index as f32 * std::f32::consts::TAU / 24.0;
            let direction = Vec2::new(
                forward.x * turn.cos() - forward.y * turn.sin(),
                forward.x * turn.sin() + forward.y * turn.cos(),
            );
            let aim = Vec3::new(direction.x, -0.55, direction.y);
            if scene.snow_action(SnowAction::Dig, eye, aim) {
                dug = true;
                break;
            }
        }
        assert!(dug, "no in-reach snow for the carried-snow probe");
        assert!(scene.snow_action(
            SnowAction::Pack,
            eye,
            Vec3::new(forward.x, -0.45, forward.y)
        ));
        assert!(scene.snow_action(
            SnowAction::Throw,
            eye,
            Vec3::new(forward.x, 0.08, forward.y)
        ));
        for _ in 0..9 {
            scene
                .tick(&mut eye, WalkInput::default(), VehicleInput::default())
                .unwrap();
        }
        assert!(scene.tools.mass_kg() > 0.0);
        let in_flight = scene.checkpoint(eye, 0.2, -0.12, 58.0);
        let flight_payload = in_flight.encode().unwrap();
        assert!(flight_payload.len() <= foreplay_platform::save_slot::MAX_PAYLOAD);
        eprintln!(
            "shared-snow in-flight save: {} bytes, fingerprint {}",
            flight_payload.len(),
            snapshot_fingerprint(&flight_payload)
        );

        let next_revision = journal.revision() + 1;
        let (mut continuing, _loaded) = SharedSnowJournal::open(Some(&directory)).unwrap();
        assert_eq!(continuing.save(&in_flight).unwrap(), flight_payload);
        assert_eq!(continuing.revision(), next_revision);
        drop(continuing);
        let (reopened, loaded) = SharedSnowJournal::open(Some(&directory)).unwrap();
        assert_eq!(reopened.revision(), next_revision);
        let loaded = loaded.expect("in-flight snowball save was not reopened");
        assert_eq!(loaded.payload, flight_payload);
        let (flight_eye, flight_yaw, flight_pitch, flight_fov) = loaded.state.player.view();
        let mut from_journal = DeepPlay::simulation(false).unwrap();
        from_journal.restore(loaded.state).unwrap();
        let mut flight_eye_b = flight_eye;
        let mut eye_a = eye;
        for _ in 0..90 {
            scene
                .tick(&mut eye_a, WalkInput::default(), VehicleInput::default())
                .unwrap();
            from_journal
                .tick(
                    &mut flight_eye_b,
                    WalkInput::default(),
                    VehicleInput::default(),
                )
                .unwrap();
        }
        assert_eq!(eye_a.to_array(), flight_eye_b.to_array());
        assert_eq!(
            scene.checkpoint(eye_a, 0.2, -0.12, 58.0).encode().unwrap(),
            from_journal
                .checkpoint(flight_eye_b, flight_yaw, flight_pitch, flight_fov)
                .encode()
                .unwrap()
        );
        assert_eq!(
            scene.tools.receipt().flight_kg,
            from_journal.tools.receipt().flight_kg
        );
        drop(reopened);
        fs::remove_dir_all(directory).unwrap();
    }
}
