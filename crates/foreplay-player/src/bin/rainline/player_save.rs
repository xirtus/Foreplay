// SPDX-License-Identifier: MPL-2.0
//! Rainline player progress in the native Foreplay save journal.

use std::f32::consts::FRAC_PI_2;
use std::io::{self, ErrorKind};
use std::path::Path;

use bevy_math::{Quat, Vec3};
use foreplay_gameplay::Vehicle;
use foreplay_platform::save_slot::SaveSlot;
use foreplay_terrain::contact_trail::ContactTrailCheckpoint;
use serde::{Deserialize, Serialize};

use super::contact_trail::drainage::DrainageCheckpoint;

const FORMAT: u32 = 1;
const SLOT_NAME: &str = "player";

pub(super) struct PlayerSave {
    slot: SaveSlot,
    revision: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SavePayload {
    version: u32,
    state: PlayerState,
}

#[derive(Serialize)]
struct SavePayloadRef<'a> {
    version: u32,
    state: &'a PlayerState,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct PlayerState {
    pub player_xyz_m: [f32; 3],
    pub view_yaw_rad: f32,
    pub view_pitch_rad: f32,
    pub view_fov_deg: f32,
    pub in_vehicle: bool,
    pub vehicle: VehicleState,
    #[serde(default)]
    pub rain_enabled: bool,
    #[serde(default)]
    pub weather_tick: u16,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "journal_trail"
    )]
    pub contact_trail: Option<ContactTrailCheckpoint>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "journal_trail"
    )]
    pub foot_trail: Option<ContactTrailCheckpoint>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub neptune: Option<DrainageCheckpoint>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seasons: Option<super::seasonal_play::SeasonSave>,
}

mod journal_trail {
    use foreplay_terrain::contact_trail::{ContactTrailCheckpoint, PackedContactTrailCheckpoint};
    use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error};
    use serde_json::Value;

    pub fn serialize<S: Serializer>(
        checkpoint: &Option<ContactTrailCheckpoint>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        checkpoint
            .as_ref()
            .map(ContactTrailCheckpoint::packed)
            .serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<ContactTrailCheckpoint>, D::Error> {
        let Some(trail) = Option::<Value>::deserialize(deserializer)? else {
            return Ok(None);
        };
        // Version one used a two-element row containing a key and channels.
        // The compact row has four elements. Read the typed config only after
        // selecting a shape so JSON number handling stays consistent.
        let expanded = trail
            .get("cells")
            .and_then(Value::as_array)
            .and_then(|cells| cells.first())
            .and_then(Value::as_array)
            .is_some_and(|row| row.len() == 2);
        let checkpoint = if expanded {
            serde_json::from_value::<ContactTrailCheckpoint>(trail)
        } else {
            serde_json::from_value::<PackedContactTrailCheckpoint>(trail)
                .map(PackedContactTrailCheckpoint::expand)
        };
        checkpoint.map(Some).map_err(D::Error::custom)
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct VehicleState {
    pub position_xyz_m: [f32; 3],
    pub rotation_xyzw: [f32; 4],
    linear_velocity_xyz_mps: [f32; 3],
    angular_velocity_xyz_rad_per_s: [f32; 3],
    gear: i8,
    rpm: f32,
    wheels: [WheelState; 4],
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct WheelState {
    hub_xyz_m: [f32; 3],
    omega_rad_s: f32,
    spin_rad: f32,
    steer_rad: f32,
    compression_m: f32,
    sink_m: f32,
}

impl PlayerSave {
    /// `directory` selects an independent slot for a separate game profile or replay.
    pub fn open(directory: Option<&Path>) -> io::Result<(Self, Option<PlayerState>)> {
        let slot = match directory {
            Some(directory) => SaveSlot::in_directory(directory, SLOT_NAME)?,
            None => SaveSlot::user("Rainline", SLOT_NAME)?,
        };
        let mut revision = 0;
        let state = if let Some(generation) = slot.candidates()?.into_iter().next() {
            revision = generation.revision;
            let saved: SavePayload = serde_json::from_slice(&generation.payload)
                .map_err(|error| io::Error::new(ErrorKind::InvalidData, error))?;
            if saved.version != FORMAT {
                return Err(invalid("unsupported Rainline player save version"));
            }
            saved.state.validate()?;
            Some(saved.state)
        } else {
            None
        };
        Ok((Self { slot, revision }, state))
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }

    pub fn save(&mut self, state: &PlayerState) -> io::Result<u64> {
        state.validate()?;
        let payload = serde_json::to_vec(&SavePayloadRef {
            version: FORMAT,
            state,
        })
        .map_err(io::Error::other)?;
        self.revision = self.slot.publish(self.revision, &payload)?;
        Ok(self.revision)
    }
}

impl PlayerState {
    fn validate(&self) -> io::Result<()> {
        if !Vec3::from_array(self.player_xyz_m).is_finite()
            || !self.view_yaw_rad.is_finite()
            || !(-FRAC_PI_2..=FRAC_PI_2).contains(&self.view_pitch_rad)
            || !(1.0..179.0).contains(&self.view_fov_deg)
            || self.weather_tick >= 120
        {
            return Err(invalid(
                "invalid Rainline saved player view or weather tick",
            ));
        }
        self.vehicle.validate()
    }
}

impl VehicleState {
    pub fn capture(car: &Vehicle) -> Self {
        Self {
            position_xyz_m: car.pos.to_array(),
            rotation_xyzw: car.rot.to_array(),
            linear_velocity_xyz_mps: car.vel.to_array(),
            angular_velocity_xyz_rad_per_s: car.ang.to_array(),
            // Finish an in-flight shift on resume, using the gear whose steady
            // wheel speed best matches the saved engine speed.
            gear: if car.gear == 0 {
                let wheel_rpm = car.forward_speed().max(0.0) * 60.0
                    / (car.spec.wheel_radius_m * std::f32::consts::TAU);
                let mut nearest = 0;
                let mut nearest_error = f32::INFINITY;
                for (index, ratio) in car.spec.gear_ratios.iter().enumerate() {
                    let error = (wheel_rpm * ratio * car.spec.final_drive() - car.rpm).abs();
                    if error < nearest_error {
                        nearest = index;
                        nearest_error = error;
                    }
                }
                (nearest + 1) as i8
            } else {
                car.gear
            },
            rpm: car.rpm,
            wheels: car.wheels.map(|wheel| WheelState {
                hub_xyz_m: wheel.hub.to_array(),
                omega_rad_s: wheel.omega,
                spin_rad: wheel.spin,
                steer_rad: wheel.steer,
                compression_m: wheel.compression,
                sink_m: wheel.sink,
            }),
        }
    }

    /// Restores motion into a newly mounted car using its authored rig.
    pub fn restore(&self, car: &mut Vehicle) -> io::Result<()> {
        self.validate()?;
        car.pos = Vec3::from_array(self.position_xyz_m);
        car.rot = Quat::from_array(self.rotation_xyzw).normalize();
        car.vel = Vec3::from_array(self.linear_velocity_xyz_mps);
        car.ang = Vec3::from_array(self.angular_velocity_xyz_rad_per_s);
        car.gear = self.gear;
        car.rpm = self.rpm;
        for (wheel, saved) in car.wheels.iter_mut().zip(&self.wheels) {
            wheel.hub = Vec3::from_array(saved.hub_xyz_m);
            wheel.omega = saved.omega_rad_s;
            wheel.spin = saved.spin_rad;
            wheel.steer = saved.steer_rad;
            wheel.compression = saved.compression_m;
            wheel.sink = saved.sink_m;
        }
        Ok(())
    }

    fn validate(&self) -> io::Result<()> {
        let rotation = Quat::from_array(self.rotation_xyzw);
        if !(0.998..=1.002).contains(&rotation.length_squared())
            || !Vec3::from_array(self.position_xyz_m).is_finite()
            || !Vec3::from_array(self.linear_velocity_xyz_mps).is_finite()
            || !Vec3::from_array(self.angular_velocity_xyz_rad_per_s).is_finite()
            || !matches!(self.gear, -1 | 1..=6)
            || !self.rpm.is_finite()
            || self.rpm < 0.0
            || !self.wheels.iter().all(WheelState::is_valid)
        {
            return Err(invalid("invalid Rainline saved 601 motion"));
        }
        Ok(())
    }
}

impl WheelState {
    fn is_valid(&self) -> bool {
        Vec3::from_array(self.hub_xyz_m).is_finite()
            && [
                self.omega_rad_s,
                self.spin_rad,
                self.steer_rad,
                self.compression_m,
                self.sink_m,
            ]
            .into_iter()
            .all(f32::is_finite)
            && self.sink_m >= 0.0
    }
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, message)
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use bevy_math::Vec2;
    use foreplay_gameplay::{Surface, VehicleArchetype, WaterSample, WorldQuery};
    use foreplay_terrain::contact_trail::{
        ContactKind, ContactStamp, ContactTrail, ContactTrailConfig, PackedContactTrailCheckpoint,
        TrailMaterial, TrailRain,
    };

    use super::*;

    struct Ground;

    impl WorldQuery for Ground {
        fn height(&self, _: f32, _: f32) -> f32 {
            0.0
        }

        fn blocked(&self, _: Vec3, _: f32) -> bool {
            false
        }

        fn push_out(&self, _: Vec3, _: f32) -> Vec2 {
            Vec2::ZERO
        }

        fn surface(&self, _: f32, _: f32) -> Surface {
            Surface::Dirt
        }

        fn water(&self, _: f32, _: f32, _: f32) -> Option<WaterSample> {
            None
        }
    }

    fn car() -> Vehicle {
        Vehicle::new(VehicleArchetype::ApexGT, Vec3::ZERO, 0.0, &Ground)
    }

    #[derive(Debug)]
    struct Directory(PathBuf);

    impl Directory {
        fn new() -> Self {
            static SEQUENCE: AtomicU64 = AtomicU64::new(0);
            loop {
                let id = SEQUENCE.fetch_add(1, Ordering::Relaxed);
                let path = std::env::temp_dir()
                    .join(format!("rainline-player-test-{}-{id}", std::process::id()));
                match fs::create_dir(&path) {
                    Ok(()) => return Self(path),
                    Err(error) if error.kind() == ErrorKind::AlreadyExists => continue,
                    Err(error) => panic!("create test save directory: {error}"),
                }
            }
        }
    }

    impl Drop for Directory {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn state(car: &Vehicle) -> PlayerState {
        PlayerState {
            player_xyz_m: [6.25, 4.5, 7.125],
            view_yaw_rad: 0.5,
            view_pitch_rad: -0.2,
            view_fov_deg: 51.0,
            in_vehicle: true,
            vehicle: VehicleState::capture(car),
            rain_enabled: true,
            weather_tick: 18,
            contact_trail: None,
            foot_trail: None,
            neptune: None,
            seasons: None,
        }
    }

    #[test]
    fn player_save_reopens_wet_track_and_601_motion() {
        let directory = Directory::new();
        let (mut slot, empty) = PlayerSave::open(Some(&directory.0)).unwrap();
        assert!(empty.is_none());
        let (mut stale, _) = PlayerSave::open(Some(&directory.0)).unwrap();

        let mut terrain = ContactTrail::new(ContactTrailConfig::default()).unwrap();
        terrain
            .apply_stamp(ContactStamp {
                support_id: 601,
                kind: ContactKind::Tire,
                material: TrailMaterial::Mud,
                start_xz_m: [7.0, 16.0],
                end_xz_m: [8.0, 17.0],
                direction_xz: [1.0, 1.0],
                half_length_m: 0.14,
                half_width_m: 0.12,
                load_n: 5_400.0,
                slip_work_j: 125.0,
                wetness: 0.65,
            })
            .unwrap();
        let rain = terrain
            .step_water(
                601,
                TrailRain {
                    rainfall_m: 0.012,
                    infiltration_m: 0.001,
                    evaporation_m: 0.0,
                },
            )
            .unwrap();
        assert!(rain.stored_m3 > 0.0);
        let checkpoint = terrain.checkpoint();
        let mut foot = ContactTrail::new(ContactTrailConfig {
            cell_size_m: 0.0125,
            max_cells: 20_000,
        })
        .unwrap();
        for (id, kind, material, z) in [
            (1201, ContactKind::Boot, TrailMaterial::Snow, 2.0),
            (1202, ContactKind::Boot, TrailMaterial::Sand, 4.0),
            (1203, ContactKind::Slide, TrailMaterial::Mud, 6.0),
        ] {
            foot.apply_stamp(ContactStamp {
                support_id: id,
                kind,
                material,
                start_xz_m: [0.0, z],
                end_xz_m: [if kind == ContactKind::Slide { 0.6 } else { 0.0 }, z],
                direction_xz: [1.0, 0.0],
                half_length_m: 0.14,
                half_width_m: 0.08,
                load_n: 850.0,
                slip_work_j: if kind == ContactKind::Slide {
                    60.0
                } else {
                    0.0
                },
                wetness: 0.3,
            })
            .unwrap();
        }
        let foot_checkpoint = foot.checkpoint();
        let packed_len = serde_json::to_vec(&foot_checkpoint.packed()).unwrap().len();
        let canonical_len = serde_json::to_vec(&foot_checkpoint).unwrap().len();
        assert!(packed_len * 2 < canonical_len);

        let mut driven = car();
        driven.pos = Vec3::new(12.25, 5.0, 26.125);
        driven.rot = Quat::from_rotation_y(0.7);
        driven.vel = Vec3::new(-0.5, 0.0, -0.875);
        driven.ang.y = 0.25;
        driven.gear = -1;
        driven.wheels[0].compression = 0.032;
        driven.wheels[2].spin = 0.61;
        driven.wheels[3].omega = -1.15;
        let mut player = state(&driven);
        player.contact_trail = Some(checkpoint.clone());
        player.foot_trail = Some(foot_checkpoint.clone());
        assert_eq!(slot.save(&player).unwrap(), 1);
        assert_eq!(
            stale.save(&player).unwrap_err().kind(),
            ErrorKind::AlreadyExists
        );
        drop(slot);

        let (slot, player) = PlayerSave::open(Some(&directory.0)).unwrap();
        let player = player.unwrap();
        assert_eq!(slot.revision(), 1);
        assert!(player.in_vehicle && player.rain_enabled);
        assert_eq!(player.weather_tick, 18);
        let restored = ContactTrail::restore(player.contact_trail.unwrap()).unwrap();
        assert_eq!(restored.checkpoint(), checkpoint);
        assert_eq!(player.foot_trail.unwrap(), foot_checkpoint);
        let mut resumed = car();
        player.vehicle.restore(&mut resumed).unwrap();
        assert_eq!(resumed.pos, driven.pos);
        assert_eq!(resumed.vel, driven.vel);
        assert_eq!(resumed.ang, driven.ang);
        assert_eq!(resumed.gear, -1);
        assert_eq!(resumed.wheels[0].compression, driven.wheels[0].compression);
        assert_eq!(resumed.wheels[2].spin, driven.wheels[2].spin);
        assert_eq!(resumed.wheels[3].omega, driven.wheels[3].omega);
    }

    #[test]
    fn player_save_accepts_pre_trail_payload_and_rejects_invalid_updates() {
        let directory = Directory::new();
        let (slot, _) = PlayerSave::open(Some(&directory.0)).unwrap();
        let mut payload = serde_json::to_value(SavePayloadRef {
            version: FORMAT,
            state: &state(&car()),
        })
        .unwrap();
        let fields = payload["state"].as_object_mut().unwrap();
        fields.remove("rain_enabled");
        fields.remove("weather_tick");
        slot.slot
            .publish(0, &serde_json::to_vec(&payload).unwrap())
            .unwrap();

        let (mut slot, player) = PlayerSave::open(Some(&directory.0)).unwrap();
        let mut player = player.unwrap();
        assert!(
            player.contact_trail.is_none()
                && player.foot_trail.is_none()
                && player.neptune.is_none()
                && player.seasons.is_none()
        );
        assert!(!player.rain_enabled);
        assert_eq!(player.weather_tick, 0);
        player.vehicle.rotation_xyzw = [0.0; 4];
        assert_eq!(
            slot.save(&player).unwrap_err().kind(),
            ErrorKind::InvalidData
        );
        assert_eq!(slot.revision(), 1);
        assert_eq!(
            PlayerSave::open(Some(&directory.0)).unwrap().0.revision(),
            1
        );
    }

    #[test]
    fn player_save_reads_existing_601_checkpoint_with_expanded_rows() {
        let directory = Directory::new();
        let (slot, _) = PlayerSave::open(Some(&directory.0)).unwrap();
        let old = dense_checkpoint(2, 0.035, 601, -1_792);
        let mut payload = serde_json::to_value(SavePayloadRef {
            version: FORMAT,
            state: &state(&car()),
        })
        .unwrap();
        payload["state"]["contact_trail"] = serde_json::to_value(&old).unwrap();
        slot.slot
            .publish(0, &serde_json::to_vec(&payload).unwrap())
            .unwrap();
        let (_, saved) = PlayerSave::open(Some(&directory.0)).unwrap();
        assert_eq!(saved.unwrap().contact_trail.unwrap(), old);
    }

    #[test]
    fn player_save_fits_full_vehicle_and_foot_fields_with_winter_neptune() {
        use crate::rainline::{contact_trail::drive::MAX_FOOT_CELLS, foot_surface::FOOT_CELL_M};
        use foreplay_platform::save_slot::MAX_PAYLOAD;

        let directory = Directory::new();
        let (mut slot, _) = PlayerSave::open(Some(&directory.0)).unwrap();
        let mut player = state(&car());
        let tire = dense_checkpoint(25_000, 0.035, 601, -1_792);
        let foot = dense_checkpoint(MAX_FOOT_CELLS, FOOT_CELL_M, 1601, -4_992);
        player.contact_trail = Some(tire.clone());
        player.foot_trail = Some(foot.clone());
        player.seasons = Some(crate::rainline::seasonal_play::storage_budget_fixture());

        // Four 42×42 receiver grids, with long finite f32 encodings in each
        // of the depth, X/Z flux and foam arrays.
        let wide = 1.234_567_9e-38_f32;
        let grid = serde_json::json!({
            "queue": {"volume_m3": 100.0, "inlet_head_y_m": -99.12345},
            "depth": vec![wide; 42 * 42],
            "flux_x": vec![-wide; 42 * 42],
            "flux_z": vec![-wide; 42 * 42],
            "foam": vec![wide; 42 * 42],
            "ice_water_equivalent_m": vec![wide; 42 * 42],
        });
        player.neptune = Some(
            serde_json::from_value(serde_json::json!({
                "pools": vec![grid; 4],
                "diffuse_runoff_m3": 10.125,
                "displaced_since_step_m3": 1.125,
                "accepted_to_date_m3": 25.125,
                "snow_melted_m": 0.001,
                "ice_front_m": 0.19,
            }))
            .unwrap(),
        );

        slot.save(&player).unwrap();
        let bytes = slot.slot.candidates().unwrap()[0].payload.len();
        assert!(bytes < MAX_PAYLOAD - 24 * 1024, "{bytes}");
        eprintln!("Full Rainline player save uses {bytes} of {MAX_PAYLOAD} bytes");
        let (_, saved) = PlayerSave::open(Some(&directory.0)).unwrap();
        let saved = saved.unwrap();
        assert_eq!(saved.contact_trail, Some(tire));
        assert_eq!(saved.foot_trail, Some(foot));
        assert_eq!(saved.neptune, player.neptune);
        assert_eq!(saved.seasons, player.seasons);
    }

    fn dense_checkpoint(
        count: usize,
        pitch: f32,
        support_id: u64,
        origin: i32,
    ) -> ContactTrailCheckpoint {
        // Walk tile coordinates and then local addresses in their canonical
        // order. Negative scene coordinates exercise the extra sign byte.
        let cells: Vec<_> = (0..count)
            .map(|i| {
                let tile = i / (32 * 32);
                let local = i % (32 * 32);
                let x = origin + ((tile / 12) * 32 + (local / 32)) as i32;
                let z = origin + ((tile % 12) * 32 + (local % 32)) as i32;
                (
                    support_id,
                    [x, z],
                    [2_000, 650, 65_535, 65_535, 65_535],
                    135_000_000_000_u64,
                )
            })
            .collect();
        let packed: PackedContactTrailCheckpoint = serde_json::from_value(serde_json::json!({
            "version": 1,
            "config": {"cell_size_m": pitch, "max_cells": count},
            "cells": cells,
        }))
        .unwrap();
        let checkpoint = packed.expand();
        assert_eq!(
            ContactTrail::restore(checkpoint.clone())
                .unwrap()
                .cell_count(),
            count
        );
        checkpoint
    }
}
