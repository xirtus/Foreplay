use crate::kotor_street::{ENCOUNTER_STATION, KotorStreet, POCKET_STATION, SECOND_POCKET_STATION};
use crate::play::drive::Garage;
use bevy_math::Vec3;
use foreplay_gameplay::{Vehicle, VehicleInput};

use super::{ONCOMING, PLAYER, VAN};

const PASS_OFFSET: f32 = 0.47;
const HOLD_STATION: f32 = ENCOUNTER_STATION + 5.8;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Hold {
    #[default]
    Approach,
    Waiting,
    Passing,
    Clear,
}

#[derive(Debug, Default)]
pub(super) struct Encounter {
    pub phase: Hold,
    pub refuge: f32,
}

impl Encounter {
    pub fn instruction(&self) -> &'static str {
        match self.phase {
            Hold::Approach => "Blind bend ahead",
            Hold::Waiting if self.refuge == SECOND_POCKET_STATION => {
                "Driveway occupied · use the next recess behind you"
            }
            Hold::Waiting => "Oncoming car waiting · reverse into the uphill driveway",
            Hold::Passing => "Stay in the driveway until the other car clears",
            Hold::Clear => "Lane clear",
        }
    }

    pub fn update(&mut self, street: &KotorStreet, garage: &mut Garage) {
        let guest = &garage.cars[ONCOMING];
        let player = &garage.cars[PLAYER];
        let van = &garage.cars[VAN];
        let (host_s, _) = street.locate(player.pos.x, player.pos.z);
        let (guest_s, _) = street.locate(guest.pos.x, guest.pos.z);
        let (van_s, van_off) = street.locate(van.pos.x, van.pos.z);
        self.refuge = if (van_s - POCKET_STATION).abs() < 4.5 && van_off < -1.45 {
            SECOND_POCKET_STATION
        } else {
            POCKET_STATION
        };
        let separated = player_bay_clear(street, player, guest);
        let in_refuge = (host_s - self.refuge).abs() < 4.4 && separated;
        let cleared = guest_s < self.refuge - 6.8;
        if guest_s < host_s - 6.2 && self.phase == Hold::Passing || cleared {
            self.phase = Hold::Clear;
        } else if self.phase == Hold::Approach && guest_s <= HOLD_STATION + 1.4 {
            self.phase = Hold::Waiting;
        } else if self.phase == Hold::Waiting && in_refuge {
            self.phase = Hold::Passing;
        }

        let input = match self.phase {
            Hold::Approach => {
                let target = street.point((guest_s - 4.0).max(HOLD_STATION), PASS_OFFSET);
                let speed = ((guest_s - HOLD_STATION) * 0.6).clamp(0.2, 2.4);
                steer_to(guest, target, speed, false)
            }
            Hold::Waiting => stop(guest),
            Hold::Passing if !separated && (guest_s - host_s).abs() < 6.6 => stop(guest),
            Hold::Passing | Hold::Clear => {
                let speed = ((guest_s - (self.refuge - 12.0)) * 0.6).clamp(0.0, 1.4);
                steer_to(
                    guest,
                    street.point(guest_s - 5.0, PASS_OFFSET),
                    speed,
                    false,
                )
            }
        };
        garage.autopilot.insert(ONCOMING, input);
    }
}

/// Use the player car's corner sweep and the opposing fitted width to
/// release the shared lane only when there is a physical gap.
fn player_bay_clear(street: &KotorStreet, player: &Vehicle, other: &Vehicle) -> bool {
    let half = player.spec.half_extents;
    let edge = [-1.0, 1.0]
        .into_iter()
        .flat_map(|x| {
            [-1.0, 1.0].map(move |z| {
                let p = player.pos + player.rot * Vec3::new(x * (half[0] + 0.08), 0.0, z * half[2]);
                street.locate(p.x, p.z).1
            })
        })
        .fold(f32::NEG_INFINITY, f32::max);
    edge + other.spec.half_extents[0] + 0.18 <= PASS_OFFSET
}

pub(super) fn stop(car: &Vehicle) -> VehicleInput {
    if car.forward_speed() > 0.82 {
        VehicleInput {
            brake: 0.66,
            ..Default::default()
        }
    } else {
        VehicleInput {
            handbrake: true,
            ..Default::default()
        }
    }
}

pub(super) fn steer_to(car: &Vehicle, target: Vec3, speed: f32, reverse: bool) -> VehicleInput {
    if speed < 0.15 {
        return stop(car);
    }
    let delta = target - car.pos;
    let x = delta.dot(car.rot * Vec3::X);
    let forward = delta.dot(car.forward());
    let steer =
        (-x.atan2((forward * if reverse { -1.0 } else { 1.0 }).max(0.20)) * 1.9).clamp(-1.0, 1.0);
    let current = car.forward_speed();
    if reverse {
        let brake = ((speed + current) * 0.4).clamp(0.0, 0.5);
        VehicleInput {
            brake,
            steer,
            ..Default::default()
        }
    } else if current > speed + 0.4 && current > 0.85 {
        VehicleInput {
            brake: ((current - speed) * 0.45).min(0.6),
            steer,
            ..Default::default()
        }
    } else {
        let throttle = ((speed - current) * 0.35 + 0.035).clamp(0.0, 0.48);
        VehicleInput {
            throttle,
            steer,
            ..Default::default()
        }
    }
}
