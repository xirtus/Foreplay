// SPDX-License-Identifier: MPL-2.0
//! Play the surveyed Rainslot gate, diagonal root, and wet bridge with the
//! shared bike solver. Route station is an observer and a finish condition.

use std::{fs, path::Path};

use bevy_math::{Vec3, Vec3Swizzles};
use foreplay_physics::bmx::{BMX_DT, BMX_RADII, BmxInput, BmxRig, BmxSurface, BmxWorld};
use foreplay_sim::oxide_ride::OxideRide;

use super::{
    Route,
    camera::{self, FilmFrame, MountedFrame, View},
    rider::{self, Felt, RiderBody},
    world::World,
};

pub(super) const ROUTE: Route = Route::Ravine;
pub(super) const FILM_START: f32 = 32.;
pub(super) const FILM_END: f32 = 62.;
pub(super) const GATES: [(f32, &str); 3] = [
    (185., "Basalt pinch"),
    (231., "Diagonal root"),
    (260., "Damp timber"),
];

impl BmxWorld for World {
    fn surface(&self, x: f32, z: f32) -> BmxSurface {
        self.ride_surface(x, z)
    }

    fn height(&self, x: f32, z: f32) -> f32 {
        World::height(self, x, z)
    }

    fn clearance(&self, point: Vec3) -> f32 {
        World::clearance(self, point)
    }
}

pub(super) struct RideSession {
    pub world: World,
    pub(super) bike: BmxRig,
    pub(super) station: f32,
    pub(super) distance: f32,
    pub(super) gates: usize,
    pub(super) collisions: u32,
    pub(super) ticks: u32,
    camera_heave: f32,
    rider: RiderBody,
    oxide: Option<OxideRide>,
    oxide_fault: Option<String>,
}

impl RideSession {
    pub fn new() -> Self {
        let world = World::new(ROUTE);
        let (station, speed) = camera::motion(ROUTE, FILM_START);
        let start = world.sample(station);
        let bike = BmxRig::new(start.position, start.tangent, speed, &world);
        Self {
            world,
            bike,
            station,
            distance: 0.,
            gates: 0,
            collisions: 0,
            ticks: 0,
            camera_heave: 0.,
            rider: RiderBody::default(),
            oxide: None,
            oxide_fault: None,
        }
    }

    pub fn reset(&mut self) {
        let (station, speed) = camera::motion(ROUTE, FILM_START);
        let start = self.world.sample(station);
        self.bike = BmxRig::new(start.position, start.tangent, speed, &self.world);
        self.station = station;
        self.distance = 0.;
        self.gates = 0;
        self.collisions = 0;
        self.ticks = 0;
        self.camera_heave = 0.;
        self.rider = RiderBody::default();
        self.oxide_fault = self.oxide.as_mut().and_then(|oxide| {
            oxide
                .restart_at(ROUTE.slug(), self.bike.position, self.bike.forward())
                .err()
        });
    }

    pub fn enable_oxide(&mut self) -> Result<(), String> {
        if self.oxide.is_none() {
            self.oxide = Some(OxideRide::new(
                ROUTE.slug(),
                self.bike.position,
                self.bike.forward(),
            )?);
        }
        Ok(())
    }

    pub fn save_oxide(&self, path: &Path) -> Result<(), String> {
        let oxide = self.oxide.as_ref().ok_or("Oxide ride is inactive")?;
        if let Some(parent) = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            fs::create_dir_all(parent).map_err(|error| format!("{}: {error}", parent.display()))?;
        }
        let pending = path.with_extension(format!("pending-{}.json", std::process::id()));
        fs::write(&pending, oxide.checkpoint_json()?)
            .map_err(|error| format!("{}: {error}", pending.display()))?;
        fs::rename(&pending, path).map_err(|error| {
            let _ = fs::remove_file(&pending);
            format!("{}: {error}", path.display())
        })
    }

    pub fn load_oxide(&mut self, path: &Path) -> Result<(), String> {
        let json =
            fs::read_to_string(path).map_err(|error| format!("{}: {error}", path.display()))?;
        let mut oxide = OxideRide::from_checkpoint_json(&json)?;
        let (station, _) = camera::motion(ROUTE, FILM_START);
        let start = self.world.sample(station);
        oxide.restart_at(ROUTE.slug(), start.position, start.tangent)?;
        self.oxide = Some(oxide);
        self.reset();
        self.oxide_fault
            .as_ref()
            .map_or(Ok(()), |error| Err(error.clone()))
    }

    pub fn step(&mut self, mut input: BmxInput) {
        if self.finished() {
            return;
        }
        let sprinting = input.pedal > 0.60;
        if self
            .oxide
            .as_ref()
            .is_some_and(|oxide| sprinting && !oxide.can_sprint())
        {
            input.pedal = input.pedal.min(0.60);
        }
        let previous = self.bike.position;
        self.bike.step(input, &self.world);
        self.ticks += 1;
        if self.bike.impact > 0.2 {
            self.collisions += 1;
        }
        self.distance += previous.xz().distance(self.bike.position.xz());
        let (station, _, distance_from_line) = self
            .world
            .ride_station(self.bike.position.x, self.bike.position.z);
        if distance_from_line < 5.8 && (station - self.station).abs() < 5.0 {
            self.station = station;
        }
        if let Some((gate, _)) = GATES.get(self.gates) {
            let width = self.world.sample(*gate).width;
            if self.station >= *gate
                && self.station <= *gate + 1.1
                && distance_from_line < width * 0.50
            {
                self.gates += 1;
            }
        }
        let line = self.world.sample(self.station).position;
        let expected_hub_height = 0.5 * (BMX_RADII[0] + BMX_RADII[1]);
        let target_heave =
            ((self.bike.position.y - line.y - expected_hub_height) * 0.38).clamp(-0.12, 0.15);
        self.camera_heave += (target_heave - self.camera_heave) * (1. - (-11. * BMX_DT).exp());
        self.rider.step(&self.felt(input), BMX_DT);
        if let Some(oxide) = &mut self.oxide
            && self.oxide_fault.is_none()
            && let Err(error) =
                oxide.step(self.bike.position, self.bike.forward(), input.pedal > 0.60)
        {
            self.oxide_fault = Some(error);
        }
    }

    /// What the bike does under the rider now.
    fn felt(&self, input: BmxInput) -> Felt {
        let bike = &self.bike;
        let speed = bike.speed();
        let bump = [0, 1].map(|i| {
            (bike.wheels[i].travel - bike.frame.sag[i]) / bike.frame.travel[i]
        });
        Felt {
            velocity: bike.velocity,
            forward: bike.forward() * bike.pitch.cos() + Vec3::Y * bike.pitch.sin(),
            lean: bike.lean,
            wanted: rider::lean_for(
                input.steer * 0.68 / (1. + 0.018 * speed * speed),
                speed,
                bike.frame.wheelbase,
            ),
            steer: bike.steer,
            pedal: input.pedal,
            bump: 0.5 * (bump[0] + bump[1]),
            pump: input.pump,
            flying: bike.wheels.iter().all(|wheel| !wheel.contact),
        }
    }

    pub fn elapsed(&self) -> f32 {
        self.ticks as f32 * BMX_DT
    }

    pub fn progress(&self) -> f32 {
        let start = camera::station_at(ROUTE, FILM_START);
        let finish = camera::station_at(ROUTE, FILM_END);
        ((self.station - start) / (finish - start)).clamp(0., 1.)
    }

    pub fn finished(&self) -> bool {
        self.gates == GATES.len() && self.station >= camera::station_at(ROUTE, FILM_END)
    }

    pub fn summary(&self) -> String {
        let checkpoint = GATES
            .get(self.gates)
            .map_or("Timber runout", |(_, label)| *label);
        let [fork, rear] = self.bike.wheels.map(|wheel| wheel.travel * 1000.);
        let mut text = format!(
            "{:.1} s   {:.1} km/h   {}   Fork {:.0} / rear {:.0} mm",
            self.elapsed(),
            self.bike.speed() * 3.6,
            checkpoint,
            fork,
            rear
        );
        if let Some(oxide) = &self.oxide {
            text.push_str(&format!("   Oxide stamina {:.0}%", oxide.stamina()));
        }
        if let Some(error) = &self.oxide_fault {
            text.push_str(&format!("   Oxide stopped: {error}"));
        }
        text
    }

    pub(super) fn oxide_status(&self) -> Option<(u64, f32, Vec3)> {
        let oxide = self.oxide.as_ref()?;
        Some((oxide.ticks(), oxide.stamina(), oxide.position()))
    }

    pub fn frame(&self, view: View) -> FilmFrame {
        let [front, rear] = self.bike.wheels;
        let forward = self.bike.forward() * self.bike.pitch.cos() + Vec3::Y * self.bike.pitch.sin();
        let line = self.world.sample(self.station).position;
        let drift = Vec3::new(
            self.bike.position.x - line.x,
            self.camera_heave,
            self.bike.position.z - line.z,
        );
        let speed = self.bike.speed();
        let view = if view == View::Edit {
            View::Chase
        } else {
            view
        };
        FilmFrame {
            camera: camera::mounted_camera(
                &self.world,
                self.station,
                view,
                self.bike.forward(),
                self.bike.lean,
                speed,
                drift,
            ),
            view,
            station: self.station,
            speed,
            front: front.point,
            rear: rear.point,
            lean: self.bike.lean,
            steer: self.bike.steer,
            rider: self.rider.frame(),
            mounted: Some(MountedFrame {
                chassis: self.bike.position,
                forward,
                hubs: [front.center, rear.center],
                spin: [front.spin, rear.spin],
            }),
        }
    }
}
