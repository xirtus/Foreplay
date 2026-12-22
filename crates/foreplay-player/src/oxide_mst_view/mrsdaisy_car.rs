// SPDX-License-Identifier: MPL-2.0

use super::{
    MstMapId, OxideCollisionWorld, PlacedStructure, avatar, mrsdaisy_road,
    road_climate::RoadClimate, water,
};
use bevy_math::{Quat, Vec2, Vec3};
use foreplay_audio::modal_graph::{
    AudioMaterialSurface, CausalScrapeContact, CausalScrapeMaterial,
};
use foreplay_core::causal_field::{
    FieldCellCoord, ResponseCardId, ResponseEnv, ResponsePalette, WorldField, WorldFieldCell32,
};
use foreplay_gameplay::drift::{DriftFrame, DriftJudge, DriftSample};
use foreplay_gameplay::surface::{CausalFootprintSampling, SurfaceSound, surface_cell_coord};
use foreplay_gameplay::vehicle::VehicleDebris;
use foreplay_gameplay::vehicle::damage::{Attach, Damage, Debris, Dent, GlassState, PartKind};
use foreplay_gameplay::vehicle::spec::VehicleSpec;
use foreplay_gameplay::{
    SIM_DT, Surface, Vehicle, VehicleArchetype, VehicleEvent, VehicleInput, WaterSample, WorldQuery,
};
use foreplay_player::oxide_mst::contact_feedback::TireContactFrame;
use oxide_mst::ids::PlayerId;
use serde::{Deserialize, Serialize};

use super::watershed::{BankFooting, Watershed};

mod model;
mod response_pages;
pub(super) use model::Art;
use response_pages::{ActorResponsePages, RESIDENT_SLOTS};

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub(super) struct Controls {
    pub(super) gas: bool,
    pub(super) brake: bool,
    pub(super) left: bool,
    pub(super) right: bool,
    pub(super) handbrake: bool,
    pub(super) low: bool,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub(super) enum Command {
    Seat,
    Reset,
    DriftTune,
    Assist,
}

fn spec(drift: bool) -> VehicleSpec {
    VehicleSpec {
        mass_kg: 850.0,
        half_extents: [0.75, 0.37, 1.73],
        cabin_height_m: 0.57,
        wheel_radius_m: 0.282,
        wheel_width_m: 0.176,
        wheelbase_half_z: 1.010,
        track_half_x: 0.632,
        suspension_rest_m: 0.23,
        suspension_travel_m: 0.19,
        suspension_stiffness: 23_000.0,
        suspension_damping: 2700.0,
        peak_drive_force_n: if drift { 7300.0 } else { 5400.0 },
        brake_force_n: 6900.0,
        tire_grip: 0.95,
        drift_grip_scale: 0.22,
        front_drive_bias: if drift { 0.0 } else { 1.0 },
        top_speed_mps: 39.0,
        ram_resistance: 0.62,
        paint: [0.69, 0.57, 0.40, 1.0],
        stripe: None,
        rear_wing: false,
        ..VehicleArchetype::ApexGT.spec()
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub(super) enum Assembly {
    FrontAxle,
    RearAxle,
    Suspension(u8),
    Halfshaft(u8),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(super) struct Loose {
    pub(super) id: u8,
    pub(super) assembly: Option<Assembly>,
    pub(super) position: [f32; 3],
    pub(super) rotation: [f32; 4],
    pub(super) center: [f32; 3],
    pub(super) zones: [f32; 8],
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(super) struct View {
    pub(super) epoch: u32,
    pub(super) tick: u64,
    pub(super) position: [f32; 3],
    pub(super) rotation: [f32; 4],
    pub(super) velocity: [f32; 3],
    pub(super) driver: Option<PlayerId>,
    pub(super) wheels: [([f32; 3], f32, f32, bool); 4],
    pub(super) zones: [f32; 8],
    pub(super) dents: Vec<([f32; 3], [f32; 3], f32, f32)>,
    pub(super) detached: u16,
    pub(super) glass: [u8; 4],
    pub(super) hinges: [f32; 6],
    pub(super) drops: Vec<Loose>,
    pub(super) impact: u32,
    pub(super) crash: Option<([f32; 3], [f32; 3], f32, u64)>,
    pub(super) speed_mps: f32,
    pub(super) gear: i8,
    pub(super) pending_score: u32,
    pub(super) banked_score: u32,
    pub(super) best_score: u32,
    pub(super) angle_deg: f32,
    pub(super) drift_tune: bool,
    pub(super) low_range: bool,
    #[serde(default)]
    pub(super) assisted: bool,
    #[serde(default = "healthy_engine")]
    engine_health: f32,
}

fn healthy_engine() -> f32 {
    1000.0
}

impl View {
    pub(super) fn presentation(&self, previous: Option<&Self>, dt: f32) -> Self {
        let mut out = self.clone();
        let Some(prev) = previous.filter(|old| old.epoch == self.epoch && old.tick <= self.tick)
        else {
            return out;
        };
        let point = Vec3::from_array(self.position);
        if point.distance_squared(prev.position.into()) > 36. {
            return out;
        }
        let blend = 1.0 - (-25.0 * dt).exp();
        let pos = |a: [f32; 3], b: [f32; 3]| Vec3::from_array(a).lerp(b.into(), blend).to_array();
        let rot = |a: [f32; 4], b: [f32; 4]| {
            Quat::from_array(a)
                .slerp(Quat::from_array(b), blend)
                .to_array()
        };
        out.position = pos(prev.position, self.position);
        out.rotation = rot(prev.rotation, self.rotation);
        for (wake, old) in out.wheels.iter_mut().zip(prev.wheels) {
            if wake.3 && old.3 {
                wake.0 = pos(old.0, wake.0);
                wake.1 = old.1 + (wake.1 - old.1) * blend;
                let spin_delta = (wake.2 - old.2 + std::f32::consts::PI)
                    .rem_euclid(std::f32::consts::TAU)
                    - std::f32::consts::PI;
                wake.2 = old.2 + spin_delta * blend;
            }
        }
        for body in &mut out.drops {
            if let Some(old) = prev
                .drops
                .iter()
                .find(|d| d.id == body.id && d.assembly == body.assembly)
            {
                body.position = pos(old.position, body.position);
                body.rotation = rot(old.rotation, body.rotation);
            }
        }
        out
    }

    fn damage(&self) -> Damage {
        let front_peak = self.zones[0].max(self.zones[1]).max(self.zones[2]);
        Damage {
            zones: self.zones,
            dents: self
                .dents
                .iter()
                .map(|&(at, dir, depth, radius)| Dent {
                    at: at.into(),
                    dir: dir.into(),
                    depth,
                    radius,
                })
                .collect(),
            parts: std::array::from_fn(|i| {
                if self.detached & (1 << i) != 0 {
                    Attach::Detached
                } else {
                    Attach::Intact
                }
            }),
            glass: self.glass.map(|s| match s {
                1 => GlassState::Cracked,
                2 => GlassState::Shattered,
                _ => GlassState::Intact,
            }),
            impacts: self.impact,
            front_peak,
            engine_smoke: front_peak > 0.65,
            engine_fire: front_peak > 0.8,
            revision: self.impact.saturating_add(1),
            ..Default::default()
        }
    }

    pub(super) fn camera(
        &self,
        cockpit: bool,
        collider: &OxideCollisionWorld,
    ) -> (Vec3, Vec3, f32) {
        let p = Vec3::from_array(self.position);
        let rot = Quat::from_array(self.rotation);
        let f = (rot * Vec3::Z).with_y(0.0).normalize_or(Vec3::Z);
        if cockpit {
            let eye = p + rot * Vec3::new(0.31, 0.68, 0.12);
            return (eye, eye + f * 6.0, 72.0);
        }
        let focus = p + f + Vec3::Y * 0.65;
        let offset = -f * (6.5 + self.speed_mps * 0.035) + Vec3::Y * 2.6;
        let dir = offset.normalize();
        let dist = collider.camera_clip_dist(focus, dir, offset.length());
        (
            focus + dir * dist,
            focus,
            62.0 + self.speed_mps.min(30.0) * 0.24,
        )
    }
}

const TIMEOUT: f32 = 0.35;
const BANK_WETTING_PERIOD_TICKS: u64 = 4;

#[derive(Debug)]
pub(super) struct Garage {
    car: Vehicle,
    pub(super) driver: Option<PlayerId>,
    controls: Controls,
    input_age: f32,
    field: WorldField,
    response_pages: Option<ActorResponsePages>,
    road_climate: Option<RoadClimate>,
    bank_wetting: Option<water::WaterfallWetting>,
    bank_film: Option<water::BankFilmTile>,
    watershed: Option<Watershed>,
    watershed_weather: Option<ResponseEnv>,
    palette: ResponsePalette,
    remainder: f32,
    tick: u64,
    epoch: u32,
    judge: DriftJudge,
    score: DriftFrame,
    best: u32,
    drift: bool,
    low: bool,
    assisted: bool,
    handbrake_held: bool,
    handbrake_release: Option<u64>,
    assemblies: Vec<(Assembly, Debris, [f32; 8], Vec3)>,
    release_zones: [Option<[f32; 8]>; 10],
    crash: Option<([f32; 3], [f32; 3], f32, u64)>,
}

impl Garage {
    pub(super) const FIELD_CELL_SIZE_M: f32 = 0.8;

    pub(super) fn bank_film(&self) -> Option<&water::BankFilmTile> {
        self.bank_film.as_ref()
    }

    pub(super) fn set_watershed_weather(&mut self, weather: Option<ResponseEnv>) {
        self.watershed_weather = weather;
    }

    pub(super) fn bank_footing(&self) -> Option<BankFooting<'_>> {
        self.watershed_weather.as_ref()?;
        Some(BankFooting {
            wetting: self.bank_wetting.as_ref()?,
            field: &self.field,
            palette: &self.palette,
        })
    }

    #[cfg(test)]
    pub(super) fn bank_field_digest(&self) -> u64 {
        self.field.digest_fnv1a()
    }

    #[cfg(test)]
    pub(super) fn bank_wetting_volume_m3(&self) -> f64 {
        self.bank_wetting.as_ref().map_or(0.0, |_| {
            let area_m2 = f64::from(self.field.cell_size_m).powi(2);
            self.field
                .chunks
                .values()
                .flat_map(|chunk| &chunk.cells)
                .map(|cell| f64::from(cell.water_depth_m()) * area_m2)
                .sum()
        })
    }

    pub(super) fn tire_contact_frame(&self) -> TireContactFrame {
        TireContactFrame::new(self.tick, self.tire_scrapes())
    }

    fn tire_scrapes(&self) -> [Option<CausalScrapeContact>; 4] {
        std::array::from_fn(|index| {
            let contact = self.car.wheel_contact_telemetry()[index]?;
            let response = self.car.wheels[index].causal_response?;
            let slip_speed_mps = contact.tread_slip_velocity_mps.length();
            if contact.slip_work_j <= 0.0 || !contact.slip_work_j.is_finite() {
                return None;
            }
            let surface = match response.acoustics.sound {
                SurfaceSound::Water => AudioMaterialSurface::WaterSplash,
                SurfaceSound::Mud => AudioMaterialSurface::WetAsphalt,
                _ => ResponseCardId::from_u16(response.card_id).map_or(
                    AudioMaterialSurface::Stone,
                    AudioMaterialSurface::from_response_card_id,
                ),
            };
            Some(CausalScrapeContact {
                material: CausalScrapeMaterial {
                    surface,
                    card_id: response.card_id,
                    reference_f0_hz: 280.0 * response.acoustics.f0_scale,
                    compaction: response.compaction,
                    temperature_c: response.temperature_c,
                    liquid_fraction: response.liquid_fraction,
                    wetness: response.surface.moisture,
                    q_damp: response.acoustics.q_damp,
                    looseness: response.surface.loose,
                    crunch_grain_rate: response.acoustics.crunch_rate,
                    roughness: response.surface.roughness,
                },
                slip_speed_mps,
                gain: 0.14 * (1.0 - (-contact.slip_work_j / 16.0).exp()).sqrt(),
            })
        })
    }

    #[cfg(test)]
    pub(super) fn causal_footprint_sampling(&self) -> CausalFootprintSampling {
        self.car.causal_footprint_sampling()
    }

    #[cfg(test)]
    pub(super) fn stage_impact(
        &mut self,
        collision: &OxideCollisionWorld,
        at: Vec3,
        yaw: f32,
        speed: f32,
    ) {
        let driver = self.driver;
        let epoch = self.epoch.wrapping_add(1);
        let tick = self.tick;
        let world = World::new(collision, &[], at.y);
        let mut car = Self::build(at, yaw, false, &world);
        let parked = VehicleInput::default();
        for _ in 0..42 {
            car.step_120hz(&parked, &world);
        }
        car.occupied = driver.is_some();
        car.vel = car.forward() * speed;
        *self = Self::from_car(car);
        self.driver = driver;
        self.epoch = epoch;
        self.tick = tick;
        self.input_age = 0.0;
    }

    pub(super) fn new(collision: &OxideCollisionWorld) -> Option<Self> {
        let (pos, yaw) = mrsdaisy_road::garage_spawn(collision)?;
        Some(Self::from_car(Self::build(
            pos,
            yaw,
            false,
            &World::new(collision, &[], pos.y),
        )))
    }

    fn from_car(car: Vehicle) -> Self {
        Self {
            car,
            driver: None,
            controls: Controls::default(),
            input_age: TIMEOUT,
            field: WorldField::new(Self::FIELD_CELL_SIZE_M),
            response_pages: None,
            road_climate: None,
            bank_wetting: None,
            bank_film: None,
            watershed: None,
            watershed_weather: None,
            palette: ResponsePalette::curated_default(),
            remainder: 0.,
            tick: 0,
            epoch: 0,
            judge: DriftJudge::default(),
            score: DriftFrame::default(),
            best: 0,
            drift: false,
            low: false,
            assisted: false,
            handbrake_held: false,
            handbrake_release: None,
            assemblies: Vec::new(),
            release_zones: [None; 10],
            crash: None,
        }
    }

    fn build(pos: Vec3, yaw: f32, drift: bool, world: &World<'_>) -> Vehicle {
        let parameters = spec(drift);
        let mut car = Vehicle::with_spec(VehicleArchetype::ApexGT, parameters, pos, yaw, world);
        if let Some(model) = model::saloon() {
            car.set_part_boxes(model.part_boxes(&parameters));
            car.set_panel_pivots(model.panel_pivots());
        }
        car
    }

    pub(super) fn restore(
        &mut self,
        saved: View,
        collision: &OxideCollisionWorld,
        pieces: &[PlacedStructure],
    ) {
        let p = Vec3::from_array(saved.position);
        let rotation = Quat::from_array(saved.rotation);
        if !p.is_finite()
            || p.abs().max_element() > 1024.
            || !rotation.is_finite()
            || rotation.length_squared() < 0.001
        {
            return;
        }
        let facing = rotation * Vec3::Z;
        let world = World::new(collision, pieces, p.y);
        let mut car = Self::build(p, facing.x.atan2(facing.z), saved.drift_tune, &world);
        car.pos = p;
        car.rot = rotation.normalize();
        car.damage = saved.damage();
        car.engine_health = saved.engine_health.clamp(0., 1000.);
        car.wrecked = car.engine_health == 0.0;
        car.gear = saved.gear.clamp(-1, 6);
        for (wheel, &(hub, steer, spin, attached)) in car.wheels.iter_mut().zip(&saved.wheels) {
            wheel.hub = hub.into();
            wheel.steer = steer;
            wheel.spin = spin;
            wheel.attached = attached;
        }
        for (hinge, angle) in car.hinges.iter_mut().zip(saved.hinges) {
            hinge.angle = angle;
        }
        self.driver = None;
        self.assemblies.clear();
        self.release_zones = [None; 10];
        for loose in saved.drops.into_iter().take(20) {
            let pos: Vec3 = loose.position.into();
            let rot = Quat::from_array(loose.rotation);
            if !pos.is_finite() || !rot.is_finite() || rot.length_squared() < 0.001 {
                continue;
            }
            if let Some(part) = loose.assembly {
                let half = model::saloon()
                    .and_then(|m| m.bounds(part))
                    .map_or(Vec3::splat(0.18), |(_, h)| h);
                let mut body =
                    Debris::new(PartKind::WheelFL, pos, rot.normalize(), Vec3::ZERO, half, 0);
                body.ang = Vec3::ZERO;
                self.assemblies
                    .push((part, body, loose.zones, loose.center.into()));
            } else if let Some(&part) = PartKind::ALL.get(loose.id as usize) {
                let half = car.part_box(part).1;
                let mut body = Debris::new(part, pos, rot.normalize(), Vec3::ZERO, half, 0);
                body.ang = Vec3::ZERO;
                car.debris.push(VehicleDebris {
                    body,
                    center_local: loose.center.into(),
                    meshes: Vec::new(),
                });
                self.release_zones[part.index()] = Some(loose.zones);
            }
        }
        self.car = car;
        self.tick = saved.tick;
        self.epoch = saved.epoch;
        self.best = saved.best_score;
        self.drift = saved.drift_tune;
        self.assisted = saved.assisted;
        self.crash = saved.crash;
    }

    pub(super) fn controls(&mut self, who: PlayerId, controls: Controls) {
        if self.driver == Some(who) {
            self.controls = controls;
            self.input_age = 0.;
        }
    }

    pub(super) fn release(&mut self, who: PlayerId) {
        if self.driver == Some(who) {
            self.driver = None;
            self.car.occupied = false;
            self.controls = Controls::default();
            self.handbrake_held = false;
            self.handbrake_release = None;
        }
    }

    pub(super) fn seat(&self) -> (Vec3, Vec3, f32) {
        let f = self.car.forward();
        (
            self.car.pos + self.car.rot * Vec3::new(0.31, 0.36, 0.06),
            self.car.vel,
            (-f.x).atan2(-f.z),
        )
    }

    pub(super) fn command(
        &mut self,
        who: PlayerId,
        pose: Vec3,
        action: Command,
        collision: &OxideCollisionWorld,
        pieces: &[PlacedStructure],
    ) -> Result<Option<Vec3>, String> {
        let seated = self.driver == Some(who);
        if !seated && (pose - self.car.pos).length_squared() > 4.4 * 4.4 {
            return Err("Move closer to the 601".into());
        }
        if self.driver.is_some() && !seated {
            return Err("The 601 already has a driver".into());
        }
        if self.car.vel.length() > 1.1 {
            return Err("Stop the 601 first".into());
        }
        let world = World::new(collision, pieces, self.car.pos.y);
        match action {
            Command::Seat if seated => {
                let exit = [Vec3::X, Vec3::NEG_X, Vec3::NEG_Z]
                    .into_iter()
                    .find_map(|side| {
                        let p = self.car.pos + self.car.rot * side * 1.85;
                        let feet = p.with_y(world.ground_below(p + Vec3::Y));
                        ((feet.y - self.car.pos.y).abs() < 1.65
                            && !world.blocked_span(feet, 0.32, 1.65))
                        .then_some(feet)
                    })
                    .ok_or("No clear place to exit")?;
                self.release(who);
                Ok(Some(exit))
            }
            Command::Seat => {
                self.driver = Some(who);
                self.car.occupied = true;
                self.input_age = TIMEOUT;
                Ok(None)
            }
            Command::Assist => {
                self.assisted = !self.assisted;
                Ok(None)
            }
            Command::Reset | Command::DriftTune => {
                let (pos, yaw) = mrsdaisy_road::garage_spawn(collision)
                    .ok_or("Timber Camp garage unavailable")?;
                self.drift ^= matches!(action, Command::DriftTune);
                self.car = Self::build(pos, yaw, self.drift, &world);
                self.car.occupied = seated;
                self.input_age = TIMEOUT;
                self.handbrake_release = None;
                self.handbrake_held = false;
                self.epoch = self.epoch.wrapping_add(1);
                self.assemblies.clear();
                self.release_zones = [None; 10];
                self.crash = None;
                self.judge = DriftJudge::default();
                self.score = DriftFrame::default();
                Ok(None)
            }
        }
    }

    pub(super) fn advance(
        &mut self,
        dt: f32,
        collision: &OxideCollisionWorld,
        pieces: &[PlacedStructure],
        tire_sampling: CausalFootprintSampling,
        waterfall_bank_wetting: bool,
        road_weather: Option<ResponseEnv>,
    ) {
        self.car.set_causal_footprint_sampling(tire_sampling);
        self.input_age += dt;
        self.remainder += dt.clamp(0., 0.1);
        while self.remainder >= SIM_DT {
            self.remainder -= SIM_DT;
            self.tick += 1;
            const ROAD_CLIMATE_PERIOD_TICKS: u64 = 4;
            if self.tick.is_multiple_of(ROAD_CLIMATE_PERIOD_TICKS)
                && let Some(weather) = &road_weather
            {
                let road = self
                    .road_climate
                    .get_or_insert_with(|| RoadClimate::new(collision, &self.field));
                road.step(
                    SIM_DT * ROAD_CLIMATE_PERIOD_TICKS as f32,
                    &mut self.field,
                    &self.palette,
                    weather,
                    collision,
                    pieces,
                );
            }
            if (waterfall_bank_wetting || self.watershed_weather.is_some())
                && self.tick.is_multiple_of(BANK_WETTING_PERIOD_TICKS)
            {
                let source = self
                    .bank_wetting
                    .get_or_insert_with(|| water::WaterfallWetting::new(collision, &self.field));
                source.step(&mut self.field, SIM_DT * BANK_WETTING_PERIOD_TICKS as f32);
                if self.watershed_weather.is_some() && self.watershed.is_none() {
                    self.watershed = Watershed::new(collision, &self.field, source);
                }
            }
            if let (Some(weather), Some(watershed)) = (&self.watershed_weather, &mut self.watershed)
            {
                let exposure = watershed.advance(&mut self.field, &self.palette, weather);
                #[cfg(test)]
                if let Some(exposure) = exposure {
                    watershed.last_exposure = exposure;
                }
                #[cfg(not(test))]
                let _ = exposure;
            }
            let world = World::new(collision, pieces, self.car.pos.y);
            let active = self.driver.is_some() && self.input_age < TIMEOUT;
            let c = if active {
                self.controls
            } else {
                Controls::default()
            };
            if active && self.handbrake_held && !c.handbrake {
                self.handbrake_release = Some(self.tick);
            }
            self.handbrake_held = active && c.handbrake;
            self.low = c.low;
            let speed = self.car.vel.length();
            let crawl_throttle = if c.low {
                ((4.0 - speed) * 0.7).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let crawl_brake = if c.low && c.gas && self.car.forward_speed() > 4.0 {
                ((speed - 4.0) * 0.32).min(0.5)
            } else {
                0.0
            };
            let mut steer = f32::from(c.right) - f32::from(c.left);
            if self.assisted
                && active
                && !c.handbrake
                && steer.abs() < 0.9
                && self.car.wheel_contact_telemetry().iter().flatten().count() >= 3
                && let Some(release) = self.handbrake_release
            {
                let elapsed = self.tick.saturating_sub(release).min(u32::MAX as u64) as u32;
                steer = (steer
                    + foreplay_gameplay::drift::countersteer_trim(
                        self.score.angle_rad,
                        self.car.ang.y,
                        speed,
                        elapsed,
                    ))
                .clamp(-1.0, 1.0);
            }
            let input = VehicleInput {
                throttle: f32::from(c.gas) * crawl_throttle,
                brake: f32::from(c.brake).max(crawl_brake),
                steer,
                handbrake: c.handbrake || !active,
                boost: false,
            };
            for wheel in &self.car.wheels {
                let p = wheel.hub + self.car.vel * SIM_DT;
                if let Some((ground, gravel)) = world.loose_road_gravel(p) {
                    let coord = surface_cell_coord(&self.field, ground);
                    if self.field.get_cell(coord).is_none() {
                        self.field.set_cell(coord, gravel);
                    }
                    continue;
                }
                let coord = surface_cell_coord(&self.field, p);
                if self.field.get_cell(coord).is_none() {
                    let card = match world.surface(p.x, p.z) {
                        Surface::Dirt | Surface::Grass | Surface::Sand => ResponseCardId::MuddyLoam,
                        Surface::Shallows => ResponseCardId::WetBasalt,
                        _ => continue,
                    };
                    self.field
                        .set_cell(coord, WorldFieldCell32::with_card(card, 18.));
                }
            }
            if active && tire_sampling == CausalFootprintSampling::Gaussian {
                let pages = self
                    .response_pages
                    .get_or_insert_with(|| ActorResponsePages::new(RESIDENT_SLOTS));
                pages.prepare(&self.field, &self.car, &world);
                let mut cached_world = World::new(collision, pieces, self.car.pos.y);
                cached_world.1 = Some(pages);
                self.car
                    .step_120hz_causal(&input, &cached_world, &mut self.field, &self.palette);
            } else {
                self.car
                    .step_120hz_causal(&input, &world, &mut self.field, &self.palette);
            }
            if self.tick.is_multiple_of(BANK_WETTING_PERIOD_TICKS)
                && let Some(source) = &self.bank_wetting
            {
                self.bank_film = source.film_tile(&self.field);
            }
            let mut impulse_max = 0.0_f32;
            for event in self.car.events() {
                match *event {
                    VehicleEvent::Impact {
                        point,
                        normal,
                        impulse,
                    } if impulse > impulse_max => {
                        impulse_max = impulse;
                        self.crash =
                            Some((point.to_array(), normal.to_array(), impulse, self.tick));
                    }
                    VehicleEvent::PartDetached { part, .. } => {
                        self.release_zones[part.index()].get_or_insert(self.car.damage.zones);
                    }
                    _ => {}
                }
            }
            self.score = self.judge.step(DriftSample {
                forward: self.car.forward(),
                velocity: self.car.vel,
                impact_impulse_ns: impulse_max,
                grounded_wheels: self
                    .car
                    .wheels
                    .iter()
                    .filter(|w| w.attached && w.contact)
                    .count() as u8,
            });
            self.best = self.best.max(self.score.banked_points);
            self.release_assemblies();
            for (_, body, _, _) in &mut self.assemblies {
                body.step(&world, SIM_DT);
            }
        }
    }

    fn release_assemblies(&mut self) {
        let strain = self.car.damage.corner_strain();
        for (i, value) in strain.into_iter().enumerate() {
            if value >= 0.74 && self.car.damage.detached(PartKind::wheel(i)) {
                self.release_assembly(Assembly::Suspension(i as u8), i);
                if i < 2 {
                    self.release_assembly(Assembly::Halfshaft(i as u8), i);
                }
            }
        }
        for (assembly, first, center) in [(Assembly::FrontAxle, 0, 1), (Assembly::RearAxle, 2, 5)] {
            let centered_crush = self.car.damage.zones[center];
            // A nearly bottomed-out central crush can break the cradle
            // without first crossing either single-corner threshold.
            if centered_crush >= 0.93
                || (centered_crush >= 0.82 && strain[first].max(strain[first + 1]) >= 0.66)
            {
                self.release_assembly(assembly, first);
                for i in [first, first + 1] {
                    let side = if i % 2 == 0 { Vec3::X } else { Vec3::NEG_X };
                    self.car.break_wheel_mount(
                        i,
                        self.car.rot * side,
                        self.car.damage.last_impulse,
                    );
                    self.release_assembly(Assembly::Suspension(i as u8), i);
                    if i < 2 {
                        self.release_assembly(Assembly::Halfshaft(i as u8), i);
                    }
                }
            }
        }
    }

    fn release_assembly(&mut self, part: Assembly, corner: usize) {
        if self.assemblies.iter().any(|(id, ..)| *id == part) {
            return;
        }
        let (center, half) = model::saloon()
            .and_then(|m| m.bounds(part))
            .unwrap_or_else(|| match part {
                Assembly::FrontAxle => (Vec3::new(0., -0.17, 1.01), Vec3::new(0.48, 0.09, 0.13)),
                Assembly::RearAxle => (Vec3::new(0., -0.17, -1.01), Vec3::new(0.48, 0.09, 0.13)),
                _ => (
                    self.car.wheels[corner].hub_rest,
                    Vec3::new(0.14, 0.18, 0.12),
                ),
            });
        let local = self.car.damage.deform(center, &self.car.spec);
        let pos = self.car.pos + self.car.rot * local;
        let outward = self.car.rot * center.with_y(0.).normalize_or(Vec3::X) * 3.;
        let velocity =
            self.car.vel + self.car.ang.cross(pos - self.car.pos) + outward + Vec3::Y * 1.8;
        let body = Debris::new(
            PartKind::wheel(corner),
            pos,
            self.car.rot,
            velocity,
            half,
            self.tick as u32,
        );
        self.assemblies
            .push((part, body, self.car.damage.zones, local));
    }

    pub(super) fn view(&self) -> View {
        let c = &self.car;
        let mut drops: Vec<_> = c
            .debris
            .iter()
            .map(|p| {
                let part = p.body.part;
                Loose {
                    id: part.index() as u8,
                    assembly: None,
                    position: p.body.pos.to_array(),
                    rotation: p.body.rot.to_array(),
                    center: p.center_local.to_array(),
                    zones: self.release_zones[part.index()].unwrap_or(c.damage.zones),
                }
            })
            .collect();
        drops.extend(
            self.assemblies
                .iter()
                .map(|(part, body, zones, center)| Loose {
                    id: 0,
                    assembly: Some(*part),
                    position: body.pos.to_array(),
                    rotation: body.rot.to_array(),
                    center: center.to_array(),
                    zones: *zones,
                }),
        );
        View {
            epoch: self.epoch,
            tick: self.tick,
            position: c.pos.to_array(),
            rotation: c.rot.to_array(),
            velocity: c.vel.to_array(),
            driver: self.driver,
            wheels: c
                .wheels
                .map(|w| (w.hub.to_array(), w.steer, w.spin, w.attached)),
            zones: c.damage.zones,
            dents: c
                .damage
                .dents
                .iter()
                .rev()
                .take(10)
                .map(|d| (d.at.to_array(), d.dir.to_array(), d.depth, d.radius))
                .collect(),
            detached: PartKind::ALL.into_iter().fold(0, |bits, part| {
                bits | (u16::from(c.damage.detached(part)) << part.index())
            }),
            glass: c.damage.glass.map(|s| s as u8),
            hinges: c.hinges.map(|h| h.angle),
            drops,
            impact: c.damage.impacts,
            crash: self.crash,
            speed_mps: c.vel.with_y(0.).length(),
            gear: c.gear,
            pending_score: self.score.pending_points,
            banked_score: self.score.banked_points,
            best_score: self.best,
            angle_deg: self.score.angle_rad.to_degrees(),
            drift_tune: self.drift,
            low_range: self.low,
            assisted: self.assisted,
            engine_health: c.engine_health,
        }
    }
}

struct World<'a>(avatar::World<'a>, Option<&'a ActorResponsePages>);
impl<'a> World<'a> {
    fn new(
        collision: &'a OxideCollisionWorld,
        pieces: &'a [PlacedStructure],
        reference_y: f32,
    ) -> Self {
        Self(
            avatar::World {
                collision,
                pieces,
                map: MstMapId::MstProIsland,
                reference_y,
            },
            None,
        )
    }

    fn loose_road_gravel(&self, near: Vec3) -> Option<(Vec3, WorldFieldCell32)> {
        let looseness = mrsdaisy_road::loose_gravel_at(near.x, near.z)?;
        let terrain = self.0.collision.heightfield.sample_height(near.x, near.z)?;
        let support = self.ground_below(near + Vec3::Y * 0.40);
        // A player-built deck above the road is a different contact surface.
        if (support - terrain).abs() > 0.05 {
            return None;
        }
        let mut cell = WorldFieldCell32::with_card(ResponseCardId::Granite, 18.0);
        cell.set_looseness(looseness);
        cell.set_compaction(0.42);
        Some((near.with_y(support), cell))
    }
}
impl WorldQuery for World<'_> {
    fn cached_causal_cell(&self, coord: FieldCellCoord) -> Option<WorldFieldCell32> {
        self.1?.read(coord)
    }

    fn height(&self, x: f32, z: f32) -> f32 {
        self.0.height(x, z)
    }
    fn ground_below(&self, p: Vec3) -> f32 {
        self.0.ground_below(p)
    }
    fn water(&self, x: f32, z: f32, t: f32) -> Option<WaterSample> {
        self.0.water(x, z, t)
    }
    fn water_at(&self, p: Vec3, t: f32) -> Option<WaterSample> {
        self.0.water_at(p, t)
    }
    fn surface(&self, x: f32, z: f32) -> Surface {
        mrsdaisy_road::surface_at(self.0.collision, x, z).unwrap_or_else(|| self.0.surface(x, z))
    }
    fn blocked(&self, p: Vec3, r: f32) -> bool {
        self.push_out(p, r).length_squared() > 0.
    }
    fn push_out(&self, p: Vec3, r: f32) -> Vec2 {
        self.push_out_span(p, r, 0.8)
    }
    fn push_out_span(&self, p: Vec3, r: f32, h: f32) -> Vec2 {
        if let Some((center, half, yaw)) = mrsdaisy_road::obstacle(self.0.collision)
            && p.y < center.y + half.y
            && p.y + h > center.y - half.y
        {
            let rot = Quat::from_rotation_y(yaw);
            let local = rot.inverse() * (p - center);
            let d = Vec2::new(half.x, half.z) + Vec2::splat(r)
                - Vec2::new(local.x.abs(), local.z.abs());
            if d.min_element() > 0. {
                let axis = if d.x < d.y {
                    Vec3::X * d.x * local.x.signum()
                } else {
                    Vec3::Z * d.y * local.z.signum()
                };
                let v = rot * axis;
                return Vec2::new(v.x, v.z);
            }
        }
        self.0.push_out_span(p, r, h)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::oxide_mst_view::{
        InputState, OxideArchive, OxidePhase, OxideSim, find_oxide_mst_archive_dir,
    };
    use foreplay_core::causal_field::{ActiveTier, FieldCellCoord};

    const TIMBER_CAMP_CELL_M: f32 = 0.1;

    #[test]
    fn oxide_timber_camp_center_review() -> std::io::Result<()> {
        use bevy_math::Vec3Swizzles;
        use std::io::Write;
        use std::path::PathBuf;

        let export = std::env::var_os("OXIDE_ROAD_REVIEW_DIR").map(PathBuf::from);
        let capture = std::env::var_os("OXIDE_MST_CAPTURE_DIR").is_some();
        if find_oxide_mst_archive_dir().is_none() && export.is_none() && !capture {
            return Ok(());
        }
        let (_, collision, _, _) = mount_timber_camp();
        let terrain = &collision.heightfield;
        let point = mrsdaisy_road::review_road_point;
        let chart = mrsdaisy_road::review_road_chart;
        let center = mrsdaisy_road::review_center_offset;
        let height = |p: Vec2| {
            terrain
                .sample_height(p.x, p.y)
                .expect("survey is on the island")
        };
        let rut_center = mrsdaisy_road::STYLE.wheel_offset_m;
        let rut_floor = |s: f32, offset: f32| {
            let axis = center(s);
            let a = height(point(s, axis - rut_center));
            let b = height(point(s, axis + rut_center));
            let t = ((offset - axis + rut_center) / (2.0 * rut_center)).clamp(0.0, 1.0);
            a + (b - a) * t
        };

        let mut sections = Vec::new();
        writeln!(
            sections,
            "feature,station_m,offset_from_center_m,world_height_m,rut_reference_m"
        )?;
        for (label, station) in [("hardpack", 9.4), ("crest", 11.2), ("saddle", 13.1)] {
            for sample in -72..=72 {
                let offset = sample as f32 * 0.025;
                let raw = center(station) + offset;
                writeln!(
                    sections,
                    "{label},{station:.3},{offset:.3},{:.5},{:.5}",
                    height(point(station, raw)),
                    rut_floor(station, raw),
                )?;
            }
        }
        let mut trace = Vec::new();
        writeln!(
            trace,
            "feature,tick,time_s,wheel,station_m,offset_from_center_m,hub_world_y_m,hub_clearance_over_rut_reference_m,suspension_compression_m,contact,load_n,speed_mps,contact_world_y_m,support_world_y_m,support_query_error_m,slip_work_j",
        )?;
        let planar = |p: Vec2| Vec3::new(p.x, 0.0, p.y);
        let mut peak_rise = [f32::NEG_INFINITY; 2];
        let mut witnesses = Vec::new();
        let mut receipt = Vec::new();
        writeln!(
            receipt,
            "feature,loaded_contacts,min_compression_m,max_compression_m,max_support_query_error_m,max_contact_centroid_error_m,peak_rise_over_ruts_m,slip_work_j"
        )?;
        for (case, (label, station, exit_offset)) in
            [("crest", 11.2, -0.67), ("saddle", 13.1, -1.04)]
                .into_iter()
                .enumerate()
        {
            let start_s = station - 1.65;
            let end_s = station + 1.95;
            let start = point(start_s, center(start_s) + 0.98);
            let end = point(end_s, center(end_s) + exit_offset);
            let forward = planar((end - start).normalize());
            let yaw = forward.x.atan2(forward.z);
            let world = World::new(&collision, &[], height(start));
            // The right-front tire starts on the positive-offset path.
            let front_index = 1;
            let front_offset = Quat::from_rotation_y(yaw)
                * foreplay_gameplay::vehicle::mesh::wheel_hubs(&spec(false))[front_index]
                    .with_y(0.0);
            let setup = planar(start) - front_offset;
            let goal = planar(end) - front_offset;
            let mut car = Garage::build(setup.with_y(height(setup.xz())), yaw, false, &world);
            for _ in 0..100 {
                car.step_120hz(&VehicleInput::default(), &world);
            }
            car.occupied = true;
            car.vel = forward * 1.35;
            for wheel in &mut car.wheels {
                wheel.omega = 1.35 / car.spec.wheel_radius_m;
            }

            let mut crossed = false;
            let mut last_offset = f32::INFINITY;
            let mut min_compression = f32::INFINITY;
            let mut max_compression = f32::NEG_INFINITY;
            let mut max_query_error = 0.0_f32;
            let mut max_centroid_error = 0.0_f32;
            let mut loaded_contacts = 0;
            let mut slip_work = 0.0_f64;
            let mut witness = None;
            for tick in 0..600 {
                let towards = (goal - car.pos).with_y(0.0).normalize_or(forward);
                let facing = car.forward().with_y(0.0).normalize_or(forward);
                let speed = car.vel.xz().length();
                let input = VehicleInput {
                    throttle: (0.10 + (1.35 - speed) * 0.46).clamp(0.0, 0.40),
                    brake: ((speed - 1.46) * 0.42).clamp(0.0, 0.32),
                    steer: (facing.cross(towards).y * 2.65).clamp(-0.40, 0.40),
                    ..Default::default()
                };
                car.step_120hz(&input, &world);
                for (i, wheel) in car.wheels.iter().enumerate() {
                    let sample = car.wheel_contact_telemetry()[i];
                    let profile = chart(wheel.hub.xz()).expect("wheel stays in the road chart");
                    let relative_offset = profile.y - center(profile.x);
                    let hub_clearance =
                        wheel.hub.y - rut_floor(profile.x, profile.y) - car.spec.wheel_radius_m;
                    let wheel_name = match i {
                        0 => "FL",
                        1 => "FR",
                        2 => "RL",
                        _ => "RR",
                    };
                    write!(
                        trace,
                        "{label},{tick},{:.5},{wheel_name},{:.5},{relative_offset:.5},{:.5},{hub_clearance:.5},{:.5},{},{:.2},{speed:.4}",
                        (tick + 1) as f32 * SIM_DT,
                        profile.x,
                        wheel.hub.y,
                        wheel.compression,
                        u8::from(wheel.contact),
                        wheel.load,
                    )?;
                    if let Some(contact) = sample {
                        let p = contact.contact_point;
                        let surface = height(p.xz());
                        let world_support = world.ground_below(p + Vec3::Y * 0.40);
                        let query_error = (surface - world_support).abs();
                        assert!(contact.normal.is_finite() && contact.load_n > 0.0);
                        assert!(contact.slip_work_j.is_finite() && contact.slip_work_j >= 0.0);
                        slip_work += f64::from(contact.slip_work_j);
                        loaded_contacts += 1;
                        min_compression = min_compression.min(wheel.compression);
                        max_compression = max_compression.max(wheel.compression);
                        max_query_error = max_query_error.max(query_error);
                        // The solver's contact point is a centroid of several
                        // supported footprint samples. Curvature and edges can
                        // make its average y differ from a single terrain ray.
                        max_centroid_error = max_centroid_error.max((surface - p.y).abs());
                        writeln!(
                            trace,
                            ",{:.5},{surface:.5},{query_error:.6},{:.6}",
                            p.y, contact.slip_work_j,
                        )?;
                    } else {
                        writeln!(trace, ",,,,")?;
                    }
                    if i == front_index {
                        last_offset = relative_offset;
                        crossed |= relative_offset < -0.35 && (profile.x - station).abs() < 2.4;
                        if relative_offset.abs() < 0.50
                            && (profile.x - station).abs() < 0.62
                            && sample.is_some()
                            && hub_clearance > peak_rise[case]
                        {
                            peak_rise[case] = hub_clearance;
                            if capture {
                                let mut garage = Garage::from_car(car.clone());
                                garage.tick = tick as u64 + 1;
                                witness = Some((label, garage.view()));
                            }
                        }
                    }
                }
                if (car.pos - goal).dot(forward) > -0.20 {
                    break;
                }
            }
            assert!(
                crossed,
                "{label} run did not drive across the middle; final tire offset {last_offset:.3} m"
            );
            assert!(loaded_contacts > 120 && max_compression - min_compression > 0.01);
            assert!(
                max_query_error <= 0.001,
                "{label} support query differs from mounted triangles by {max_query_error:.5} m"
            );
            writeln!(
                receipt,
                "{label},{loaded_contacts},{min_compression:.5},{max_compression:.5},{max_query_error:.6},{max_centroid_error:.5},{:.5},{slip_work:.4}",
                peak_rise[case],
            )?;
            if capture {
                witnesses.push(witness.expect("loaded capture witness"));
            }
        }
        eprintln!(
            "601 right-front peak rise over local rut line, crest {:.3} m, saddle {:.3} m",
            peak_rise[0], peak_rise[1]
        );
        assert!(
            peak_rise.iter().all(|height| height.is_finite()) && peak_rise[0] - peak_rise[1] > 0.09,
            "the crest must lift the loaded tire more than the saddle"
        );
        eprintln!("{}", String::from_utf8_lossy(&receipt));
        if let Some(directory) = export {
            std::fs::create_dir_all(&directory)?;
            std::fs::write(directory.join("center-sections.csv"), sections)?;
            std::fs::write(directory.join("diagonal-wheels.csv"), trace)?;
            std::fs::write(directory.join("601-diagonal-receipt.csv"), receipt)?;
        }
        if capture {
            crate::oxide_mst_view::mrsdaisy_tests::capture_center_review(&witnesses);
        }
        Ok(())
    }

    #[test]
    fn mounted_timber_camp_far_cliff_clearance() {
        let Some(mount) = find_oxide_mst_archive_dir() else {
            return;
        };
        let island = MstMapId::MstProIsland;
        let mut archive = OxideArchive::load_scene_from_dir(&mount).unwrap();
        archive.preload_meshes_for_map(island);
        let terrain = archive.get_or_load_heightfield(island).unwrap();
        let map = &archive.maps[island.json_key()];
        let entire = OxideCollisionWorld::from_map(map, terrain.clone(), &archive.fpm_cache);
        let mut cliff_map = map.clone();
        cliff_map
            .instances
            .retain(|inst| inst.actor_name == "SM_Boulder_05_Boulder_05_Low100");
        assert_eq!(cliff_map.instances.len(), 1);
        let cliff = OxideCollisionWorld::from_map(&cliff_map, terrain.clone(), &archive.fpm_cache);
        let point = mrsdaisy_road::review_road_point;
        // A swept 601 footprint, including both tires and the leading body edge.
        let carries_601 = |collider: &OxideCollisionWorld, station: f32, offset: f32| {
            for along in [-1.7_f32, -0.85, 0.0, 0.85, 1.7] {
                for across in [-0.72_f32, -0.36, 0.0, 0.36, 0.72] {
                    let xz = point(station + along, offset + across);
                    let floor = terrain.sample_height(xz.x, xz.y).unwrap();
                    let source = Vec3::new(xz.x, floor + 0.18, xz.y);
                    let mut probe = source;
                    collider.push_out_walls(&mut probe, 0.19);
                    if (source - probe).length_squared() > 0.0001 {
                        return false;
                    }
                }
            }
            true
        };
        let offsets: Vec<_> = (-10..=10).map(|i| i as f32 * 0.25).collect();
        let mut blocked_by_cliff = 0;
        for step in 0..=40 {
            let station = 100.0 + step as f32 * 0.50;
            let clear = |collider: &OxideCollisionWorld| {
                offsets
                    .iter()
                    .copied()
                    .filter(|&offset| carries_601(collider, station, offset))
                    .collect::<Vec<_>>()
            };
            let full = clear(&entire);
            let cliff_only = clear(&cliff);
            if cliff_only.is_empty() {
                blocked_by_cliff += 1;
            }
            eprintln!(
                "station {station:.2}: loaded map {full:?}; stock cliff alone {cliff_only:?}"
            );
        }
        assert!(!carries_601(&cliff, 105.0, 0.0));
        assert!(
            blocked_by_cliff > 0,
            "the stock cliff must span the 601 corridor somewhere"
        );
        if std::env::var_os("OXIDE_601_DETOUR_PROBE").is_some() {
            eprintln!("candidate,station_m,offset_m,terrain_height_m,clear");
            for station in 84..=126 {
                for offset in [
                    -14.0, -12.0, -10.0, -8.0, -6.0, -4.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0,
                ] {
                    let s = station as f32;
                    let xz = point(s, offset);
                    let h = terrain.sample_height(xz.x, xz.y).unwrap();
                    eprintln!(
                        "candidate,{station},{offset},{h:.4},{}",
                        carries_601(&entire, s, offset)
                    );
                }
            }
            // Check a continuous centerline between fixed stakes, leaving
            // room for the grade fitter to cut and fill imperfect ground.
            let offsets: Vec<_> = (-28..=28).map(|i| i as f32 * 0.5).collect();
            let mut rows = Vec::new();
            let center = offsets.len() / 2;
            let mut previous = vec![None; offsets.len()];
            previous[center] = Some((0.0_f32, center));
            let mut last_reachable = 84;
            for station in 85..=126 {
                let mut row = vec![None; offsets.len()];
                for (i, &offset) in offsets.iter().enumerate() {
                    if station == 126 && i != center {
                        continue;
                    }
                    let current = point(station as f32, offset);
                    let h = terrain.sample_height(current.x, current.y).unwrap();
                    let predecessor = previous
                        .iter()
                        .enumerate()
                        .filter_map(|(j, item)| {
                            let (cost, _) = (*item)?;
                            if i.abs_diff(j) > 2 {
                                return None;
                            }
                            let old = point((station - 1) as f32, offsets[j]);
                            let old_h = terrain.sample_height(old.x, old.y).unwrap();
                            ((h - old_h).abs() <= 0.42 * current.distance(old))
                                .then_some((cost + offset.abs() + i.abs_diff(j) as f32, j))
                        })
                        .min_by(|a, b| a.0.total_cmp(&b.0));
                    if predecessor.is_some()
                        && [-1.65, 0.0, 1.65]
                            .into_iter()
                            .all(|side| carries_601(&entire, station as f32, offset + side))
                    {
                        row[i] = predecessor;
                    }
                }
                if row.iter().all(Option::is_none) {
                    break;
                }
                last_reachable = station;
                rows.push(row.clone());
                previous = row;
            }
            eprintln!(
                "detour-pins 84.0→126.0 m; ±14 m lane-center candidates, at most 1 m lateral change per metre, full driving width clearance; reachable through {last_reachable:.1} m"
            );
            if last_reachable == 126 {
                let mut lane = center;
                let mut path = Vec::new();
                for (row, states) in rows.iter().enumerate().rev() {
                    path.push((85 + row, offsets[lane]));
                    lane = states[lane].unwrap().1;
                }
                path.reverse();
                eprintln!("detour-candidate-path {path:?}");
            }
        }
    }

    #[test]
    fn mounted_timber_camp_601_drives_shared_support_to_stock_cliff() -> std::io::Result<()> {
        use bevy_math::Vec3Swizzles;
        use std::io::Write;
        use std::path::PathBuf;

        let export = std::env::var_os("OXIDE_ROAD_REVIEW_DIR").map(PathBuf::from);
        let Some(mount) = find_oxide_mst_archive_dir() else {
            assert!(
                export.is_none(),
                "the exported replay requires the Oxide mount"
            );
            return Ok(());
        };
        let island = MstMapId::MstProIsland;
        let mut archive = OxideArchive::load_scene_from_dir(&mount).unwrap();
        archive.preload_meshes_for_map(island);
        let heightfield = archive.get_or_load_heightfield(island).unwrap();
        let collider = OxideCollisionWorld::from_map(
            &archive.maps[island.json_key()],
            heightfield,
            &archive.fpm_cache,
        );
        let mut sim = OxideSim::new(true, true, true).unwrap();
        sim.setup_for_map(island, &archive.maps[island.json_key()], &collider);
        let driver = sim.local_player_id().unwrap();
        let point = mrsdaisy_road::review_road_point;
        let chart = mrsdaisy_road::review_road_chart;
        let (spawn, _) = mrsdaisy_road::garage_spawn(&collider).unwrap();
        let world = World::new(&collider, &[], spawn.y);
        let mut garage = Garage::new(&collider).expect("stock 601 spawn");
        garage
            .command(driver, spawn, Command::Seat, &collider, &[])
            .unwrap();
        let start = chart(garage.car.pos.xz()).unwrap().x;
        let length = mrsdaisy_road::review_road_length();
        let attempt_exit = std::env::var_os("OXIDE_601_TRY_EXIT").is_some();
        // The mounted-cliff clearance test establishes the stock road limit.
        let finish = if attempt_exit { length - 0.15 } else { 103.0 };
        let forward = (point(start + 1.0, 0.0) - point(start, 0.0)).normalize();
        let captured = export.is_some();
        let mut trace = Vec::new();
        if captured {
            writeln!(
                trace,
                "tick,station_m,offset_m,speed_mps,loaded_wheels,gravel_wheels,min_compression_m,max_compression_m,fl_slip_work_j,fr_slip_work_j,rl_slip_work_j,rr_slip_work_j"
            )?;
        }
        let mut station_m = start;
        let mut support_contacts = 0;
        let mut road_contacts = 0;
        let mut gravel_contacts = 0;
        let mut fastest = 0.0_f32;
        let mut max_offset = 0.0_f32;
        let mut slip_work = 0.0_f64;
        let mut compression_span = [f32::INFINITY, f32::NEG_INFINITY];
        for tick in 0..9600 {
            let target_station = (station_m + 3.25).min(length);
            // Pass the turnout barrier on the opposite side. Then cross toward
            // each shoulder on separate sections of the existing bend.
            let stagger = |anchor: f32| {
                1.0 - mrsdaisy_road::smoothstep(1.2, 8.0, (target_station - anchor).abs())
            };
            let offset = -1.11 * stagger(27.0) + 1.64 * (stagger(55.0) - stagger(73.0));
            let target = point(target_station, offset);
            let aim = (target - garage.car.pos.xz()).normalize_or(forward);
            let fwd = garage.car.forward().xz().normalize_or(forward);
            let error = Vec3::new(fwd.x, 0.0, fwd.y)
                .cross(Vec3::new(aim.x, 0.0, aim.y))
                .y;
            let steer = error - 0.09 * garage.car.ang.y;
            garage.controls(
                driver,
                Controls {
                    gas: true,
                    left: steer > 0.048,
                    right: steer < -0.048,
                    low: true,
                    ..Default::default()
                },
            );
            garage.advance(
                SIM_DT,
                &collider,
                &[],
                CausalFootprintSampling::Gaussian,
                false,
                None,
            );
            let body = chart(garage.car.pos.xz()).expect("vehicle stays on the road chart");
            station_m = body.x;
            max_offset = max_offset.max(body.y.abs());
            let speed = garage.car.vel.xz().length();
            fastest = fastest.max(speed);
            let mut loaded = 0;
            let mut gravel = 0;
            let mut compression = [f32::INFINITY, f32::NEG_INFINITY];
            let mut contact_work = [0.0; 4];
            for (index, (wheel, contact)) in garage
                .car
                .wheels
                .iter()
                .zip(garage.car.wheel_contact_telemetry())
                .enumerate()
            {
                let Some(contact) = contact else { continue };
                let p = contact.contact_point;
                assert!(contact.slip_work_j.is_finite() && contact.slip_work_j >= 0.0);
                contact_work[index] = contact.slip_work_j;
                let support = world.ground_below(p + Vec3::Y * 0.40);
                let terrain = collider.heightfield.sample_height(p.x, p.z).unwrap();
                support_contacts += 1;
                road_contacts += usize::from((support - terrain).abs() <= 0.001);
                loaded += 1;
                gravel += usize::from(
                    mrsdaisy_road::loose_gravel_at(p.x, p.z).is_some()
                        && wheel
                            .causal_response
                            .is_some_and(|response| response.surface.loose > 0.0),
                );
                compression[0] = compression[0].min(wheel.compression);
                compression[1] = compression[1].max(wheel.compression);
            }
            slip_work += contact_work.into_iter().map(f64::from).sum::<f64>();
            gravel_contacts += gravel;
            compression_span[0] = compression_span[0].min(compression[0]);
            compression_span[1] = compression_span[1].max(compression[1]);
            if captured && loaded > 0 {
                writeln!(
                    trace,
                    "{tick},{station_m:.4},{:.4},{speed:.4},{loaded},{gravel},{:.4},{:.4},{:.6},{:.6},{:.6},{:.6}",
                    body.y,
                    compression[0],
                    compression[1],
                    contact_work[0],
                    contact_work[1],
                    contact_work[2],
                    contact_work[3],
                )?;
            }
            if station_m >= finish {
                break;
            }
        }
        let receipt = format!(
            "601 mounted garage drive: station {start:.2}→{station_m:.2} / {length:.2} m, {road_contacts}/{support_contacts} contacts match support, {gravel_contacts} gravel contacts, speed peak {fastest:.2} m/s, compression {:.3}–{:.3} m, health {:.1}, slip work {slip_work:.3} J, max center offset {max_offset:.3} m",
            compression_span[0], compression_span[1], garage.car.engine_health,
        );
        eprintln!("{receipt}");
        if let Some(directory) = export {
            std::fs::create_dir_all(&directory)?;
            let stem = if attempt_exit {
                "601-full-exit-attempt"
            } else {
                "601-garage-to-cliff"
            };
            std::fs::write(directory.join(format!("{stem}-wheels.csv")), trace)?;
            let mut receipt = receipt;
            receipt.push('\n');
            std::fs::write(directory.join(format!("{stem}-receipt.txt")), receipt)?;
        }
        assert!(
            station_m >= finish,
            "601 stopped at station {station_m:.2} m"
        );
        assert!(road_contacts > 5000 && road_contacts * 100 >= support_contacts * 99);
        assert!(gravel_contacts > 50);
        assert!(compression_span[1] - compression_span[0] > 0.04);
        assert!(fastest > 2.5 && garage.car.engine_health > 990.0);
        assert!(slip_work > 1.0);
        assert!(max_offset < 2.0);
        Ok(())
    }

    struct Wall {
        rear: bool,
    }
    impl WorldQuery for Wall {
        fn height(&self, _: f32, _: f32) -> f32 {
            0.0
        }
        fn blocked(&self, p: Vec3, r: f32) -> bool {
            self.push_out(p, r) != Vec2::ZERO
        }
        fn push_out(&self, p: Vec3, r: f32) -> Vec2 {
            let sign = if self.rear { -1.0 } else { 1.0 };
            let overlap = p.z * sign + r - 8.0;
            if overlap > 0.0 {
                Vec2::new(0., -sign * overlap)
            } else {
                Vec2::ZERO
            }
        }
        fn surface(&self, _: f32, _: f32) -> Surface {
            Surface::Asphalt
        }
        fn water(&self, _: f32, _: f32, _: f32) -> Option<WaterSample> {
            None
        }
    }

    fn mount_timber_camp() -> (OxideSim, OxideCollisionWorld, Vehicle, Vec3) {
        let archive_dir = find_oxide_mst_archive_dir().expect("mounted Oxide scene");
        let mut archive = OxideArchive::load_scene_from_dir(&archive_dir).unwrap();
        let map_id = MstMapId::MstProIsland;
        let heightfield = archive.get_or_load_heightfield(map_id).unwrap();
        let map = &archive.maps[map_id.json_key()];
        let collider = OxideCollisionWorld::from_map(map, heightfield, &archive.fpm_cache);
        let (spawn, yaw) = mrsdaisy_road::garage_spawn(&collider).expect("Timber Camp road spawn");
        let world = World::new(&collider, &[], spawn.y);
        let mut sim = OxideSim::new(true, true, true).unwrap();
        sim.setup_for_map(map_id, map, &collider);
        let mut car = Garage::build(spawn, yaw, false, &world);
        for _ in 0..96 {
            car.step_120hz(&VehicleInput::default(), &world);
        }

        let seed_field = WorldField::new(TIMBER_CAMP_CELL_M);
        let hub = car.pos + car.rot * car.wheels[0].hub_rest;
        let anchor_cell = seed_field.world_to_cell(hub);
        let anchor = seed_field.cell_center(anchor_cell);
        car.pos += Vec3::new(anchor.x - hub.x, 0.0, anchor.z - hub.z);
        let forward = car.forward().with_y(0.0).normalize_or(Vec3::Z);
        car.occupied = true;
        car.vel = forward * 18.0;
        for wheel in &mut car.wheels {
            wheel.omega = 18.0 / car.spec.wheel_radius_m;
        }
        (sim, collider, car, anchor)
    }

    #[test]
    fn mounted_timber_camp_freeze_thaw_uses_the_fast_lateral_footprint() {
        #[derive(Debug, PartialEq)]
        struct Receipt {
            contact: Vec3,
            geometry_samples: u8,
            friction: f32,
            water_m: f32,
            liquid_fraction: f32,
            braking_n: f32,
            digest: u64,
        }

        let (mut sim, collider, car, anchor) = mount_timber_camp();
        let player = sim.local_player_id().unwrap();
        let world = World::new(&collider, &[], car.pos.y);
        let seed_field = WorldField::new(TIMBER_CAMP_CELL_M);
        let anchor_cell = seed_field.world_to_cell(anchor);
        let forward = car.forward().with_y(0.0).normalize_or(Vec3::Z);
        let lateral = Vec3::new(-forward.z, 0.0, forward.x);
        let dry = WorldFieldCell32::with_card(ResponseCardId::Granite, -2.0);
        let mut slush = WorldFieldCell32::with_card(ResponseCardId::WetSlush, 1.5);
        slush.set_water_depth_m(0.035);
        let mut crust = slush;
        crust.set_temperature_c(-7.0);
        crust.set_water_depth_m(0.0);
        crust.set_liquid_fraction(0.04);
        crust.set_compaction(0.94);
        let mut run = |sampling, shoulder| {
            let mut garage = Garage::from_car(car.clone());
            garage.field = seed_field.clone();
            garage.driver = Some(player);
            for x in anchor_cell.x - 24..=anchor_cell.x + 24 {
                for z in anchor_cell.z - 24..=anchor_cell.z + 24 {
                    let p = garage.field.cell_center(FieldCellCoord { x, y: 0, z });
                    let y = world.ground_below(Vec3::new(p.x, car.pos.y + 1.0, p.z));
                    let coord = garage.field.world_to_cell(p.with_y(y));
                    let cell = if (p - anchor).dot(lateral) > 0.035 {
                        shoulder
                    } else {
                        dry
                    };
                    garage.field.set_cell(coord, cell);
                }
            }
            sim.local_car = Some(garage.view());
            sim.garage = Some(Box::new(garage));
            sim.settings.tire_sampling = sampling;
            let mut input = InputState {
                s: true,
                ..Default::default()
            };
            assert!(sim.update_driving(SIM_DT, &mut input, &collider));
            let garage = sim.garage.as_ref().unwrap();
            let feedback = sim.tire_contact_frame.expect("routed local contact frame");
            assert_eq!(feedback.tick, garage.view().tick);
            assert!(feedback.scrapes().iter().any(Option::is_some));
            let rumble = feedback.rumble(0);
            assert!(rumble.weak_magnitude > 0.0 && rumble.strong_magnitude > 0.0);
            assert_eq!(sim.controller_tire_rumble(0), None);
            sim.settings.tire_rumble = true;
            assert_eq!(sim.controller_tire_rumble(0), Some(rumble));
            sim.phase = OxidePhase::Paused;
            assert_eq!(sim.controller_tire_rumble(0), None);
            sim.phase = OxidePhase::Playing;
            sim.settings.tire_rumble = false;
            // The mounted fixture uses muted audio. Haptic commands still expose the solved frame.
            assert!(sim.audio.is_muted());
            let mut pcm = [[1.0; 2]; 16];
            sim.audio.mix_frames(&mut pcm);
            assert_eq!(pcm, [[0.0; 2]; 16]);
            let wheel = &garage.car.wheels[0];
            let sample = garage.car.wheel_contact_telemetry()[0].expect("road supports front tire");
            let response = wheel.causal_response.expect("seeded road response");
            Receipt {
                contact: sample.contact_point,
                geometry_samples: wheel.contacts,
                friction: response.mu_static,
                water_m: wheel.water,
                liquid_fraction: response.liquid_fraction,
                braking_n: -sample.tire_force_n.dot(forward),
                digest: garage.field.digest_fnv1a(),
            }
        };
        let center = run(CausalFootprintSampling::Center, slush);
        let uniform = run(CausalFootprintSampling::Uniform, slush);
        let gaussian = run(CausalFootprintSampling::Gaussian, slush);
        let frozen = run(CausalFootprintSampling::Gaussian, crust);
        eprintln!(
            "Timber Camp at 18 m/s: center {center:?}; uniform {uniform:?}; gaussian {gaussian:?}; refrozen {frozen:?}"
        );
        assert_eq!(center.contact, uniform.contact);
        assert_eq!(center.contact, gaussian.contact);
        assert_eq!(center.geometry_samples, uniform.geometry_samples);
        assert_eq!(center.geometry_samples, gaussian.geometry_samples);
        assert_eq!(center.water_m, 0.0);
        assert!(uniform.water_m > gaussian.water_m && gaussian.water_m > 0.0);
        assert!(center.friction > gaussian.friction && gaussian.friction > uniform.friction);
        // The mounted grade also changes rolling resistance and instantaneous slip.
        // The single-tick force receipt verifies a difference without assuming a stop-distance ordering.
        assert!((center.braking_n - gaussian.braking_n).abs() > 1.0);
        assert!((gaussian.braking_n - uniform.braking_n).abs() > 1.0);
        assert!(frozen.liquid_fraction < gaussian.liquid_fraction);
        assert_eq!(frozen.water_m, 0.0);
        assert_ne!(gaussian.friction, frozen.friction);
        assert_eq!(gaussian, run(CausalFootprintSampling::Gaussian, slush));
    }

    #[test]
    fn mounted_timber_camp_freeze_thaw_replays_weather_and_driver_inputs() {
        // Fixed 120 Hz archive for every phase and contact mode: brake, coast, brake.
        const INPUT_ARCHIVE: [(u32, bool); 3] = [(12, true), (8, false), (20, true)];
        const ENTRY_SPEED_MPS: f32 = 6.0;
        const WEATHER_TICKS: u32 = 80;

        #[derive(Debug, PartialEq)]
        struct Tick {
            grip: [Option<f32>; 4],
            tire_force_n: [Option<Vec3>; 4],
            supports: [u8; 4],
            speed_mps: f32,
            slip_work_j: f32,
            vehicle_digest: u64,
            field_digest: u64,
        }

        let (mut sim, collider, mut car, anchor) = mount_timber_camp();
        let player = sim.local_player_id().unwrap();
        let world = World::new(&collider, &[], car.pos.y);
        let forward = car.forward().with_y(0.0).normalize_or(Vec3::Z);
        let lateral = Vec3::new(-forward.z, 0.0, forward.x);
        // A slower rolling entry keeps the tires loaded across the authored grade.
        car.vel = forward * ENTRY_SPEED_MPS;
        car.ang = Vec3::ZERO;
        for wheel in &mut car.wheels {
            wheel.omega = ENTRY_SPEED_MPS / car.spec.wheel_radius_m;
        }
        let mut weather_field = WorldField::new(TIMBER_CAMP_CELL_M);
        let road_coord = |field: &WorldField, point: Vec3| {
            let y = world.ground_below(point.with_y(car.pos.y + 1.0));
            field.world_to_cell(point.with_y(y))
        };
        let anchor_cell = weather_field.world_to_cell(anchor);
        let witness = road_coord(&weather_field, anchor + lateral * 0.35 + forward * 0.85);
        let mut dry = WorldFieldCell32::with_card(ResponseCardId::Granite, -3.0);
        dry.set_active_tier(ActiveTier::Dormant);
        let mut snow = WorldFieldCell32::with_card(ResponseCardId::PowderSnow, -3.0);
        snow.set_active_tier(ActiveTier::Hz30);
        for x in anchor_cell.x - 76..=anchor_cell.x + 76 {
            for z in anchor_cell.z - 76..=anchor_cell.z + 76 {
                let point = weather_field.cell_center(FieldCellCoord { x, y: 0, z });
                let offset = point - anchor;
                let across = offset.dot(lateral);
                if !(-2.5..=2.5).contains(&across) || !(-3.0..=7.0).contains(&offset.dot(forward)) {
                    continue;
                }
                let coord = road_coord(&weather_field, point);
                weather_field.set_cell(coord, if across > 0.035 { snow } else { dry });
            }
        }

        let palette = ResponsePalette::curated_default();
        let mut replay = |sampling,
                          baseline: &WorldField,
                          weather: &ResponseEnv,
                          cache_capacity: Option<usize>| {
            let mut garage = Garage::from_car(car.clone());
            garage.field = baseline.clone();
            garage.driver = Some(player);
            garage.response_pages = cache_capacity.map(ActorResponsePages::new);
            sim.local_car = Some(garage.view());
            sim.garage = Some(Box::new(garage));
            sim.settings.tire_sampling = sampling;
            let mut trace = Vec::new();
            for (ticks, brake) in INPUT_ARCHIVE {
                for _ in 0..ticks {
                    let tick = trace.len() as u64 + 1;
                    // The test drives the existing weather operator at 30 Hz while
                    // normal Oxide owns the 120 Hz driver, tires, and field feedback.
                    if tick.is_multiple_of(4) {
                        sim.garage
                            .as_mut()
                            .unwrap()
                            .field
                            .step(4.0 * SIM_DT, &palette, weather);
                    }
                    let mut input = InputState {
                        s: brake,
                        ..Default::default()
                    };
                    assert!(sim.update_driving(SIM_DT, &mut input, &collider));
                    let garage = sim.garage.as_ref().unwrap();
                    let telemetry = garage.car.wheel_contact_telemetry();
                    let grip = garage
                        .car
                        .wheels
                        .each_ref()
                        .map(|wheel| wheel.causal_response.map(|response| response.mu_static));
                    let tire_force_n =
                        telemetry.map(|contact| contact.map(|sample| sample.tire_force_n));
                    assert_eq!(garage.view().tick, tick);
                    for sample in telemetry.iter().flatten() {
                        let p = sample.contact_point;
                        assert!(
                            mrsdaisy_road::surface_at(&collider, p.x, p.z).is_some(),
                            "contact outside the authored road on tick {tick}"
                        );
                    }
                    assert!(tire_force_n.iter().flatten().all(|force| force.is_finite()));
                    trace.push(Tick {
                        grip,
                        tire_force_n,
                        supports: garage.car.wheels.each_ref().map(|wheel| wheel.contacts),
                        speed_mps: garage.car.vel.with_y(0.0).length(),
                        slip_work_j: telemetry
                            .iter()
                            .flatten()
                            .map(|sample| sample.slip_work_j)
                            .sum(),
                        vehicle_digest: garage.car.digest(),
                        field_digest: garage.field.digest_fnv1a(),
                    });
                }
            }
            let receipt = sim
                .garage
                .as_ref()
                .unwrap()
                .response_pages
                .as_ref()
                .map(ActorResponsePages::receipt);
            (trace, receipt)
        };

        eprintln!(
            "phase,mode,ticks,seeded_ticks,loaded_ticks,ambient_c,surface_c,card,liquid,compaction,first_mu_fl,entry_speed_mps,final_speed_mps,slip_work_j,weather_digest,vehicle_digest,field_digest"
        );
        let phases = [("snow", -3.0), ("thaw", 12.0), ("refreeze", -18.0)].map(|(phase, ambient_temp_c)| {
            let weather = ResponseEnv { ambient_temp_c, humidity: 0.65, wind_speed_mps: 12.0, ..Default::default() };
            // The interval between drives is compressed to 80 environmental steps.
            if phase != "snow" {
                for _ in 0..WEATHER_TICKS {
                    weather_field.step(0.15, &palette, &weather);
                }
            }
            let state = *weather_field.get_cell(witness).expect("weather witness on authored road");
            let weather_digest = weather_field.digest_fnv1a();
            let runs = [
                CausalFootprintSampling::Center,
                CausalFootprintSampling::Uniform,
                CausalFootprintSampling::Gaussian,
            ].map(|mode| {
                let (trace, cache) = replay(mode, &weather_field, &weather, None);
                let (repeat, repeat_cache) = replay(mode, &weather_field, &weather, None);
                assert_eq!(trace, repeat);
                assert_eq!(cache, repeat_cache);
                if mode == CausalFootprintSampling::Gaussian {
                    let (uncached, empty) = replay(mode, &weather_field, &weather, Some(0));
                    assert_eq!(trace, uncached);
                    assert_eq!(empty, Some((0, 0, 0, 0, 0)));
                    let (hits, stream_ins, evictions, refreshes, resident_bytes) = cache.unwrap();
                    assert!(hits > 0 && stream_ins > 0 && resident_bytes <= 64 * 1024);
                    eprintln!("actor-pages,{phase},{hits},{stream_ins},{evictions},{refreshes},{resident_bytes}");
                } else {
                    assert!(cache.is_none());
                }
                let last = trace.last().unwrap();
                let work: f32 = trace.iter().map(|step| step.slip_work_j).sum();
                let seeded_ticks = trace.iter().filter(|step| step.grip.iter().any(Option::is_some)).count();
                let loaded_ticks = trace.iter().filter(|step| step.tire_force_n.iter().any(Option::is_some)).count();
                assert!(work.is_finite() && work > 0.0);
                assert!(last.speed_mps.is_finite());
                assert_ne!(last.field_digest, weather_digest);
                eprintln!(
                    "{phase},{mode:?},{},{seeded_ticks},{loaded_ticks},{ambient_temp_c},{},{},{},{},{},{ENTRY_SPEED_MPS},{},{work},{weather_digest},{},{}",
                    trace.len(), state.temperature_c(), state.response_palette_id(), state.liquid_fraction(),
                    state.compaction(), trace[0].grip[0].unwrap(), last.speed_mps, last.vehicle_digest, last.field_digest
                );
                assert_eq!(seeded_ticks, trace.len(), "seeded route coverage in {phase} {mode:?}");
                assert!(loaded_ticks >= trace.len() * 9 / 10, "loaded route coverage in {phase} {mode:?}");
                trace
            });
            assert_eq!(runs[0][0].supports, runs[1][0].supports);
            assert_eq!(runs[0][0].supports, runs[2][0].supports);
            assert_ne!(runs[0].last().unwrap().vehicle_digest, runs[2].last().unwrap().vehicle_digest);
            assert_ne!(runs[1].last().unwrap().vehicle_digest, runs[2].last().unwrap().vehicle_digest);
            (state, weather_digest, runs)
        });

        let [
            (snow, snow_digest, snow_runs),
            (thaw, thaw_digest, thaw_runs),
            (crust, crust_digest, crust_runs),
        ] = phases;
        assert_eq!(
            snow.response_palette_id(),
            ResponseCardId::PowderSnow.as_u16()
        );
        assert_eq!(
            thaw.response_palette_id(),
            ResponseCardId::WetSlush.as_u16()
        );
        assert_eq!(
            crust.response_palette_id(),
            ResponseCardId::WetSlush.as_u16()
        );
        assert!(thaw.temperature_c() > 0.0 && crust.temperature_c() < 0.0);
        assert!(
            thaw.liquid_fraction() > snow.liquid_fraction()
                && crust.liquid_fraction() < thaw.liquid_fraction()
        );
        assert!(crust.compaction() > thaw.compaction());
        assert_ne!(snow_digest, thaw_digest);
        assert_ne!(thaw_digest, crust_digest);
        assert_ne!(snow_runs[2][0].grip, thaw_runs[2][0].grip);
        assert_ne!(thaw_runs[2][0].grip, crust_runs[2][0].grip);
    }

    #[test]
    fn mounted_oxide_sandbox_automatically_connects_scene_services_once() {
        use oxide_mst::weather::WeatherKind;

        let archive_dir = find_oxide_mst_archive_dir().expect("mounted Oxide scene");
        let mut archive = OxideArchive::load_scene_from_dir(&archive_dir).unwrap();
        let map_id = MstMapId::MstProIsland;
        archive.preload_meshes_for_map(map_id);
        let heightfield = archive.get_or_load_heightfield(map_id).unwrap();
        let map = &archive.maps[map_id.json_key()];
        let collider = OxideCollisionWorld::from_map(map, heightfield, &archive.fpm_cache);
        let new_session = || {
            let mut sim = OxideSim::new(true, true, true).unwrap();
            sim.setup_for_map(map_id, map, &collider);
            let super::super::SurvivalPeer::Local { host, .. } = &mut sim.survival else {
                unreachable!()
            };
            host.set_test_weather(WeatherKind::Rain);
            sim
        };
        let mut automatic = new_session();
        automatic.settings.automatic_sandbox = true;
        let behaviors = automatic.sandbox_behaviors();
        assert_eq!(behaviors.tire_sampling, CausalFootprintSampling::Gaussian);
        assert!(behaviors.road_climate && behaviors.watershed_response);
        assert!(
            behaviors.waterfall_bank_wetting
                && behaviors.waterfall_rainbow
                && behaviors.impact_spray_rainbow
        );

        let mut manual = new_session();
        manual.settings.set_manual_sandbox(behaviors);
        // Watershed alone must use the same single spray source as both auto-enabled consumers.
        manual.settings.waterfall_bank_wetting = false;
        for _ in 0..48 {
            automatic.update_driving(SIM_DT, &mut InputState::default(), &collider);
            manual.update_driving(SIM_DT, &mut InputState::default(), &collider);
        }
        let live = automatic.garage.as_deref().unwrap();
        let reference = manual.garage.as_deref().unwrap();
        assert_eq!(
            live.causal_footprint_sampling(),
            CausalFootprintSampling::Gaussian
        );
        assert!(live.road_climate.is_some() && live.watershed.is_some());
        assert!(live.watershed_weather.is_some());
        let wet_volume = live.bank_wetting_volume_m3();
        let digest = live.bank_field_digest();
        assert!(wet_volume > 0.0 && live.bank_film().is_some());
        assert_eq!(digest, reference.bank_field_digest());
        assert_eq!(live.bank_film(), reference.bank_film());

        automatic.settings.automatic_sandbox = false;
        automatic.update_driving(1.0 / 30.0, &mut InputState::default(), &collider);
        let live = automatic.garage.as_deref().unwrap();
        assert_eq!(
            live.causal_footprint_sampling(),
            CausalFootprintSampling::Center
        );
        assert!(live.watershed_weather.is_none());
        assert_eq!(live.bank_wetting_volume_m3(), wet_volume);
        eprintln!(
            "Automatic Oxide connected Gaussian tires, road and inlet weather with {wet_volume:.9} m³ bank film at digest {digest:016x}"
        );
    }

    #[test]
    fn mounted_inlet_watershed_connects_spray_solar_drying_and_walk_input() {
        use oxide_mst::weather::WeatherKind;

        let archive_dir = find_oxide_mst_archive_dir().expect("mounted Oxide scene");
        let mut archive = OxideArchive::load_scene_from_dir(&archive_dir).unwrap();
        let map_id = MstMapId::MstProIsland;
        archive.preload_meshes_for_map(map_id);
        let heightfield = archive.get_or_load_heightfield(map_id).unwrap();
        let map = &archive.maps[map_id.json_key()];
        let collider = OxideCollisionWorld::from_map(map, heightfield, &archive.fpm_cache);
        let mut sim = OxideSim::new(true, true, true).unwrap();
        sim.setup_for_map(map_id, map, &collider);
        let super::super::SurvivalPeer::Local { host, .. } = &mut sim.survival else {
            unreachable!()
        };
        host.set_test_weather(WeatherKind::Clear);
        assert!(!sim.settings.watershed_response);
        sim.settings.watershed_response = true;
        for _ in 0..2900 {
            sim.update_driving(SIM_DT, &mut InputState::default(), &collider);
        }
        let garage = sim.garage.as_deref_mut().unwrap();
        let initial_water = garage.bank_wetting_volume_m3();
        let weather = garage.watershed_weather.expect("active local weather");
        let watershed = garage
            .watershed
            .as_mut()
            .expect("authored pine profile and inlet receivers");
        assert!(watershed.crown_count() >= 2);
        let exposure = &watershed.last_exposure;
        let absorbed = exposure
            .iter()
            .map(|row| row.absorbed_irradiance_w_m2)
            .sum::<f64>();
        let mut evaporated = 0.0_f64;
        let minimum = exposure
            .iter()
            .map(|row| row.canopy_transmittance)
            .fold(1.0, f64::min);
        let crown_minimum = watershed.minimum_crown_transmittance(&collider);
        let receiver_count = exposure.len();
        // Isolate the subsequent drying budget on the exact wet film created
        // above. The same tick adapter continues without an active spray source.
        let elapsed = (1..=90_000)
            .find(|_| {
                if let Some(receipts) =
                    watershed.advance(&mut garage.field, &garage.palette, &weather)
                {
                    evaporated += receipts.iter().map(|row| row.evaporated_m3).sum::<f64>();
                }
                evaporated > 0.0
            })
            .expect("finite solar input eventually crosses film precision");
        assert!(
            absorbed > 0.0 && crown_minimum < 0.99,
            "{receiver_count} inlet receivers, transmission {minimum:.6}, crown transmission {crown_minimum:.6}, absorbed {absorbed:.6}"
        );
        assert!((initial_water - garage.bank_wetting_volume_m3() - evaporated).abs() < 1e-12);
        assert!(
            garage
                .bank_film()
                .unwrap()
                .pixels
                .iter()
                .filter(|&&p| p > 0)
                .count()
                > 8
        );
        let footing = garage.bank_footing().unwrap();
        let world = avatar::World {
            collision: &collider,
            pieces: &[],
            map: MstMapId::MstProIsland,
            reference_y: 0.0,
        };
        let (scale, start) = footing
            .wetting
            .receivers()
            .iter()
            .filter_map(|&coord| {
                let p = garage.field.cell_center(coord);
                let p = p.with_y(collider.heightfield.sample_height(p.x, p.z)?);
                if world.normal(p.x, p.z).y < 0.68
                    || world.blocked_span(p, 0.32, 1.50)
                    || p.y < collider.water_level_y + 0.11
                {
                    return None;
                }
                Some((footing.acceleration_scale(&world, p, Vec3::ZERO), p))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .expect("walkable bank receiver");
        assert!(scale < 0.99, "mounted foot acceleration scale {scale}");

        // Normal local F5 travel retains the lookout and makes the verified
        // water-facing bank available only while Watershed Response is enabled.
        let poi_count = super::super::ISLAND_POIS.len();
        sim.poi_idx = poi_count - 2;
        sim.warp_next_poi(&collider);
        assert_eq!(sim.poi_idx, poi_count - 1);
        sim.warp_next_poi(&collider);
        assert_eq!(sim.poi_idx, poi_count);
        let start_delta = (sim.player_pos - start).length();
        assert!(
            start_delta < 1e-4,
            "Waterfall Bank landing is not on verified footing: {start_delta} m"
        );
        let start = sim.player_pos;
        assert!(
            water::locomotion_water(&collider, start)
                .is_none_or(|water| water.surface_height < start.y)
        );
        sim.settings.watershed_response = false;
        sim.warp_next_poi(&collider);
        assert_eq!(sim.poi_idx, 0);

        let mut walk = |enabled| {
            sim.settings.watershed_response = enabled;
            sim.player_pos = start;
            sim.player_vel = Vec3::ZERO;
            sim.player_yaw = 0.0;
            sim.cam_yaw = 0.0;
            sim.grounded = true;
            sim.swimming = false;
            sim.avatar.reset_pose(start, 0.0);
            for _ in 0..12 {
                sim.step(
                    SIM_DT,
                    &mut InputState {
                        w: true,
                        ..Default::default()
                    },
                    &collider,
                );
            }
            (sim.player_pos, sim.player_vel)
        };
        let (dry_pos, dry_vel) = walk(false);
        let (wet_pos, wet_vel) = walk(true);
        let dry_speed = dry_vel.with_y(0.0).length();
        let wet_speed = wet_vel.with_y(0.0).length();
        assert!(
            dry_speed > wet_speed && dry_pos != wet_pos,
            "dry {dry_pos:?} {dry_vel:?}, wet {wet_pos:?} {wet_vel:?}"
        );
        eprintln!(
            "mounted watershed: {} optical receivers, inlet/crown transmission {minimum:.6}/{crown_minimum:.6}, \
             evaporation {evaporated:.9} m³ after {elapsed} no-spray ticks, foot scale {scale:.6}, dry/wet speeds \
             {dry_speed:.6}/{wet_speed:.6} m/s along the same input from {start:?}",
            receiver_count,
        );
    }

    #[test]
    fn mounted_timber_camp_road_climate_uses_native_local_weather() {
        use bevy_math::Mat4;
        use oxide_mst::weather::WeatherKind;

        const TICKS: u64 = 360;
        let (mut sim, mut collider, entry_car, anchor) = mount_timber_camp();
        let player = sim.local_player_id().unwrap();
        let seed = WorldField::new(0.8);
        let exposed = RoadClimate::new(&collider, &seed);
        let witness = exposed
            .receivers()
            .min_by(|a, b| {
                seed.cell_center(*a)
                    .distance_squared(anchor)
                    .total_cmp(&seed.cell_center(*b).distance_squared(anchor))
            })
            .expect("authored pavement near front wheel");
        let roofed = exposed
            .receivers()
            .max_by(|a, b| {
                seed.cell_center(*a)
                    .distance_squared(anchor)
                    .total_cmp(&seed.cell_center(*b).distance_squared(anchor))
            })
            .unwrap();
        let roof = seed.cell_center(roofed) + Vec3::Y * 2.5;
        OxideCollisionWorld::push_world_tri(
            [
                roof + Vec3::new(-0.32, 0.0, -0.32),
                roof + Vec3::new(-0.32, 0.0, 0.32),
                roof + Vec3::new(0.32, 0.0, 0.0),
            ],
            Mat4::IDENTITY,
            false,
            super::super::audio::SurfaceKind::Wood,
            &mut collider.tris,
            &mut collider.normals,
            &mut collider.tri_surfaces,
            &mut collider.grid,
            &mut collider.large_tris,
        );
        assert!(
            !RoadClimate::new(&collider, &seed)
                .receivers()
                .any(|coord| coord == roofed)
        );
        let deck = seed.world_to_cell(roof);
        let lower = FieldCellCoord {
            y: witness.y - 4,
            ..witness
        };
        let unrelated = FieldCellCoord {
            x: witness.x + 30,
            ..witness
        };
        let foreign = exposed
            .receivers()
            .filter(|&coord| coord != roofed && coord != witness)
            .max_by(|a, b| {
                seed.cell_center(*a)
                    .distance_squared(anchor)
                    .total_cmp(&seed.cell_center(*b).distance_squared(anchor))
            })
            .unwrap();
        let sentinels = [roofed, deck, lower, unrelated, foreign];
        let mut sentinel = WorldFieldCell32::with_card(ResponseCardId::PowderSnow, -3.0);
        sentinel.set_active_tier(ActiveTier::Hz30);

        let mut run = |enabled, kind| {
            let super::super::SurvivalPeer::Local { host, .. } = &mut sim.survival else {
                unreachable!()
            };
            host.set_test_weather(kind);
            sim.settings.road_climate = enabled;
            sim.settings.tire_sampling = CausalFootprintSampling::Gaussian;
            let mut parked = entry_car.clone();
            parked.vel = Vec3::ZERO;
            parked.ang = Vec3::ZERO;
            for wheel in &mut parked.wheels {
                wheel.omega = 0.0;
            }
            let mut garage = Garage::from_car(parked);
            for coord in sentinels {
                garage.field.set_cell(coord, sentinel);
            }
            sim.local_car = Some(garage.view());
            sim.garage = Some(Box::new(garage));
            for _ in 0..TICKS {
                sim.update_driving(SIM_DT, &mut InputState::default(), &collider);
            }
            let garage = sim.garage.as_mut().unwrap();
            let surface = garage.field.get_cell(witness).copied();
            let climate_ticks = garage.field.tick_count;
            for coord in sentinels {
                assert_eq!(garage.field.get_cell(coord), Some(&sentinel));
            }
            garage.car = entry_car.clone();
            garage.driver = Some(player);
            sim.local_car = Some(garage.view());
            let mut brake = InputState {
                s: true,
                ..Default::default()
            };
            assert!(sim.update_driving(SIM_DT, &mut brake, &collider));
            let garage = sim.garage.as_ref().unwrap();
            let response = garage.car.wheels[0]
                .causal_response
                .map(|tire| tire.mu_static);
            (
                surface,
                climate_ticks,
                response,
                garage.field.digest_fnv1a(),
            )
        };

        let baseline = run(false, WeatherKind::Rain);
        let clear = run(true, WeatherKind::Clear);
        let rain = run(true, WeatherKind::Rain);
        assert_eq!(baseline.0, None);
        assert_eq!(baseline.1, 0);
        assert_eq!(clear.1, TICKS / 4);
        assert_eq!(rain.1, TICKS / 4);
        let clear_cell = clear.0.expect("clear weather seeds owned pavement");
        let rain_cell = rain.0.expect("rain weather updates owned pavement");
        assert_eq!(
            rain_cell.response_palette_id(),
            ResponseCardId::Granite.as_u16()
        );
        assert!(rain_cell.moisture() > clear_cell.moisture());
        assert!(rain_cell.temperature_c() < clear_cell.temperature_c());
        assert!(rain.2.unwrap() < clear.2.unwrap());
        assert_eq!(rain, run(true, WeatherKind::Rain));
        sim.settings.road_climate = false;
        for _ in 0..4 {
            sim.update_driving(SIM_DT, &mut InputState::default(), &collider);
        }
        let disabled_field = &sim.garage.as_ref().unwrap().field;
        assert_eq!(disabled_field.tick_count, rain.1);
        assert!(disabled_field.get_cell(witness).is_some());
        eprintln!(
            "Timber Camp native road climate: clear {:.3} C, moisture {:.4}, mu {:.4}, digest {}, rain {:.3} C, moisture {:.4}, mu {:.4}, digest {}",
            clear_cell.temperature_c(),
            clear_cell.moisture(),
            clear.2.unwrap(),
            clear.3,
            rain_cell.temperature_c(),
            rain_cell.moisture(),
            rain.2.unwrap(),
            rain.3,
        );
    }

    #[test]
    fn solved_causal_tire_sound_is_repeatable_and_silent_when_unloaded() {
        use crate::oxide_mst_view::audio::OxideAudioEngine;
        use foreplay_core::causal_field::FieldCellCoord;

        let world = Wall { rear: false };
        let mut settled = Vehicle::with_spec(
            VehicleArchetype::ApexGT,
            spec(false),
            Vec3::ZERO,
            0.0,
            &world,
        );
        for _ in 0..120 {
            settled.step_120hz(&VehicleInput::default(), &world);
        }
        let dry = WorldFieldCell32::with_card(ResponseCardId::Granite, 12.0);
        let mut wet = dry;
        wet.set_moisture(0.9);
        wet.set_liquid_fraction(0.85);
        wet.set_water_depth_m(0.09);
        let brake = VehicleInput {
            brake: 1.0,
            ..Default::default()
        };

        let solve = |cell| {
            let mut garage = Garage::from_car(settled.clone());
            for x in -3..=3 {
                for z in -3..=3 {
                    garage.field.set_cell(FieldCellCoord { x, y: 0, z }, cell);
                }
            }
            garage.car.occupied = true;
            garage.car.vel = Vec3::Z * 8.0;
            for wheel in &mut garage.car.wheels {
                wheel.omega = 8.0 / garage.car.spec.wheel_radius_m;
            }
            garage
                .car
                .set_causal_footprint_sampling(CausalFootprintSampling::Gaussian);
            garage
                .car
                .step_120hz_causal(&brake, &world, &mut garage.field, &garage.palette);
            garage
        };
        let run = |contacts, repeated_update| {
            let audio = OxideAudioEngine::headless(None, false);
            let mut before = [[1.0; 2]; 16];
            audio.mix_frames(&mut before);
            assert_eq!(before, [[0.0; 2]; 16]);
            let mut frames = [[0.0; 2]; 512];
            audio.set_tire_scrapes(contacts);
            let (first, second) = frames.split_at_mut(256);
            audio.mix_frames(first);
            if repeated_update {
                audio.set_tire_scrapes(contacts);
            }
            audio.mix_frames(second);
            assert_eq!(
                audio.stats().triggered_count,
                0,
                "continuous sound adds no one-shots"
            );
            (audio, frames)
        };

        let dry_frame = solve(dry).tire_contact_frame();
        let mut wet_garage = solve(wet);
        let wet_frame = wet_garage.tire_contact_frame();
        let dry_contacts = dry_frame.scrapes();
        let wet_contacts = wet_frame.scrapes();
        assert!(dry_contacts.iter().all(Option::is_some));
        assert!(wet_contacts.iter().all(Option::is_some));
        let (_, dry_frames) = run(dry_contacts, false);
        let (audio, wet_frames) = run(wet_contacts, false);
        assert_eq!(wet_frames, run(wet_contacts, true).1);
        for frames in [dry_frames, wet_frames] {
            assert!(frames.iter().flatten().all(|sample| sample.is_finite()));
            assert!(frames.iter().flatten().any(|sample| sample.abs() > 1e-5));
        }
        assert_ne!(dry_frames, wet_frames);

        let dry_rumble = dry_frame.rumble(2);
        let wet_rumble = wet_frame.rumble(2);
        for effect in [dry_rumble, wet_rumble] {
            assert!((0.0..=1.0).contains(&effect.strong_magnitude));
            assert!((0.0..=1.0).contains(&effect.weak_magnitude));
            assert_eq!(effect.duration_ms, (SIM_DT * 1_000.0).ceil() as u32);
        }
        assert_ne!(dry_rumble, wet_rumble);
        let low_band_share = |effect: foreplay_platform::RumbleEffect| {
            effect.strong_magnitude / (effect.weak_magnitude + effect.strong_magnitude)
        };
        assert!(low_band_share(wet_rumble) > low_band_share(dry_rumble));
        let mut bridge = foreplay_platform::GilrsGamepadBridge::new_virtual();
        bridge.queue_rumble(wet_rumble);
        assert_eq!(bridge.pop_rumble(), Some(wet_rumble));
        assert_eq!(bridge.pending_rumble_count(), 0);

        wet_garage.car.pos.y += 15.0;
        wet_garage.car.step_120hz_causal(
            &brake,
            &world,
            &mut wet_garage.field,
            &wet_garage.palette,
        );
        let unloaded = wet_garage.tire_contact_frame();
        assert_eq!(unloaded.scrapes(), [None; 4]);
        assert_eq!(
            unloaded.rumble(2),
            foreplay_platform::RumbleEffect::new(2, 0.0, 0.0, 0)
        );
        audio.set_tire_scrapes(unloaded.scrapes());
        let mut silence = [[1.0; 2]; 64];
        audio.mix_frames(&mut silence);
        assert_eq!(silence, [[0.0; 2]; 64]);
        eprintln!(
            "Causal tire rumble trace: dry {dry_rumble:?}, wet {wet_rumble:?}, unloaded {:?}",
            unloaded.rumble(2)
        );
    }

    #[test]
    fn opposing_severe_impacts_release_the_matching_lid_axle_and_suspension() {
        for (rear, lid, axle, first) in [
            (false, PartKind::Hood, Assembly::FrontAxle, 0_usize),
            (true, PartKind::Trunk, Assembly::RearAxle, 2_usize),
        ] {
            let world = Wall { rear };
            let mut garage = Garage::from_car(Vehicle::with_spec(
                VehicleArchetype::ApexGT,
                spec(false),
                Vec3::ZERO,
                0.0,
                &world,
            ));
            for _ in 0..120 {
                garage.car.step_120hz(&VehicleInput::default(), &world);
            }
            garage.car.vel.z = if rear { -34.0 } else { 34.0 };
            for _ in 0..90 {
                garage.car.step_120hz(&VehicleInput::default(), &world);
                garage.release_assemblies();
                if garage.car.damage.detached(lid)
                    && garage.assemblies.iter().any(|(a, ..)| *a == axle)
                {
                    break;
                }
            }
            assert!(
                garage.car.damage.detached(lid),
                "{lid:?} stayed on with zones {:?}",
                garage.car.damage.zones
            );
            assert!(
                garage.assemblies.iter().any(|(a, ..)| *a == axle),
                "{axle:?} stayed on with zones {:?}",
                garage.car.damage.zones
            );
            for corner in [first, first + 1] {
                assert!(!garage.car.wheels[corner].attached);
                assert!(
                    garage
                        .assemblies
                        .iter()
                        .any(|(a, ..)| *a == Assembly::Suspension(corner as u8))
                );
            }
            let snap = garage.view();
            assert!(
                snap.drops
                    .iter()
                    .any(|p| p.id == lid.index() as u8 && p.assembly.is_none())
            );
            assert_eq!(
                snap.drops
                    .iter()
                    .filter(|p| p.assembly == Some(axle))
                    .count(),
                1
            );
            let encoded = serde_json::to_vec(&snap).unwrap();
            let received: View = serde_json::from_slice(&encoded).unwrap();
            assert_eq!(snap, received);
        }
    }
}
