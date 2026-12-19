// SPDX-License-Identifier: MPL-2.0

use super::{MstMapId, OxideCollisionWorld, PlacedStructure, avatar, mrsdaisy_road, water};
use bevy_math::{Quat, Vec2, Vec3};
use foreplay_audio::modal_graph::{AudioMaterialSurface, CausalScrapeContact, CausalScrapeMaterial};
use foreplay_core::causal_field::{ResponseCardId, ResponsePalette, WorldField, WorldFieldCell32};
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

mod model;
pub(super) use model::Art;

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
    bank_wetting: Option<water::WaterfallWetting>,
    bank_film: Option<water::BankFilmTile>,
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
    pub(super) fn bank_film(&self) -> Option<&water::BankFilmTile> {
        self.bank_film.as_ref()
    }

    #[cfg(test)]
    pub(super) fn bank_field_digest(&self) -> u64 {
        self.field.digest_fnv1a()
    }

    #[cfg(test)]
    pub(super) fn bank_wetting_volume_m3(&self) -> f64 {
        self.bank_wetting.as_ref().map_or(0.0, |_| {
            let area_m2 = f64::from(self.field.cell_size_m).powi(2);
            self.field.chunks.values().flat_map(|chunk| &chunk.cells)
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
                _ => ResponseCardId::from_u16(response.card_id)
                    .map_or(AudioMaterialSurface::Stone, AudioMaterialSurface::from_response_card_id),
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
    pub(super) fn stage_impact(&mut self, collision: &OxideCollisionWorld, at: Vec3, yaw: f32, speed: f32) {
        let driver = self.driver;
        let epoch = self.epoch.wrapping_add(1);
        let tick = self.tick;
        let world = World::new(collision, &[], at.y);
        let mut car = Self::build(at, yaw, false, &world);
        let parked = VehicleInput::default();
        for _ in 0..42 { car.step_120hz(&parked, &world); }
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
            field: WorldField::new(0.8),
            bank_wetting: None,
            bank_film: None,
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
    ) {
        self.car.set_causal_footprint_sampling(tire_sampling);
        self.input_age += dt;
        self.remainder += dt.clamp(0., 0.1);
        while self.remainder >= SIM_DT {
            self.remainder -= SIM_DT;
            self.tick += 1;
            if waterfall_bank_wetting && self.tick.is_multiple_of(BANK_WETTING_PERIOD_TICKS) {
                let source = self.bank_wetting.get_or_insert_with(|| water::WaterfallWetting::new(collision, &self.field));
                source.step(&mut self.field, SIM_DT * BANK_WETTING_PERIOD_TICKS as f32);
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
            self.car
                .step_120hz_causal(&input, &world, &mut self.field, &self.palette);
            if self.tick.is_multiple_of(BANK_WETTING_PERIOD_TICKS) && let Some(source) = &self.bank_wetting {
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

struct World<'a>(avatar::World<'a>);
impl<'a> World<'a> {
    fn new(
        collision: &'a OxideCollisionWorld,
        pieces: &'a [PlacedStructure],
        reference_y: f32,
    ) -> Self {
        Self(avatar::World {
            collision,
            pieces,
            map: MstMapId::MstProIsland,
            reference_y,
        })
    }
}
impl WorldQuery for World<'_> {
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

    #[test]
    fn mounted_timber_camp_freeze_thaw_uses_the_fast_lateral_footprint() {
        use crate::oxide_mst_view::{InputState, OxideArchive, OxideSim, find_oxide_mst_archive_dir};
        use foreplay_core::causal_field::FieldCellCoord;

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
        let player = sim.local_player_id().unwrap();
        let mut car = Garage::build(spawn, yaw, false, &world);
        for _ in 0..96 {
            car.step_120hz(&VehicleInput::default(), &world);
        }

        let seed_field = WorldField::new(0.1);
        let hub = car.pos + car.rot * car.wheels[0].hub_rest;
        let anchor_cell = seed_field.world_to_cell(hub);
        let anchor = seed_field.cell_center(anchor_cell);
        car.pos += Vec3::new(anchor.x - hub.x, 0.0, anchor.z - hub.z);
        let forward = car.forward().with_y(0.0).normalize_or(Vec3::Z);
        let lateral = Vec3::new(-forward.z, 0.0, forward.x);
        car.occupied = true;
        car.vel = forward * 18.0;
        for wheel in &mut car.wheels {
            wheel.omega = 18.0 / car.spec.wheel_radius_m;
        }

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
                    let cell = if (p - anchor).dot(lateral) > 0.035 { shoulder } else { dry };
                    garage.field.set_cell(coord, cell);
                }
            }
            sim.local_car = Some(garage.view());
            sim.garage = Some(Box::new(garage));
            sim.settings.tire_sampling = sampling;
            let mut input = InputState { s: true, ..Default::default() };
            assert!(sim.update_driving(SIM_DT, &mut input, &collider));
            let garage = sim.garage.as_ref().unwrap();
            let feedback = sim.tire_feedback_trace.expect("routed local contact frame");
            assert_eq!(feedback.tick, garage.view().tick);
            assert!(feedback.scrapes().iter().any(Option::is_some));
            let rumble = feedback.rumble(0);
            assert!(rumble.weak_magnitude > 0.0 && rumble.strong_magnitude > 0.0);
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
        eprintln!("Timber Camp at 18 m/s: center {center:?}; uniform {uniform:?}; gaussian {gaussian:?}; refrozen {frozen:?}");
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
    fn solved_causal_tire_sound_is_repeatable_and_silent_when_unloaded() {
        use crate::oxide_mst_view::audio::OxideAudioEngine;
        use foreplay_core::causal_field::FieldCellCoord;

        let world = Wall { rear: false };
        let mut settled = Vehicle::with_spec(VehicleArchetype::ApexGT, spec(false), Vec3::ZERO, 0.0, &world);
        for _ in 0..120 {
            settled.step_120hz(&VehicleInput::default(), &world);
        }
        let dry = WorldFieldCell32::with_card(ResponseCardId::Granite, 12.0);
        let mut wet = dry;
        wet.set_moisture(0.9);
        wet.set_liquid_fraction(0.85);
        wet.set_water_depth_m(0.09);
        let brake = VehicleInput { brake: 1.0, ..Default::default() };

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
            garage.car.set_causal_footprint_sampling(CausalFootprintSampling::Gaussian);
            garage.car.step_120hz_causal(&brake, &world, &mut garage.field, &garage.palette);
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
            assert_eq!(audio.stats().triggered_count, 0, "continuous sound adds no one-shots");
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
        wet_garage.car.step_120hz_causal(&brake, &world, &mut wet_garage.field, &wet_garage.palette);
        let unloaded = wet_garage.tire_contact_frame();
        assert_eq!(unloaded.scrapes(), [None; 4]);
        assert_eq!(unloaded.rumble(2), foreplay_platform::RumbleEffect::new(2, 0.0, 0.0, 0));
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
