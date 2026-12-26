//! Geographic Bay of Kotor showcase on the Foreplay play runner.
mod cast;
mod contact;
mod geo;
mod harbour;
mod interiors;
mod islands;
mod scenery;
mod traversal;
mod world;

use self::cast::{BayCast, CastPlacement, DONOR_COUNT};
use self::geo::{Geography, at, xz};
use self::harbour::Harbour;
use self::interiors::{InteriorKind, InteriorPortal, InteriorSet};
use self::traversal::{FootFeedback, FootRig, FootView};
use self::world::BayWorld;
use crate::kotor_assets;
use crate::launch::LaunchOptions;
use crate::play::app::{PlayScript, WindowConfig, bench, run_script, run_window};
use crate::play::audio::GameAudio;
use crate::play::causal::CausalFields;
use crate::play::drive::{Garage, react::DriveReact};
use crate::play::hero::Hero;
use crate::play::traffic::Traffic;
use crate::play::{Game, HudText, OverlayPass, PlayFrame, PlayInput};
use crate::render::{Env, Renderer, View};
use crate::scene::Scene;
use bevy_math::{Quat, Vec2, Vec3};
use foreplay_audio::{EngineTelemetry, IslandAmbience, IslandSound, StepSurface};

use foreplay_gameplay::neptune_water::{NeptuneWater, OceanCascade6};
use foreplay_gameplay::oxide_body::OxideBody;
use foreplay_gameplay::{Avatar, SIM_DT, VehicleEvent, VehicleInput, WorldQuery};
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Clone, Copy)]
struct Stop {
    key: &'static str,
    name: &'static str,
    lat: f64,
    lon: f64,
    driving: bool,
}

const STOPS: &[Stop] = &[
    Stop {
        key: "old-town",
        name: "Kotor Old Town",
        lat: 42.42463,
        lon: 18.77004,
        driving: false,
    },
    Stop {
        key: "citadel",
        name: "San Giovanni ascent",
        lat: 42.42584,
        lon: 18.77205,
        driving: false,
    },
    Stop {
        key: "mall",
        name: "Shopping Centre Kamelija",
        lat: 42.42762,
        lon: 18.76997,
        driving: false,
    },
    Stop {
        key: "kotor-road",
        name: "Kotor waterfront",
        lat: 42.42564,
        lon: 18.76944,
        driving: true,
    },
    Stop {
        key: "muo",
        name: "Muo",
        lat: 42.43038,
        lon: 18.75733,
        driving: true,
    },
    Stop {
        key: "prcanj",
        name: "Prčanj",
        lat: 42.44885,
        lon: 18.75278,
        driving: true,
    },
    Stop {
        key: "markov-rt",
        name: "Markov Rt",
        lat: 42.46367,
        lon: 18.73562,
        driving: true,
    },
    Stop {
        key: "stoliv",
        name: "Donji Stoliv",
        lat: 42.47220,
        lon: 18.70956,
        driving: true,
    },
    Stop {
        key: "lepetane",
        name: "Lepetane",
        lat: 42.46573,
        lon: 18.68571,
        driving: true,
    },
    Stop {
        key: "tivat",
        name: "Tivat",
        lat: 42.43038,
        lon: 18.69881,
        driving: true,
    },
    Stop {
        key: "dobrota",
        name: "Dobrota",
        lat: 42.45624,
        lon: 18.76696,
        driving: true,
    },
    Stop {
        key: "ljuta",
        name: "Ljuta",
        lat: 42.48025,
        lon: 18.76388,
        driving: true,
    },
    Stop {
        key: "orahovac",
        name: "Orahovac",
        lat: 42.49151,
        lon: 18.75918,
        driving: true,
    },
    Stop {
        key: "perast",
        name: "Perast",
        lat: 42.48627,
        lon: 18.69886,
        driving: true,
    },
    Stop {
        key: "mountain",
        name: "Fort Vrmac",
        lat: 42.42107,
        lon: 18.74950,
        driving: false,
    },
    Stop {
        key: "lovcen",
        name: "Lovćen approach",
        lat: 42.40087,
        lon: 18.78283,
        driving: true,
    },
];

#[derive(Clone, Copy)]
enum Position {
    Outside,
    Inside(usize),
}

struct BayGame {
    world: BayWorld,
    interior: InteriorSet,
    position: Position,
    sea: OceanCascade6,
    avatar: Avatar,
    oxide: OxideBody,
    traversal: FootRig,
    foot_feedback: FootFeedback,
    harbour: Harbour,
    hero: Hero,
    garage: Garage,
    traffic: Traffic,
    cast: BayCast,
    cast_error: Option<String>,
    causal: CausalFields,
    drive_fx: DriveReact,
    audio: GameAudio,
    active_car: Option<usize>,
    first_person: bool,
    roadside_camera: bool,
    roll: f32,
    skid_marks: Vec<crate::render::GroundStamp>,
    mark_tick: f32,
    yaw: f32,
    pitch: f32,
    last: PlayInput,
}

impl BayGame {
    fn new(
        world: BayWorld,
        interior: InteriorSet,
        geo: &Geography,
        stop: Stop,
        causal: CausalFields,
        special: Option<&str>,
    ) -> Result<Self, String> {
        let seed = geo.project(stop.lat, stop.lon);
        let mut start = world
            .spawn_near(seed, stop.driving)
            .ok_or("No safe Kotor spawn near the stop")?;
        let road = world
            .spawn_near(seed, true)
            .ok_or("No public vehicle lane near the Kotor spawn")?;
        if stop.key == "mall"
            && let Some(portal) = (0..)
                .map_while(|i| interior.portal(i))
                .find(|portal| portal.kind == InteriorKind::Mall)
        {
            start = (portal.threshold, portal.facing + std::f32::consts::PI);
        }
        let fwd = Vec2::new(road.1.sin(), road.1.cos());
        let second = world
            .spawn_near(xz(road.0) + fwd * 27.0, true)
            .ok_or("No second RainGame parking spot")?;
        let third = world
            .spawn_near(xz(road.0) - fwd * 38.0, true)
            .ok_or("No Transporter parking spot")?;
        let sea = OceanCascade6::calm_coastal(0.0);
        let water = NeptuneWater::new(&world, &sea);
        let mut garage = kotor_assets::garage(&water, [road, second, third])?;
        let active_car = stop.driving.then_some(0);
        let range_point = geo.project(42.4146567, 18.7315816);
        let traversal = FootRig::new(
            &water,
            at(range_point, world.height(range_point.x, range_point.y)),
        );
        let harbour = Harbour::load()?;
        start = match special {
            Some("range") => traversal.range_spawn(),
            Some("perast-quay") => Harbour::landing_spawn(0),
            Some("island-rocks") => Harbour::landing_spawn(1),
            Some("island-st-george") => Harbour::landing_spawn(2),
            Some("kotor-marina") => Harbour::landing_spawn(3),
            _ => start,
        };
        let mut avatar = Avatar::new(start.0, start.1);
        if let Some(index) = active_car {
            avatar.enter_vehicle();
            garage.cars[index].occupied = true;
        }
        let mut traffic = world.traffic(geo, xz(road.0));
        traffic.spawn(&mut garage, &water, start.0);
        let placements = cast_placements(&world, &interior, geo)?;
        Ok(Self {
            world,
            interior,
            position: Position::Outside,
            sea,
            avatar,
            oxide: OxideBody::new().map_err(|e| format!("Kotor Bay Oxide body: {e:?}"))?,
            hero: kotor_assets::hero()?,
            traversal,
            foot_feedback: FootFeedback::default(),
            harbour,
            garage,
            traffic,
            cast: BayCast::new(placements)?,
            cast_error: None,
            causal,
            audio: GameAudio::new(),
            drive_fx: DriveReact::new(crate::play::smash::Smash::empty()),
            active_car,
            first_person: true,
            roadside_camera: false,
            roll: 0.0,
            skid_marks: Vec::new(),
            mark_tick: 0.0,
            yaw: if stop.driving { 0.0 } else { start.1 },
            pitch: 0.0,
            last: PlayInput::default(),
        })
    }

    fn enter(&mut self, index: usize) {
        if let Some(room) = self.interior.room(index) {
            let (feet, yaw) = room.spawn();
            self.avatar.exit_vehicle(feet, yaw, Vec3::ZERO);
            self.position = Position::Inside(index);
            self.yaw = yaw;
            self.pitch = 0.0;
        }
    }

    fn exit(&mut self, index: usize) {
        if let Some(portal) = self.interior.portal(index) {
            self.avatar
                .exit_vehicle(portal.threshold, portal.facing, Vec3::ZERO);
            self.position = Position::Outside;
            self.yaw = portal.facing;
            self.pitch = 0.0;
        }
    }

    fn use_door(&mut self) {
        if self.active_car.is_some() || self.harbour.is_aboard() {
            return;
        }
        match self.position {
            Position::Outside => {
                if let Some(index) = self.interior.nearest_portal(self.avatar.pos, 1.7) {
                    self.enter(index);
                }
            }
            Position::Inside(index) => {
                if self
                    .interior
                    .room(index)
                    .is_some_and(|room| room.near_exit(self.avatar.pos))
                {
                    self.exit(index);
                }
            }
        }
    }

    fn use_vehicle(&mut self) {
        if !matches!(self.position, Position::Outside) {
            return;
        }
        if self.harbour.is_aboard() {
            if let Some((feet, yaw)) = self.harbour.leave(&self.world) {
                self.avatar.exit_vehicle(feet, yaw, Vec3::ZERO);
                self.yaw = yaw;
                self.pitch = 0.0;
            }
            return;
        }
        if self.active_car.is_none() && self.harbour.board(self.avatar.pos) {
            self.avatar.enter_vehicle();
            self.yaw = 0.0;
            self.pitch = 0.0;
            self.foot_feedback = FootFeedback::default();
            return;
        }
        let world = NeptuneWater::new(&self.world, &self.sea);
        if let Some(index) = self.active_car {
            let car = &self.garage.cars[index];
            if car.speed_kmh() >= 2.0 {
                return;
            }
            let side = car.rot * Vec3::X * (car.spec.half_extents[0] + 0.7);
            for candidate in [car.exit_point(), car.pos - side] {
                let p = at(xz(candidate), world.ground_below(candidate));
                if !world.blocked_span(p, 0.30, 1.8) && world.water_at(p, 0.0).is_none() {
                    let yaw = car.yaw();
                    self.avatar.exit_vehicle(p, yaw, Vec3::ZERO);
                    self.garage.cars[index].occupied = false;
                    self.active_car = None;
                    self.yaw = yaw;
                    break;
                }
            }
        } else if let Some(index) = self.garage.nearest_enterable(self.avatar.pos) {
            self.avatar.enter_vehicle();
            self.garage.cars[index].occupied = true;
            self.active_car = Some(index);
            self.yaw = 0.0;
            self.pitch = 0.0;
        }
    }

    fn camera(&self, t: f32) -> View {
        let (eye, target, fov_deg) = if let Some((pos, rot, speed)) = self.harbour.camera_anchor() {
            let forward = rot * Vec3::Z;
            if self.first_person {
                let eye = pos + rot * Vec3::new(0.19, 2.28, -0.28);
                let gaze = Quat::from_rotation_y(self.yaw) * forward;
                (
                    eye,
                    eye + (gaze + Vec3::Y * self.pitch.tan()) * 22.0,
                    67.0 + speed * 0.28,
                )
            } else {
                let pivot = pos + Vec3::Y * 1.65;
                let eye = camera_clear(&self.world, pivot, pos - forward * 9.2 + Vec3::Y * 4.0);
                (eye, pivot + forward * 5.0, 57.0 + speed * 0.38)
            }
        } else if let Some(index) = self.active_car {
            let car = &self.garage.cars[index];
            if self.first_person {
                let eye = car.seat_eye() + car.forward() * 0.49 + car.up() * 0.165
                    - car.rot * Vec3::X * 0.13;
                let forward = Quat::from_rotation_y(self.yaw)
                    * (car
                        .forward()
                        .lerp(Vec3::new(car.forward().x, 0.0, car.forward().z), 0.50)
                        + Vec3::Y * (self.pitch - 0.055).tan())
                    .normalize_or(car.forward());
                (
                    eye,
                    eye + forward * 20.0,
                    64.0 + (car.speed_kmh() * 0.055).min(7.0),
                )
            } else if self.roadside_camera {
                let fwd = car.forward();
                let flank = car.rot * Vec3::X;
                let pivot = car.pos + Vec3::Y * 0.58;
                let wanted = pivot - fwd * 3.45 - flank * 1.65 + Vec3::Y * 0.28;
                (
                    camera_clear(&self.world, pivot, wanted),
                    pivot + fwd * 6.9 + Vec3::Y * 0.30,
                    76.0,
                )
            } else {
                let chase = car.chase_camera();
                let pivot = car.pos + Vec3::Y * 0.85;
                (
                    camera_clear(&self.world, pivot, chase.eye),
                    chase.target,
                    chase.fov_deg,
                )
            }
        } else {
            let d = Vec3::new(
                self.yaw.sin() * self.pitch.cos(),
                self.pitch.sin(),
                self.yaw.cos() * self.pitch.cos(),
            );
            let eye = self.traversal.eye(&self.avatar);
            let speed = self.avatar.anim().speed;
            let air = matches!(
                self.avatar.mode,
                foreplay_gameplay::AvatarMode::Wingsuit
                    | foreplay_gameplay::AvatarMode::Parachute
                    | foreplay_gameplay::AvatarMode::Jetpack
            );
            let fov = (66.0
                + if air {
                    (speed * 0.44).min(13.0)
                } else {
                    speed.min(7.0) * 0.42
                })
                * self.foot_feedback.fov_scale;
            if self.first_person {
                (eye, eye + d * 20.0, fov)
            } else {
                let world = match self.position {
                    Position::Inside(index) => self
                        .interior
                        .room(index)
                        .map_or(&self.world as &dyn WorldQuery, |r| r),
                    Position::Outside => &self.world,
                };
                let lateral = Vec3::new(-d.z, 0.0, d.x);
                let shoulder = if self.foot_feedback.shoulder_aim {
                    0.71
                } else {
                    0.27
                };
                let boom = if air || self.roadside_camera {
                    4.35
                } else {
                    3.05
                };
                let target = eye - d * boom
                    + Vec3::Y * if self.roadside_camera { -0.57 } else { 0.42 }
                    + lateral * if self.roadside_camera { 1.14 } else { shoulder };
                (camera_clear(world, eye, target), eye + d * 2.7, fov - 4.0)
            }
        };
        View {
            name: "kotor-bay".into(),
            eye,
            target,
            fov_deg,
            time: t,
            shadow_center: eye.lerp(target, 0.34),
            shadow_radius: 92.0,
            exposure: 1.0,
        }
    }

    fn sound(&mut self, control: VehicleInput) {
        let view = self.camera(0.0);
        let velocity = self
            .active_car
            .map_or(self.avatar.vel, |index| self.garage.cars[index].vel);
        self.audio
            .mix
            .set_listener(view.eye, view.target - view.eye, velocity);
        let interior = matches!(self.position, Position::Inside(_));
        let mode = self.avatar.mode;
        let wingsuit = matches!(mode, foreplay_gameplay::AvatarMode::Wingsuit);
        let airspeed = matches!(
            mode,
            foreplay_gameplay::AvatarMode::Air
                | foreplay_gameplay::AvatarMode::Wingsuit
                | foreplay_gameplay::AvatarMode::Parachute
                | foreplay_gameplay::AvatarMode::Jetpack
        );
        self.audio.mix.set_ambience(IslandAmbience {
            airspeed_mps: if airspeed {
                self.avatar.vel.length()
            } else {
                0.0
            },
            wingsuit,
            distance_to_shore_m: if interior {
                450.0
            } else {
                (self.world.bare_height(xz(view.eye)) * 5.0).abs()
            },
            wave_energy: 0.10,
            wind_mps: if interior { 0.0 } else { 1.3 },
            vegetation: 0.2,
            ..Default::default()
        });
        for (index, car) in self.garage.cars.iter().enumerate() {
            let surface = car
                .wheels
                .iter()
                .find(|w| w.contact)
                .map_or(StepSurface::Asphalt, |w| {
                    crate::play::weather_fx::step_surface(w.surface, w.response.moisture > 0.30)
                });
            self.audio.mix.set_engine(
                index as u32,
                EngineTelemetry {
                    pos: car.pos,
                    vel: car.vel,
                    rpm: car.rpm,
                    load: if self.active_car == Some(index) {
                        control.throttle.max(control.brake)
                    } else {
                        self.garage
                            .autopilot
                            .get(&index)
                            .map_or(0.0, |v| v.throttle)
                    },
                    slip: car.wheels.iter().map(|w| w.skid).fold(0.0, f32::max),
                    speed: car.vel.length(),
                    surface,
                    cylinders: if index == 2 { 4 } else { 2 },
                    running: car.occupied && !car.wrecked,
                },
            );
            for event in car.events() {
                if let VehicleEvent::Impact { point, impulse, .. } = *event
                    && impulse > 60.0
                {
                    self.audio.mix.play(IslandSound::Crash {
                        pos: point,
                        impulse,
                    });
                }
            }
        }
        self.audio.tick(SIM_DT);
    }

    fn indoor_for_kind(&mut self, kind: InteriorKind) -> Result<(), String> {
        let index = (0..)
            .map_while(|i| self.interior.portal(i).map(|p| (i, p)))
            .find(|(_, p)| p.kind == kind)
            .map(|(i, _)| i)
            .ok_or_else(|| format!("No {kind:?} portal in the bay scene"))?;
        self.active_car = None;
        self.enter(index);
        let view = self.camera(0.0);
        self.cast.warm_near(view.eye)
    }
}

fn camera_clear(world: &dyn WorldQuery, pivot: Vec3, desired: Vec3) -> Vec3 {
    let mut last = pivot;
    for i in 1..=24 {
        let p = pivot.lerp(desired, i as f32 / 24.0);
        if world.solid(p) || world.blocked_span(p - Vec3::Y * 0.13, 0.16, 0.29) {
            return last;
        }
        last = p;
    }
    last
}

fn cast_placements(
    world: &BayWorld,
    interior: &InteriorSet,
    geo: &Geography,
) -> Result<Vec<CastPlacement>, String> {
    let mut placements = Vec::new();
    for (i, stop) in STOPS.iter().enumerate() {
        let p = geo.project(stop.lat, stop.lon);
        let shift = Vec2::new(7.0, 8.0 + (i % 4) as f32 * 4.0);
        let (feet, yaw) = world
            .spawn_near(p + shift, false)
            .ok_or("No walking anchor for the Kotor cast")?;
        placements.push(CastPlacement {
            donor: i,
            feet,
            yaw: yaw + 1.1,
        });
    }
    let mut seen = Vec::new();
    for (i, portal) in (0..).map_while(|n| interior.portal(n).map(|portal| (n, portal))) {
        if seen.contains(&portal.kind) {
            continue;
        }
        seen.push(portal.kind);
        if let Some(room) = interior.room(i) {
            for (feet, yaw) in room.npc_spots().into_iter().take(2) {
                let donor = placements.len() % DONOR_COUNT;
                placements.push(CastPlacement { donor, feet, yaw });
            }
        }
    }
    while placements.len() < DONOR_COUNT {
        let i = placements.len();
        let stop = STOPS[i % STOPS.len()];
        let p = geo.project(stop.lat, stop.lon) - Vec2::new(22.0, 13.0);
        let (feet, yaw) = world
            .spawn_near(p, false)
            .ok_or("No additional mapped walking anchor")?;
        placements.push(CastPlacement {
            donor: i,
            feet,
            yaw,
        });
    }
    Ok(placements)
}

impl Game for BayGame {
    fn step_120hz(&mut self, input: &PlayInput, t: f32) {
        if input.toggle_view && !self.last.toggle_view {
            if self.roadside_camera {
                self.roadside_camera = false;
                self.first_person = true;
            } else if self.first_person {
                self.first_person = false;
            } else {
                self.roadside_camera = true;
            }
        }
        if input.interact && !self.last.interact {
            self.use_door();
        }
        if input.vehicle && !self.last.vehicle {
            self.use_vehicle();
        }
        self.yaw -= input.look.x;
        self.pitch = (self.pitch + input.look.y).clamp(-0.72, 0.72);
        let water = NeptuneWater::new(&self.world, &self.sea);
        let foot_world = match self.position {
            Position::Inside(index) => self
                .interior
                .room(index)
                .map_or(&water as &dyn WorldQuery, |r| r),
            Position::Outside => &water,
        };
        if self.active_car.is_some() || self.harbour.is_aboard() {
            self.yaw = self.yaw.clamp(-1.2, 1.2);
        } else {
            let phase = self.avatar.anim().gait_phase;
            let view = FootView {
                yaw: self.yaw,
                pitch: self.pitch,
                first: self.first_person,
                outdoors: matches!(self.position, Position::Outside),
            };
            self.foot_feedback = self.traversal.step(
                &mut self.oxide,
                &mut self.avatar,
                input,
                view,
                foot_world,
                &mut self.causal,
                &mut self.audio.mix,
                t,
            );
            self.yaw += self.foot_feedback.yaw_kick;
            self.pitch = (self.pitch + self.foot_feedback.pitch_kick).clamp(-0.72, 0.72);
            let anim = self.avatar.anim();
            if anim.grounded
                && anim.speed > 0.5
                && (anim.gait_phase * 2.0).floor() != (phase * 2.0).floor()
            {
                self.audio.mix.play(IslandSound::Footstep {
                    pos: anim.pos,
                    surface: crate::play::weather_fx::step_surface(
                        foot_world.surface(anim.pos.x, anim.pos.z),
                        false,
                    ),
                    speed: anim.speed,
                });
            }
        }
        self.harbour.step(input, &water, t, &mut self.causal);
        let control = VehicleInput {
            throttle: input.mv.y.max(0.0),
            brake: (-input.mv.y).max(0.0),
            steer: input.mv.x,
            handbrake: input.jump,
            ..Default::default()
        };
        let eye = self.camera(t).eye;
        let walkers = self
            .active_car
            .is_none()
            .then_some(self.avatar.pos)
            .filter(|_| matches!(self.position, Position::Outside) && !self.harbour.is_aboard())
            .into_iter()
            .collect::<Vec<_>>();
        self.traffic.step(
            SIM_DT,
            &mut self.garage,
            &water,
            self.active_car,
            eye,
            &walkers,
        );
        self.garage
            .step_120hz(self.active_car.map(|i| (i, &control)), &water);
        let desired_roll = if let Some((_, rot, _)) = self.harbour.camera_anchor() {
            (rot * Vec3::X).y * 0.74
        } else if let Some(index) = self.active_car {
            let lean = (self.garage.cars[index].rot * Vec3::X).y;
            lean * if self.first_person { 0.53 } else { 0.33 }
        } else {
            self.avatar.anim().lean.x * 0.23 + self.foot_feedback.shake * 0.065 * (t * 42.0).sin()
        };
        let filter = 1.0 - (-SIM_DT * 10.4).exp();
        self.roll += (desired_roll.clamp(-0.19, 0.19) - self.roll) * filter;
        self.mark_tick += SIM_DT;
        if self.mark_tick >= 0.078
            && let Some(index) = self.active_car
        {
            self.mark_tick = 0.0;
            let car = &self.garage.cars[index];
            for wheel in &car.wheels {
                if wheel.contact && wheel.skid > 0.23 && car.vel.length() > 1.8 {
                    self.skid_marks.push(crate::render::GroundStamp {
                        pos: wheel.contact_point,
                        radius: 0.12,
                        depth: 0.0,
                        vel: xz(car.vel),
                        soft: wheel.response.moisture > 0.34,
                    });
                }
            }
            if self.skid_marks.len() > 32 {
                self.skid_marks.drain(..self.skid_marks.len() - 32);
            }
        }

        self.drive_fx.step(
            &mut self.garage,
            &mut self.causal,
            &water,
            self.active_car,
            self.avatar.pos,
        );
        self.causal.set_camera(eye);
        self.causal.step(SIM_DT, t, Vec3::new(0.7, 0.0, 0.3));
        self.sound(control);
        self.last = *input;
    }

    fn frame(&mut self, _alpha: f32, t: f32) -> PlayFrame {
        let view = self.camera(t);
        let water = NeptuneWater::new(&self.world, &self.sea);
        let world = match self.position {
            Position::Inside(index) => self
                .interior
                .room(index)
                .map_or(&water as &dyn WorldQuery, |r| r),
            Position::Outside => &water,
        };
        let indoor = matches!(self.position, Position::Inside(_));
        let (mut draws, mut textured) = if indoor {
            (Vec::new(), Vec::new())
        } else {
            self.garage.draws_all(Some((view.eye, view.fov_deg)))
        };
        let on_foot = self.active_car.is_none() && !self.harbour.is_aboard();
        if on_foot {
            self.traversal.pose(
                &mut self.hero,
                &self.avatar,
                world,
                self.first_person,
                &view,
                t,
                &mut draws,
                &mut textured,
            );
        }
        if !indoor {
            self.harbour.draws(view.eye, &mut textured);
            let (range, range_tex) = self.traversal.draw_range(on_foot, &view, t, &self.hero);
            draws.extend(range);
            textured.extend(range_tex);
        }
        if let Err(error) = self.cast.draws(view.eye, world, t, &mut textured)
            && self.cast_error.as_ref() != Some(&error)
        {
            eprintln!("[kotor-bay] {error}");
            self.cast_error = Some(error);
        }
        let caption = if let Some(index) = self.active_car {
            format!(
                "Kotor Bay   {:02.0} km/h   F exit   V camera",
                self.garage.cars[index].speed_kmh()
            )
        } else if let Some(caption) = self.harbour.caption() {
            caption
        } else if matches!(self.position, Position::Outside)
            && self.harbour.near_boarding(self.avatar.pos).is_some()
        {
            "F board yacht   W/S throttle   A/D helm".into()
        } else {
            match self.position {
                Position::Inside(index) => {
                    self.interior
                        .portal(index)
                        .map_or("Kotor Bay".into(), |portal| {
                            if self
                                .interior
                                .room(index)
                                .is_some_and(|room| room.near_exit(self.avatar.pos))
                            {
                                format!("{}   E return to street", portal.name)
                            } else {
                                portal.name.clone()
                            }
                        })
                }
                Position::Outside => self
                    .interior
                    .nearest_portal(self.avatar.pos, 2.0)
                    .and_then(|index| self.interior.portal(index))
                    .map_or("Bay of Kotor   F vehicle   V camera".into(), |portal| {
                        format!("E enter   {}", portal.name)
                    }),
            }
        };
        let mut hud = vec![HudText {
            pos: Vec2::new(0.025, 0.93),
            size_px: 18.0,
            rgba: [0.98, 0.96, 0.91, 1.0],
            text: caption,
        }];
        let mut marks = Vec::new();
        if on_foot {
            hud.extend(self.traversal.hud(&self.avatar, self.first_person));
            marks = self.traversal.marks(self.first_person);
        }
        let point_lights = match self.position {
            Position::Inside(index) => self
                .interior
                .room(index)
                .map_or([[0.0; 4]; 2], |room| room.lights()),
            Position::Outside => [[0.0; 4]; 2],
        };
        let env = Env {
            point_lights,
            camera_roll: self.roll,
            sun_dir: Vec3::new(-0.64, 0.34, 0.69).normalize(),
            sun_color: Vec3::new(1.0, 0.86, 0.71),
            sun_intensity: if indoor { 1.44 } else { 3.92 },
            sky_tint: Vec3::new(0.80, 0.89, 1.0),
            cloud_cover: 0.45,
            wet: if indoor { 0.0 } else { 0.56 },
            puddles: if indoor { 0.0 } else { 0.18 },
            ambient: if indoor { 1.01 } else { 0.83 },
            ..Env::default()
        };
        PlayFrame {
            view,
            draws,
            hud,
            rects: Vec::new(),
            textured,
            trample: Vec::new(),
            env,
            ground_stamps: std::mem::take(&mut self.skid_marks),
            marks,
            numbers: Default::default(),
            veins: None,
            wrinkles: Vec::new(),
        }
    }

    fn overlays(&mut self) -> Vec<&mut dyn OverlayPass> {
        vec![&mut self.causal]
    }

    fn frame_stats(&mut self, _fps: f32, _frame_ms: f32, _render_scale: f32) {
        self.audio.start_device();
        self.audio.pump();
    }
}

pub(crate) fn run(options: &LaunchOptions) -> Result<(), String> {
    let (geo, ground) = Geography::load()?;
    let (mut world, layout) = BayWorld::new(&geo, &ground);
    let (mut scene, portals) = scenery::build(&geo, &mut world, layout);
    let indoor_review = options.capture.is_some()
        && options.script.is_none()
        && !options.views.is_empty()
        && options.views.iter().all(|v| v.starts_with("inside-"));
    if indoor_review {
        // The interior cells have no view of geographic geometry. Omitting
        // its uploads keeps a room-art review cheap on the same runtime.
        scene.content = crate::mesh::Content::default();
        scene.roads = crate::mesh::Mesh::new();
    } else {
        world.islands.append(&mut scene.content);
    }
    if options.verify_kotor_bay {
        return verify(&geo, world, portals);
    }
    let special = match options.spawn.as_str() {
        special @ ("range" | "perast-quay" | "island-rocks" | "island-st-george"
        | "kotor-marina") => Some(special),
        _ => None,
    };
    let nearby = match special {
        Some("perast-quay" | "island-rocks" | "island-st-george") => "perast",
        Some(_) => "old-town",
        None => options.spawn.as_str(),
    };
    let mut stop = *STOPS
        .iter()
        .find(|stop| stop.key == nearby)
        .ok_or_else(|| format!("Unknown Kotor Bay spawn {}", options.spawn))?;
    if special.is_some() {
        stop.driving = false;
    }
    let interior = InteriorSet::new(portals);
    interior.append_mesh(&mut scene.content);
    let scene = Arc::new(scene);
    let causal = CausalFields::over_layout(&scene.layout, Vec3::new(-0.53, 0.38, 0.75));
    let mut game = BayGame::new(world, interior, &geo, stop, causal, special)?;
    if let Some(path) = &options.script {
        let script = PlayScript::load(path)?;
        let capture = options
            .capture
            .clone()
            .unwrap_or_else(|| PathBuf::from("captures/kotor-bay"));
        let mut renderer = Renderer::new(&scene)?;
        run_script(
            &mut renderer,
            &mut game,
            &script,
            &capture,
            options.width.unwrap_or(1280),
            options.height.unwrap_or(720),
            options.render_scale,
        )?;
        return Ok(());
    }
    if let Some(dir) = &options.capture {
        return capture(scene.as_ref(), &mut game, &geo, dir, options);
    }
    if options.bench_frames > 0 {
        let (width, height) = (options.width.unwrap_or(1120), options.height.unwrap_or(630));
        let mut renderer = Renderer::new(&scene)?;
        let warm = 12;
        let _ = bench(
            &mut renderer,
            &mut game,
            0.0,
            warm,
            width,
            height,
            options.render_scale,
        );
        let times = bench(
            &mut renderer,
            &mut game,
            warm as f32 / 60.0,
            options.bench_frames,
            width,
            height,
            options.render_scale,
        );
        let mut total: Vec<_> = times.into_iter().map(|(ms, _)| ms).collect();
        total.sort_by(f32::total_cmp);
        let median = total[total.len() / 2];
        let p95 = total[(total.len() as f32 * 0.95).ceil() as usize - 1];
        println!(
            "[kotor-bay] {width}×{height} {} readback frames: median {median:.2} ms, p95 {p95:.2} ms",
            total.len()
        );
        return Ok(());
    }
    run_window(
        scene,
        game,
        WindowConfig {
            title: format!("Kotor Bay · {}", stop.name),
            width: options.width.unwrap_or(1600),
            height: options.height.unwrap_or(900),
            budget_ms: options.budget_ms,
            render_scale: options.render_scale,
            ..Default::default()
        },
    )
}

fn verify(geo: &Geography, world: BayWorld, portals: Vec<InteriorPortal>) -> Result<(), String> {
    println!(
        "Kotor Bay map: {} roads, {} paths, {} buildings, {} shore ways, {} ferries, {} collision edges",
        geo.roads.len(),
        geo.paths.len(),
        geo.buildings.len(),
        geo.shoreline.len(),
        geo.ferries.len(),
        world.edges.len()
    );
    for stop in STOPS {
        let pin = geo.project(stop.lat, stop.lon);
        let (p, _) = world
            .spawn_near(pin, stop.driving)
            .ok_or_else(|| format!("No safe {} spawn", stop.name))?;
        let gap = xz(p).distance(pin);
        if gap > 180.0 || world.blocked(p, 0.30) {
            return Err(format!(
                "{} does not have a usable mapped spawn ({gap:.1} m away)",
                stop.name
            ));
        }
        println!(
            "{}: {:4.1} m from mapped spawn pin, ground {:5.1} m",
            stop.name, gap, p.y
        );
    }
    let interior = InteriorSet::new(portals.clone());
    for kind in [
        InteriorKind::Home,
        InteriorKind::Bar,
        InteriorKind::Hotel,
        InteriorKind::Mall,
    ] {
        let sites: Vec<_> = portals
            .iter()
            .enumerate()
            .filter(|(_, p)| p.kind == kind)
            .collect();
        if sites.is_empty() {
            return Err(format!("No mapped {kind:?} portals"));
        }
        for (i, portal) in &sites {
            let (feet, _) = interior.room(*i).ok_or("Interior has no room")?.spawn();
            if world.blocked(portal.threshold, 0.28)
                || interior
                    .room(*i)
                    .is_some_and(|room| room.blocked(feet, 0.30))
            {
                return Err(format!(
                    "Obstructed threshold for {} ({})",
                    portal.name, portal.source_id
                ));
            }
        }
        println!("{kind:?}: {} mapped exterior thresholds", sites.len());
    }
    let markov = *STOPS
        .iter()
        .find(|stop| stop.key == "markov-rt")
        .ok_or("Missing Markov Rt stop")?;
    let mut game = BayGame::new(world, interior, geo, markov, CausalFields::bare(0.0), None)?;
    let mounted = kotor_assets::mounted();
    if mounted {
        println!("Full SupraSurfer Meshy roster mounted ({DONOR_COUNT} donors)");
    }
    let start = game.garage.cars[0].pos;
    let throttle = PlayInput {
        mv: Vec2::Y * 0.62,
        ..PlayInput::default()
    };
    for tick in 1..=140 {
        game.step_120hz(&throttle, tick as f32 * SIM_DT);
    }
    let travel = xz(game.garage.cars[0].pos).distance(xz(start));
    if !travel.is_finite() || travel < 0.4 || game.garage.cars[0].wrecked {
        return Err(format!(
            "The saloon failed the regional drive smoke ({travel:.2} m)"
        ));
    }
    println!("The saloon drove {travel:.2} m from rest in the Markov Rt smoke");
    game.active_car = None;
    for kind in [
        InteriorKind::Home,
        InteriorKind::Bar,
        InteriorKind::Hotel,
        InteriorKind::Mall,
    ] {
        let i = portals
            .iter()
            .position(|p| p.kind == kind)
            .ok_or("Missing interior portal")?;
        let portal = &portals[i];
        game.avatar
            .exit_vehicle(portal.threshold, portal.facing, Vec3::ZERO);
        game.step_120hz(
            &PlayInput {
                interact: true,
                ..PlayInput::default()
            },
            2.0,
        );
        if !matches!(game.position, Position::Inside(actual) if actual == i) {
            return Err(format!("E did not enter {}", portal.name));
        }
        game.step_120hz(&PlayInput::default(), 2.0 + SIM_DT);
        game.step_120hz(
            &PlayInput {
                interact: true,
                ..PlayInput::default()
            },
            2.0 + SIM_DT * 2.0,
        );
        if !matches!(game.position, Position::Outside)
            || game.avatar.pos.distance(portal.threshold) > 0.2
        {
            return Err(format!(
                "E did not return to the threshold of {}",
                portal.name
            ));
        }
        game.step_120hz(&PlayInput::default(), 2.0 + SIM_DT * 3.0);
    }
    println!("Oxide player returned to the mapped doorway after entering all four interior types");
    if game.world.islands.count() != 2 {
        return Err("Could not resolve both closed Perast island shorelines".into());
    }
    let traversals = game.traversal.mounted_weapons();
    if mounted && traversals != 3 {
        return Err(format!(
            "Target range expected three imported weapon models, found {traversals}"
        ));
    }
    let water = NeptuneWater::new(&game.world, &game.sea);
    let (range_feet, _) = game.traversal.range_spawn();
    if !game.traversal.has_dry_range() || water.water_at(range_feet + Vec3::Y * 0.35, 0.0).is_some()
    {
        return Err(format!("No dry walkable firing line at {range_feet:?}"));
    }
    let route = game.harbour.verify_route(&water, &mut game.causal)?;
    println!(
        "The yacht sailed Perast → Our Lady of the Rocks → St George → Perast: {:.0}, {:.0}, {:.0} m, with dry disembarkation at every stop",
        route[0], route[1], route[2]
    );
    if mounted {
        println!("Verified a dry Fernbank target course and all three original weapon imports");
    } else {
        println!("Verified a dry target course; people and range guns need the local models");
    }
    Ok(())
}

fn capture(
    scene: &Scene,
    game: &mut BayGame,
    geo: &Geography,
    dir: &Path,
    options: &LaunchOptions,
) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let mut renderer = Renderer::new(scene)?;
    let names = if options.views.is_empty() {
        vec![
            "bay".into(),
            "old-town".into(),
            "markov-rt".into(),
            "mountain".into(),
            "inside-mall".into(),
        ]
    } else {
        options.views.clone()
    };
    for label in names {
        let helm = label == "boat-helm";
        if !helm && game.harbour.is_aboard() {
            game.use_vehicle();
            if game.harbour.is_aboard() {
                return Err(
                    "The camera review could not transfer from the yacht to the next view".into(),
                );
            }
        }

        if label == "range" {
            let (feet, yaw) = game.traversal.range_spawn();
            game.active_car = None;
            game.position = Position::Outside;
            game.avatar.exit_vehicle(feet, yaw, Vec3::ZERO);
            game.yaw = yaw;
            game.pitch = -0.02;
            game.first_person = true;
            for i in 1..=36 {
                game.step_120hz(
                    &PlayInput {
                        aim: true,
                        ..Default::default()
                    },
                    i as f32 * SIM_DT,
                );
            }
        }

        if helm {
            let (feet, yaw) = Harbour::landing_spawn(0);
            game.active_car = None;
            game.position = Position::Outside;
            game.avatar.exit_vehicle(feet, yaw, Vec3::ZERO);
            game.use_vehicle();
            if !game.harbour.is_aboard() {
                return Err("No SupraSurfer yacht at the Perast quay for helm review".into());
            }
        }
        let interior = match label.as_str() {
            "inside-home" => Some(InteriorKind::Home),
            "inside-bar" => Some(InteriorKind::Bar),
            "inside-hotel" => Some(InteriorKind::Hotel),
            "inside-mall" => Some(InteriorKind::Mall),
            _ => None,
        };
        if let Some(kind) = interior {
            game.indoor_for_kind(kind)?;
        } else {
            game.position = Position::Outside;
        }
        let mut frame = game.frame(0.0, 0.55);
        if label != "range" {
            frame.hud.clear();
        }
        if interior.is_none() && !helm && label != "range" {
            let (eye, target, fov) = match label.as_str() {
                "bay" => (
                    at(geo.project(42.4358, 18.7875), 2_150.0),
                    at(geo.project(42.4588, 18.7250), 320.0),
                    58.0,
                ),
                "old-town" => (
                    at(geo.project(42.4223, 18.7650), 276.0),
                    at(geo.project(42.4253, 18.7723), 7.0),
                    54.0,
                ),
                "mountain" => (
                    at(geo.project(42.4360, 18.7807), 978.0),
                    at(geo.project(42.4604, 18.7304), 90.0),
                    58.0,
                ),
                "perast" => (
                    at(geo.project(42.4820, 18.6870), 205.0),
                    at(geo.project(42.4868, 18.6976), 26.0),
                    58.0,
                ),
                "perast-islands" => (
                    at(Vec2::new(2701.4, 3685.0), 126.0),
                    at(Vec2::new(2952.0, 4050.0), 6.0),
                    48.0,
                ),
                "island-rocks" => {
                    let (feet, _) = Harbour::landing_spawn(1);
                    let p = Vec2::new(2982.0, 4082.0);
                    (feet + Vec3::new(1.2, 1.61, 0.9), at(p, 5.57), 66.0)
                }
                "markov-street" => {
                    // Two controls of the actual 197886345 bend. A nearby
                    // driveway would be a valid spawn but its heading faces
                    // across the road rather than through the village.
                    let entry = Vec2::new(-484.0, 1733.7);
                    let turn = Vec2::new(-452.8, 1760.7);
                    let eye = at(entry, game.world.height(entry.x, entry.y) + 1.66);
                    let aim = at(turn, game.world.height(turn.x, turn.y) + 1.60);
                    (eye, aim, 66.0)
                }
                "markov-rt" => {
                    let p = geo.project(42.4641, 18.7351);
                    let (road, _) = game.world.spawn_near(p, true).ok_or("No Markov Rt road")?;
                    (
                        road + Vec3::new(-12.0, 8.0, 7.0),
                        road + Vec3::new(29.0, 1.0, 19.0),
                        65.0,
                    )
                }
                _ => return Err(format!("Unknown Kotor Bay capture view {label}")),
            };
            frame.view = View {
                name: label.clone(),
                eye,
                target,
                fov_deg: fov,
                time: 0.55,
                shadow_center: target,
                shadow_radius: if matches!(
                    label.as_str(),
                    "markov-rt" | "markov-street" | "island-rocks" | "range"
                ) {
                    120.0
                } else {
                    640.0
                },
                exposure: 1.0,
            };
        }
        let mut overlays = game.overlays();
        let image = renderer.render_play_image(
            &frame,
            &mut overlays,
            options.width.unwrap_or(1280),
            options.height.unwrap_or(720),
            options.render_scale,
        );
        let file = dir.join(format!("{label}.png"));
        image
            .save(&file)
            .map_err(|e| format!("{}: {e}", file.display()))?;
        eprintln!("[kotor-bay] {}", file.display());
    }
    Ok(())
}
