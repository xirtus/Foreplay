//! Play the Vrmac street in the common 120 Hz showcase runner.

mod encounter;
mod film;
mod replay;

use self::encounter::Encounter;
use crate::kotor_assets;
use crate::kotor_street::{ENCOUNTER_STATION, KotorStreet, POCKET_STATION, VAN_STATION};
use crate::launch::LaunchOptions;
use crate::play::app::{PlayScript, WindowConfig, run_script, run_window};
use crate::play::audio::GameAudio;
use crate::play::causal::CausalFields;
use crate::play::drive::{Garage, react::DriveReact};
use crate::play::hero::Hero;
use crate::play::{Game, HudText, OverlayPass, PlayFrame, PlayInput};
use crate::render::{Env, Renderer, View};
use bevy_math::{Quat, Vec2, Vec3};
use foreplay_audio::{EngineTelemetry, IslandAmbience, IslandSound, StepSurface};
use foreplay_gameplay::avatar::AvatarInput;
use foreplay_gameplay::neptune_water::{NeptuneWater, OceanCascade6};
use foreplay_gameplay::oxide_body::OxideBody;
use foreplay_gameplay::{Avatar, SIM_DT, VehicleEvent, VehicleInput, WorldQuery};
use std::path::PathBuf;
use std::sync::Arc;

const PLAYER: usize = 0;
const ONCOMING: usize = 1;
const VAN: usize = 2;
const START: f32 = POCKET_STATION + 4.0;
const MEET_SPAWN: f32 = ENCOUNTER_STATION + 13.0;

struct Kotor {
    street: KotorStreet,
    sea: OceanCascade6,
    avatar: Avatar,
    oxide: OxideBody,
    hero: Hero,
    garage: Garage,
    encounter: Encounter,
    causal: CausalFields,
    audio: GameAudio,
    drive_fx: DriveReact,
    driving: bool,
    first_person: bool,
    aim_yaw: f32,
    aim_pitch: f32,
    prev: PlayInput,
}

impl Kotor {
    fn new(street: KotorStreet, spawn: &str) -> Result<Self, String> {
        let sea = OceanCascade6::calm_coastal(0.0);
        let world = NeptuneWater::new(&street, &sea);
        let spawn_at = |s, off, sign| {
            let yaw = heading(&street, s, sign);
            (street.point(s, off), yaw)
        };
        let garage = kotor_assets::garage(
            &world,
            [
                spawn_at(START, 0.0, 1.0),
                spawn_at(MEET_SPAWN, 0.0, -1.0),
                if spawn == "blocked-driveway" {
                    spawn_at(POCKET_STATION, -2.36, 1.0)
                } else {
                    spawn_at(VAN_STATION, 2.4, 1.0)
                },
            ],
        )?;
        let car = &garage.cars[PLAYER];
        let first = street.point(START - 3.5, 0.0);
        let mut avatar = Avatar::new(first, car.yaw());
        let driving = spawn != "on-foot";
        if driving {
            avatar.enter_vehicle();
        }
        let aim_yaw = if driving { 0.0 } else { avatar.yaw };
        Ok(Self {
            street,
            sea,
            avatar,
            oxide: OxideBody::new().map_err(|e| format!("Kotor Oxide body: {e:?}"))?,
            hero: kotor_assets::hero()?,
            garage,
            encounter: Encounter::default(),
            causal: CausalFields::bare(0.0),
            audio: GameAudio::new(),
            drive_fx: DriveReact::new(crate::play::smash::Smash::empty()),
            driving,
            first_person: true,
            aim_yaw,
            aim_pitch: 0.0,
            prev: PlayInput::default(),
        })
    }

    fn camera(&self, t: f32) -> View {
        let (eye, target, fov_deg) = if self.driving {
            let car = &self.garage.cars[PLAYER];
            if self.first_person {
                let eye = car.seat_eye();
                let tangent = Quat::from_rotation_y(self.aim_yaw)
                    * (car.forward() + Vec3::Y * self.aim_pitch.tan()).normalize_or(car.forward());
                (eye, eye + tangent * 20.0, 69.0)
            } else {
                let chase = car.chase_camera();
                let focus = car.pos + Vec3::Y * 0.9;
                (
                    camera_clear(&self.street, focus, chase.eye),
                    chase.target,
                    chase.fov_deg,
                )
            }
        } else {
            let direction = Vec3::new(
                self.aim_yaw.sin() * self.aim_pitch.cos(),
                self.aim_pitch.sin(),
                self.aim_yaw.cos() * self.aim_pitch.cos(),
            );
            let pivot = self.avatar.pos + Vec3::Y * 1.60;
            if self.first_person {
                (pivot, pivot + direction * 20.0, 69.0)
            } else {
                let eye =
                    camera_clear(&self.street, pivot, pivot - direction * 3.4 + Vec3::Y * 0.8);
                (eye, pivot + direction * 2.4, 64.0)
            }
        };
        View {
            name: if self.first_person {
                "kotor-eye"
            } else {
                "kotor-chase"
            }
            .into(),
            eye,
            target,
            fov_deg,
            time: t,
            shadow_center: eye.lerp(target, 0.35),
            shadow_radius: 84.0,
            exposure: 1.0,
        }
    }
    fn sound(&mut self, t: f32, control: VehicleInput) {
        let view = self.camera(t);
        let velocity = if self.driving {
            self.garage.cars[PLAYER].vel
        } else {
            self.avatar.vel
        };
        self.audio
            .mix
            .set_listener(view.eye, view.target - view.eye, velocity);
        let (station, lateral) = self.street.locate(view.eye.x, view.eye.z);
        self.audio.mix.set_ambience(IslandAmbience {
            distance_to_shore_m: (lateral - self.street.shore_offset(station)).abs(),
            wave_energy: 0.11,
            wind_mps: 1.3,
            vegetation: 0.14,
            ..Default::default()
        });
        for (i, car) in self.garage.cars.iter().enumerate() {
            let wheel = car.wheels.iter().filter(|w| w.contact).max_by(|a, b| {
                a.response
                    .water_depth_m
                    .total_cmp(&b.response.water_depth_m)
            });
            let surface = wheel.map_or(StepSurface::Asphalt, |w| {
                if w.response.water_depth_m > 0.004 {
                    StepSurface::Water
                } else {
                    crate::play::weather_fx::step_surface(w.surface, w.response.moisture > 0.30)
                }
            });
            self.audio.mix.set_engine(
                i as u32,
                EngineTelemetry {
                    pos: car.pos,
                    vel: car.vel,
                    rpm: car.rpm,
                    load: if i == PLAYER {
                        control.throttle.max(if car.forward_speed() < -0.1 {
                            control.brake
                        } else {
                            0.0
                        })
                    } else {
                        self.garage.autopilot.get(&i).map_or(0.0, |v| v.throttle)
                    },
                    slip: car.wheels.iter().map(|w| w.skid).fold(0.0, f32::max),
                    speed: car.vel.length(),
                    surface,
                    cylinders: if i == VAN { 4 } else { 2 },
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
}

fn heading(street: &KotorStreet, s: f32, sign: f32) -> f32 {
    let f = (street.point(s + 0.5, 0.0) - street.point(s - 0.5, 0.0)) * sign;
    f.x.atan2(f.z)
}

fn camera_clear(world: &impl WorldQuery, pivot: Vec3, desired: Vec3) -> Vec3 {
    let mut last = pivot;
    for i in 1..=24 {
        let p = pivot.lerp(desired, i as f32 / 24.0);
        if world.blocked_span(p - Vec3::Y * 0.15, 0.16, 0.30)
            || p.y < world.ground_below(p + Vec3::Y * 0.2) + 0.18
        {
            break;
        }
        last = p;
    }
    last
}

impl Game for Kotor {
    fn step_120hz(&mut self, input: &PlayInput, t: f32) {
        let world = NeptuneWater::new(&self.street, &self.sea);
        if input.toggle_view && !self.prev.toggle_view {
            self.first_person = !self.first_person;
        }
        self.aim_pitch = (self.aim_pitch + input.look.y).clamp(-0.72, 0.72);
        self.aim_yaw -= input.look.x;
        let car = &self.garage.cars[PLAYER];
        if input.vehicle && !self.prev.vehicle {
            if self.driving && car.speed_kmh() < 2.0 {
                let yaw = car.yaw();
                let clearance = car.spec.half_extents[0] + 0.7;
                let side = car.rot * Vec3::X * clearance;
                for candidate in [car.exit_point(), car.pos - side] {
                    let p = Vec3::new(
                        candidate.x,
                        world.height(candidate.x, candidate.z),
                        candidate.z,
                    );
                    if !world.blocked_span(p, 0.29, 1.8) && world.water_at(p, t).is_none() {
                        self.avatar.exit_vehicle(p, yaw, Vec3::ZERO);
                        self.driving = false;
                        self.aim_yaw = yaw;
                        break;
                    }
                }
            } else if !self.driving
                && self.garage.nearest_enterable(self.avatar.pos) == Some(PLAYER)
            {
                self.avatar.enter_vehicle();
                self.driving = true;
                self.aim_yaw = 0.0;
                self.aim_pitch = 0.0;
            }
        }
        if self.driving {
            self.aim_yaw = self.aim_yaw.clamp(-1.2, 1.2);
        } else {
            let f = Vec2::new(self.aim_yaw.sin(), self.aim_yaw.cos());
            let r = Vec2::new(-f.y, f.x);
            let avatar_input = AvatarInput {
                mv: r * input.mv.x + f * input.mv.y,
                jump: input.jump,
                sprint: input.sprint,
                crouch: input.crouch,
                aim_pitch: self.aim_pitch,
                ..Default::default()
            };
            self.oxide.step(&mut self.avatar, &avatar_input, &world, t);
        }

        self.encounter.update(&self.street, &mut self.garage);
        let control = VehicleInput {
            throttle: input.mv.y.max(0.0),
            brake: (-input.mv.y).max(0.0),
            steer: input.mv.x,
            handbrake: input.jump,
            ..Default::default()
        };
        let active = self.driving.then_some(PLAYER);
        self.garage
            .step_120hz(active.map(|i| (i, &control)), &world);
        self.drive_fx.step(
            &mut self.garage,
            &mut self.causal,
            &world,
            active,
            self.avatar.pos,
        );
        let eye = self.camera(t).eye;
        self.causal.set_camera(eye);
        self.causal.step(SIM_DT, t, Vec3::new(0.7, 0.0, 0.3));
        self.sound(t, control);
        self.prev = *input;
    }

    fn frame(&mut self, _alpha: f32, t: f32) -> PlayFrame {
        let view = self.camera(t);
        let (mut draws, mut textured) = self.garage.draws_all(Some((view.eye, view.fov_deg)));
        if !self.driving && !self.first_person {
            let world = NeptuneWater::new(&self.street, &self.sea);
            draws.extend(self.hero.pose(&self.avatar.anim(), &world, t));
            textured.extend(self.hero.textured());
        }
        let car = &self.garage.cars[PLAYER];
        let text = if self.driving {
            format!(
                "{:02.0} km/h   {}",
                car.speed_kmh(),
                self.encounter.instruction()
            )
        } else {
            "WASD walk   F enter your car   V camera".into()
        };
        let mut hud = vec![HudText {
            pos: Vec2::new(0.025, 0.92),
            size_px: 18.0,
            rgba: [0.98, 0.96, 0.91, 1.0],
            text,
        }];
        if self.driving {
            hud.push(HudText {
                pos: Vec2::new(0.025, 0.96),
                size_px: 14.0,
                rgba: [0.94, 0.93, 0.88, 1.0],
                text: "W throttle   S brake / reverse   Space handbrake   F exit   V camera".into(),
            });
        }
        for draw in &mut textured {
            draw.wet = draw.wet.max(0.23);
        }
        PlayFrame {
            view,
            draws,
            hud,
            rects: Vec::new(),
            textured,
            trample: Vec::new(),
            env: Env {
                sun_dir: Vec3::new(-0.38, 0.48, 0.79).normalize(),
                sun_intensity: 3.5,
                cloud_cover: 0.62,
                wet: 0.65,
                puddles: 0.21,
                ..Env::default()
            },
            ground_stamps: Vec::new(),
            marks: Vec::new(),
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
    if options.kotor_film {
        return film::render(options);
    }
    if options.verify_kotor {
        return replay::verify(options);
    }
    let street = KotorStreet::default();
    let scene = Arc::new(crate::kotor_scene::build(&street));
    let mut game = Kotor::new(street, &options.spawn)?;
    if let Some(path) = &options.script {
        let script = PlayScript::load(path)?;
        let capture = options
            .capture
            .clone()
            .unwrap_or_else(|| PathBuf::from("captures/kotor"));
        let mut renderer = Renderer::new(&scene).map_err(|e| format!("Kotor renderer: {e:?}"))?;
        let shots = run_script(
            &mut renderer,
            &mut game,
            &script,
            &capture,
            options.width.unwrap_or(960),
            options.height.unwrap_or(540),
            options.render_scale,
        )?;
        eprintln!(
            "[kotor] wrote {} frames to {}",
            shots.len(),
            capture.display()
        );
        return Ok(());
    }
    run_window(
        scene,
        game,
        WindowConfig {
            title: "Kotor · Markov Rt".into(),
            width: options.width.unwrap_or(1600),
            height: options.height.unwrap_or(900),
            budget_ms: options.budget_ms,
            render_scale: options.render_scale,
            ..Default::default()
        },
    )
}
