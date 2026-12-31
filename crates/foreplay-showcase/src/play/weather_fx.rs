//! The living island: one hook object ([`Alive`]) that the game steps and
//! draws, holding the clock and weather ([`WeatherSystem`]), the GPU rain
//! ([`RainPass`]: falling streaks, ground splashes, lightning bolts), the
//! procedural sound ([`GameAudio`]), the AI traffic ([`Traffic`]), the
//! live town society bridge ([`IslandSocietyBridge`]), the
//! passers-by ([`Crowd`]) and the ground marks (footprints, tyre ruts, skid
//! marks pressed into the renderer's `GroundDeformField`).
//!
//! Gameplay facts reach the sound and the ground marks over foreplay-core's
//! [`GameplayEventBus`] (footsteps, landings, water entries, weapon fire,
//! vehicle impacts), the same bus other consumers can subscribe to.

use super::audio::GameAudio;
use super::combat::weapons::WeaponKind;
use super::combat::CombatEvents;
use super::drive::Garage;
use super::crowd::Crowd;
use super::riders::Riders;
use super::game::IslandGame;
use super::society_live::{
    IslandSocietyBridge, IslandSocietySnapshot, merge_crowd_histograms, nearest_plaza_distance_m,
};
use super::traffic::Traffic;
use super::weather::WeatherSystem;
use super::world::IslandWorld;
use super::{DynDraw, OverlayPass, PlayFrame, PlayInput, TexturedDraw};
use crate::render::{Env, GroundStamp};
use crate::scene::Scene;
use bevy_math::{Mat4, Vec2, Vec3};
use foreplay_audio::{CrowdMoodHistogram, EngineTelemetry, IslandAmbience, IslandSound, StepSurface};
use foreplay_core::world_groundwork::{ColliderSurfaceType, GameplayEvent, GameplayEventBus, GameplayEventCursor};
use foreplay_eris::society::{HostIncident, RoadGraph};
use foreplay_gameplay::{AvatarEvent, AvatarMode, Surface, VehicleEvent, WorldQuery};
use std::sync::Arc;

const DT: f32 = super::game::DT;
const SOCIETY_SEED: u64 = 0x50C1_E771_FE4B_0001;

/// Everything that makes the island feel alive.
pub struct Alive {
    pub weather: WeatherSystem,
    pub rain: RainPass,
    pub audio: GameAudio,
    pub traffic: Traffic,
    pub society: IslandSocietyBridge,
    pub crowd: Option<Crowd>,
    /// Friends at soccer, hacky sack and hockey.
    pub games: super::pitch::Games,
    /// Bodies for those who drive the traffic.
    pub riders: Option<Riders>,
    /// Those thrown out of their cars, and those who climbed out.
    pub bailout: super::bailout::Bailout,
    /// Gulls, terns, pelicans, cormorants, frigatebirds.
    pub birds: super::birds::Birds,
    /// Cats, deer, hares and a fox.
    pub beasts: super::beasts::Beasts,
    /// The window loop is running (open the sound device).
    pub live: bool,
    pub bus: GameplayEventBus,
    cursor: GameplayEventCursor,
    scene: Arc<Scene>,
    stamps: Vec<GroundStamp>,
    /// Where a gun has just gone off.
    shot: Option<Vec3>,
    /// Passers-by (their own bodies and textured ones) and players at the games, for the next frame.
    posed: (Vec<DynDraw>, Vec<TexturedDraw>, Vec<DynDraw>, [Vec<DynDraw>; 3]),
    gait: f32,
    walker_gait: Vec<f32>,
    wheel_marks: Vec<[Vec3; 4]>,
    thunder: Vec<(f32, f32)>,
    pub(crate) eye: Vec3,
    look: Vec3,
    prev_eye: Option<Vec3>,
    amb_t: f32,
    shore: f32,
    society_hist: CrowdMoodHistogram,
    blade_prog: f32,
    tick: u64,
    rng: u64,
}

impl std::fmt::Debug for Alive {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Alive")
            .field("clock", &self.weather.label())
            .field("traffic", &self.traffic.active())
            .field("society_edges", &self.society.graph().edge_count())
            .finish()
    }
}

pub(crate) fn step_surface(s: Surface, wet: bool) -> StepSurface {
    match s {
        Surface::Asphalt => StepSurface::Asphalt,
        Surface::Cobble | Surface::Rock => StepSurface::Stone,
        Surface::Dirt => StepSurface::Dirt,
        Surface::Grass => StepSurface::Grass,
        Surface::Sand if wet => StepSurface::WetSand,
        Surface::Sand => StepSurface::Sand,
        Surface::Shallows => StepSurface::Water,
    }
}

fn collider(s: StepSurface) -> ColliderSurfaceType {
    match s {
        StepSurface::Sand => ColliderSurfaceType::DrySand,
        StepSurface::WetSand => ColliderSurfaceType::WetSand,
        StepSurface::Grass | StepSurface::Dirt | StepSurface::LeafLitter | StepSurface::Snow => ColliderSurfaceType::Grass,
        StepSurface::Stone => ColliderSurfaceType::Rock,
        StepSurface::Asphalt => ColliderSurfaceType::Asphalt,
        StepSurface::Wood => ColliderSurfaceType::Wood,
        StepSurface::Metal => ColliderSurfaceType::Metal,
        StepSurface::Water => ColliderSurfaceType::ShallowWater,
    }
}

fn from_collider(c: ColliderSurfaceType) -> StepSurface {
    match c {
        ColliderSurfaceType::DrySand => StepSurface::Sand,
        ColliderSurfaceType::WetSand => StepSurface::WetSand,
        ColliderSurfaceType::Grass => StepSurface::Grass,
        ColliderSurfaceType::Rock => StepSurface::Stone,
        ColliderSurfaceType::Wood => StepSurface::Wood,
        ColliderSurfaceType::Metal => StepSurface::Metal,
        ColliderSurfaceType::ShallowWater => StepSurface::Water,
        _ => StepSurface::Asphalt,
    }
}

/// Soft ground that holds a print.
fn soft(s: StepSurface) -> bool {
    matches!(s, StepSurface::Sand | StepSurface::WetSand | StepSurface::Dirt | StepSurface::Grass)
}

impl Alive {
    pub fn new(scene: Arc<Scene>) -> Self {
        Self::for_start(scene, false, None)
    }

    pub(super) fn for_start(scene: Arc<Scene>, persona_follows: bool, routes: Option<super::rpg::TownRoutes>) -> Self {
        let lay = &scene.layout;
        let world = IslandWorld::new(lay);
        // Persona supplies its own bodies. The walkers, voices, stands and
        // daily routines still start here for either choice of cast.
        let mut crowd = std::env::var_os("FP_NO_CROWD").is_none().then(|| {
            let bodies = !cfg!(test) && !persona_follows;
            match routes {
                Some(routes) => Crowd::with_routes(lay, &world, bodies, routes),
                None => Crowd::new(lay, &world, bodies),
            }
        });
        let weather = WeatherSystem::from_args();
        if let Some(c) = &mut crowd {
            c.hour = weather.hour;
            c.live_here(lay, &world);
        }
        let games = crowd.as_ref().map(|c| super::pitch::Games::new(lay, &world, &c.stands));
        let bus = GameplayEventBus::default();
        let cursor = bus.subscribe();
        let traffic = Traffic::new(lay);
        let society = IslandSocietyBridge::new(lay, &traffic, SOCIETY_SEED);
        let society_hist = society.mood_histogram();
        Self {
            weather,
            rain: RainPass::default(),
            audio: GameAudio::new(),
            traffic,
            society,
            crowd,
            games: games.unwrap_or_default(),
            riders: None,
            bailout: super::bailout::Bailout::default(),
            birds: super::birds::Birds::new(&world, !cfg!(test)),
            beasts: super::beasts::Beasts::new(&world, !cfg!(test)),
            shot: None,
            live: false,
            bus,
            cursor,
            stamps: Vec::new(),
            posed: Default::default(),
            gait: 0.0,
            walker_gait: Vec::new(),
            wheel_marks: Vec::new(),
            thunder: Vec::new(),
            eye: Vec3::ZERO,
            look: Vec3::NEG_Z,
            prev_eye: None,
            amb_t: 0.0,
            shore: 60.0,
            society_hist,
            blade_prog: 1.0,
            tick: 0,
            rng: 0x7777_1234_5678_9abc,
            scene,
        }
    }

    /// Compact read-only snapshot of live island society, traffic congestion,
    /// dispatches, and crowd acoustics.
    #[must_use]
    pub fn society_snapshot(&self) -> IslandSocietySnapshot {
        self.society.snapshot(&self.traffic)
    }

    fn rand(&mut self) -> f32 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        (self.rng >> 40) as f32 / 16_777_216.0
    }

    /// Weapon fire and blade swings from this tick's combat (hook in `step_play`).
    pub fn on_combat(&mut self, ce: &CombatEvents, weapon: WeaponKind, pos: Vec3) {
        let w = match weapon {
            WeaponKind::Rifle => 0,
            WeaponKind::Pistol => 1,
            WeaponKind::Shotgun => 2,
            WeaponKind::Sniper => 3,
            WeaponKind::Coil => 4,
            WeaponKind::Blade | WeaponKind::Great | WeaponKind::Dual | WeaponKind::Staff | WeaponKind::Spear | WeaponKind::Dagger | WeaponKind::Hatchet => 9,
            WeaponKind::Fists => 10,
        };
        if weapon.is_gun() && ce.causal.iter().any(|(_, _, k)| matches!(k, super::causal::ImpulseKind::GunSmoke)) {
            self.shot = Some(pos);
            self.bus.publish(GameplayEvent::WeaponFire { entity_id: 0, muzzle_pos: pos.to_array(), direction: [0.0, 0.0, 1.0], weapon_id: w, recoil_impulse: 1.0 });
        }
        if let Some((id, prog)) = ce.anim_action {
            if (id == 1 || id == 2) && w == 9 && prog < self.blade_prog {
                self.audio.mix.play(IslandSound::Blade { combo: id - 1 });
            }
            self.blade_prog = prog;
        } else {
            self.blade_prog = 1.0;
        }
    }

    /// One 120 Hz tick (after the game's own step).
    pub fn step(g: &mut IslandGame, input: &PlayInput, t: f32) {
        let pi = g.prev_input_for_alive();
        let a = &mut g.alive;
        a.tick += 1;
        a.weather.step(DT);
        a.weather.set_camera(a.eye);
        g.rpg.set_hour(a.weather.hour);
        let scene = a.scene.clone();
        let lay = &scene.layout;
        let world = IslandWorld::new(lay);
        let env = a.weather.env();
        let anim = g.avatar.anim();
        let player = if g.driving.is_some() { None } else { Some(anim.pos) };
        // the camera follows the player: between rendered frames (scripted
        // captures render only now and then) stand in with the player's spot
        let focus = g.driving.and_then(|i| g.garage.cars.get(i)).map_or(anim.pos, |c| c.pos);
        if a.eye.distance(focus) > 20.0 {
            a.eye = focus + Vec3::Y * 2.0;
        }

        // ---- traffic and passers-by
        a.traffic.spawn(&mut g.garage, &world, anim.pos);
        let walkers = a.crowd.as_ref().map(Crowd::positions).unwrap_or_default();
        let mut walk_avoid: Vec<Vec3> = walkers.clone();
        let friends = a.games.positions();
        walk_avoid.extend(&friends);
        walk_avoid.extend(player);
        walk_avoid.extend(a.bailout.positions());
        a.traffic.step(DT, &mut g.garage, &world, g.driving, a.eye, &walk_avoid);
        a.society.sync_traffic(&mut a.traffic);
        a.society.step(DT);
        a.bailout.step(&mut g.garage, &mut a.traffic, a.riders.as_ref(), &world, a.eye, t);
        a.games.step(DT, anim.pos, &world);
        if let Some(c) = a.crowd.as_mut() {
            let mut avoid: Vec<(Vec3, f32)> = g.garage.cars.iter().map(|c| (c.pos, 2.6)).collect();
            avoid.extend(player.map(|p| (p, 0.5)));
            avoid.extend(friends.iter().map(|p| (*p, 0.8)));
            c.hour = a.weather.hour;
            // Music and dancers go by game time ([`super::dancers`]).
            c.stands.clock = f64::from(t - DT);
            c.player = player;
            c.step(DT, &world, &avoid);
        }

        // ---- birds: every second tick, away from who comes near
        if a.tick % 2 == 0 {
            let mut frights: Vec<super::birds::Fright> = walk_avoid.iter().map(|p| (*p, 3.5)).collect();
            frights.extend(player.map(|p| (p, if anim.speed > 3.5 { 8.0 } else { 4.5 })));
            frights.extend(g.garage.cars.iter().map(|c| (c.pos, 6.0)));
            frights.extend(a.shot.take().map(|p| (p, 90.0)));
            a.beasts.step(&world, a.eye, &frights, t);
            for (at, speed) in a.birds.step(&world, a.eye, a.weather.wind(), a.weather.night(), &frights, t) {
                a.bus.publish(GameplayEvent::WaterEntry { entity_id: 900, position: at.to_array(), velocity: [0.0, -0.3 * speed, 0.0], radius_m: 0.08 });
            }
        }

        // ---- footsteps: the hero and the walkers, on the gait phase
        let wet_ground = env.wet > 0.4;
        let footstep = |a: &mut Alive, id: u64, pos: Vec3, yaw: f32, phase_prev: f32, phase: f32, speed: f32| {
            for (k, at) in [0.0f32, 0.5].into_iter().enumerate() {
                let crossed = if at == 0.0 { phase < phase_prev } else { phase_prev < at && phase >= at };
                if crossed && speed > 0.4 {
                    let left = k == 0;
                    let side = Vec3::new(yaw.cos(), 0.0, -yaw.sin()) * if left { -0.11 } else { 0.11 };
                    let p = pos + side;
                    let near_sea = lay.h(p.x, p.z) < 1.4;
                    let s = if world.water_at(p + Vec3::Y * 0.05, 0.0).is_some_and(|w| w.height > p.y + 0.03) { StepSurface::Water } else { step_surface(world.surface(p.x, p.z), wet_ground || near_sea) };
                    a.bus.publish(GameplayEvent::Footstep { entity_id: id, position: p.to_array(), surface: collider(s), speed_mps: speed, is_left_foot: left });
                    // the print: heel and ball of the foot along the walking direction
                    if soft(s) && p.distance(a.eye) < 30.0 {
                        let fwd = Vec3::new(yaw.sin(), 0.0, yaw.cos());
                        let deep = if s == StepSurface::WetSand || s == StepSurface::Dirt { 0.045 } else { 0.032 } * (speed / 3.0).clamp(0.8, 1.4);
                        a.stamps.push(GroundStamp { pos: p - fwd * 0.07, radius: 0.085, depth: deep, vel: Vec2::ZERO, soft: s == StepSurface::WetSand });
                        a.stamps.push(GroundStamp { pos: p + fwd * 0.09, radius: 0.095, depth: deep * 0.85, vel: Vec2::new(fwd.x, fwd.z) * speed, soft: s == StepSurface::WetSand });
                    }
                }
            }
        };
        let walking = matches!(anim.mode, AvatarMode::Walk | AvatarMode::Sprint | AvatarMode::Crouch) && anim.grounded && g.driving.is_none() && g.skate.is_none() && !a.games.skating();
        // the gait phase is the hero's own; derive one from distance walked
        let stride = if anim.speed > 3.5 { 1.2 } else { 0.8 };
        let prev = a.gait;
        if walking {
            a.gait = (a.gait + anim.speed * DT / (2.0 * stride)).fract();
            footstep(a, 0, anim.pos, anim.yaw, prev, a.gait, anim.speed);
        }
        let ws: Vec<(Vec3, f32, f32)> = a.crowd.as_ref().map(|c| c.walkers.iter().map(|w| (w.pos, w.yaw, w.speed)).collect()).unwrap_or_default();
        a.walker_gait.resize(ws.len(), 0.0);
        for (i, (p, yaw, sp)) in ws.into_iter().enumerate() {
            let prev = a.walker_gait[i];
            a.walker_gait[i] = (prev + sp * DT / 1.5).fract();
            if p.distance(a.eye) < 40.0 {
                footstep(a, 100 + i as u64, p, yaw, prev, a.walker_gait[i], sp);
            }
        }
        for e in g.avatar.events() {
            match *e {
                AvatarEvent::Splash { speed } => {
                    a.bus.publish(GameplayEvent::WaterEntry { entity_id: 0, position: anim.pos.to_array(), velocity: [0.0, -speed, 0.0], radius_m: 0.5 });
                }
                AvatarEvent::HardLanding { speed } => {
                    let s = step_surface(world.surface(anim.pos.x, anim.pos.z), wet_ground);
                    a.bus.publish(GameplayEvent::Landing { entity_id: 0, position: anim.pos.to_array(), surface: collider(s), impact_speed_mps: speed });
                }
                _ => {}
            }
        }

        if let Some((tel, whistle)) = g.train.as_mut().and_then(|t| t.sound(a.eye)) {
            a.audio.mix.set_train(tel, whistle);
        }

        if let Some(s) = a.crowd.as_ref().map(|c| &c.stands)
            && let Some(b) = &s.band
        {
            b.sounds(s.clock, &mut a.audio.mix);
        }
        let local_crowd_hist = if let Some(c) = &mut a.crowd {
            c.sound_lag = a.audio.lag();
            c.sounds(&mut a.audio.mix);
            Some(if a.eye.is_finite() { c.crowd_mood_histogram(a.eye) } else { CrowdMoodHistogram::CALM_EMPTY })
        } else {
            None
        };

        // ---- cars: engines, tyres, crashes, ruts and skid marks
        a.wheel_marks.resize(g.garage.cars.len(), [Vec3::splat(f32::MAX); 4]);
        for i in 0..g.garage.cars.len() {
            let car = &g.garage.cars[i];
            let d = car.pos.distance(a.eye);
            let driven = g.driving == Some(i);
            let ai = a.traffic.throttle_of(i);
            let running = (driven || ai.is_some()) && !car.wrecked && car.ride().is_none_or(|r| r.bike().cylinders() > 0);
            let throttle = if driven { input.mv.y.max(0.0) } else { ai.unwrap_or(0.0) };
            let slip = car.wheels.iter().filter(|w| w.contact).map(|w| w.skid).fold(0.0, f32::max);
            let surf = car.wheels.iter().find(|w| w.contact).map_or(Surface::Asphalt, |w| w.surface);
            if (running || car.vel.length() > 1.0) && d < 160.0 {
                let cyl = match (car.ride(), car.archetype) {
                    (Some(r), _) => r.bike().cylinders(),
                    (_, foreplay_gameplay::VehicleArchetype::VanguardMuscle) => 8,
                    (_, foreplay_gameplay::VehicleArchetype::ApexGT) => 6,
                    _ => 4,
                };
                a.audio.mix.set_engine(i as u32, EngineTelemetry { pos: car.pos, vel: car.vel, rpm: car.rpm, load: throttle, slip, speed: car.vel.length(), surface: step_surface(surf, false), cylinders: cyl, running });
            }
            for e in car.events() {
                match *e {
                    VehicleEvent::Impact { point, normal, impulse } => {
                        a.bus.publish(GameplayEvent::VehicleImpact { vehicle_id: i as u64, position: point.to_array(), normal: normal.to_array(), surface: ColliderSurfaceType::Metal, impulse });
                    }
                    VehicleEvent::GlassShattered { pos, .. } => a.audio.mix.play(IslandSound::Glass { pos }),
                    VehicleEvent::Exploded { pos } => {
                        a.audio.mix.play(IslandSound::Explosion { pos });
                        if let Some(edge) = a.society.nearest_edge(&a.traffic, pos, 60.0) {
                            let _ = a.society.report_incident(HostIncident::Fire { edge, severity_u8: 3 });
                        }
                    }
                    VehicleEvent::Landed { speed } if speed > 3.0 => a.audio.mix.play(IslandSound::Crash { pos: car.pos, impulse: speed * 40.0 }),
                    _ => {}
                }
            }
            if d > 45.0 {
                continue;
            }
            for (k, w) in car.wheels.iter().enumerate() {
                if !w.contact {
                    a.wheel_marks[i][k] = Vec3::splat(f32::MAX);
                    continue;
                }
                let s = step_surface(w.surface, wet_ground);
                let last = a.wheel_marks[i][k];
                let moved = w.contact_point.distance(last);
                let skid = car.tyres[k].mark > 0.35;
                if moved > 0.22 && moved < 3.0 && (soft(s) || skid) {
                    let v = Vec2::new(car.vel.x, car.vel.z);
                    let depth = if soft(s) { if s == StepSurface::WetSand || s == StepSurface::Dirt { 0.05 } else { 0.035 } } else { 0.0 };
                    a.stamps.push(GroundStamp { pos: w.contact_point, radius: 0.16, depth, vel: v, soft: s == StepSurface::WetSand || s == StepSurface::Dirt });
                    a.wheel_marks[i][k] = w.contact_point;
                } else if moved >= 3.0 {
                    a.wheel_marks[i][k] = w.contact_point;
                }
            }
        }

        // ---- the skateboard
        if let Some(s) = g.skate.as_ref() {
            let grinding = matches!(s.rig.state, foreplay_physics::skate_v2::SkateState::Grinding);
            let p = s.feet();
            let rough = match world.surface(p.x, p.z) {
                Surface::Asphalt => 0.35,
                Surface::Cobble => 0.9,
                _ => 0.6,
            };
            a.audio.mix.set_skate(Some((p, s.speed(), rough, grinding, s.speed())));
            for e in &s.events {
                match e {
                    super::skate::SkateEvent::Popped(_) => a.audio.mix.play(IslandSound::SkatePop { pos: p }),
                    super::skate::SkateEvent::Landed(_) => a.audio.mix.play(IslandSound::SkateLand { pos: p, hard: false }),
                    super::skate::SkateEvent::Bailed => a.audio.mix.play(IslandSound::SkateLand { pos: p, hard: true }),
                    _ => {}
                }
            }
        } else {
            a.audio.mix.set_skate(None);
        }

        // ---- UI blips
        if input.choice != 0 && pi.choice == 0 {
            a.audio.mix.play(IslandSound::UiBlip { kind: 0 });
        }
        if (input.inventory && !pi.inventory) || (input.vehicle && !pi.vehicle) {
            a.audio.mix.play(IslandSound::UiBlip { kind: 1 });
        }

        // ---- thunder rolls in at the speed of sound
        for s in a.weather.take_new_strikes() {
            a.thunder.push((s.dist / 343.0, s.dist));
        }
        let mut due = Vec::new();
        a.thunder.retain_mut(|(t, d)| {
            *t -= DT;
            if *t <= 0.0 {
                due.push(*d);
                false
            } else {
                true
            }
        });
        for d in due {
            a.audio.mix.play(IslandSound::Thunder { distance_m: d });
        }

        // ---- the event bus: sounds and prints
        let events: Vec<GameplayEvent> = a.bus.drain(&mut a.cursor).map(|r| r.event).collect();
        for ev in events {
            match ev {
                GameplayEvent::Footstep { position, surface, speed_mps, .. } => {
                    let p = Vec3::from(position);
                    let s = from_collider(surface);
                    a.audio.mix.play(IslandSound::Footstep { pos: p, surface: s, speed: speed_mps });
                }
                GameplayEvent::Landing { position, surface, impact_speed_mps, .. } => {
                    let p = Vec3::from(position);
                    a.audio.mix.play(IslandSound::Footstep { pos: p, surface: from_collider(surface), speed: impact_speed_mps * 1.5 });
                    if soft(from_collider(surface)) {
                        a.stamps.push(GroundStamp { pos: p, radius: 0.32, depth: 0.06, vel: Vec2::ZERO, soft: true });
                    }
                }
                GameplayEvent::WaterEntry { position, velocity, .. } => {
                    a.audio.mix.play(IslandSound::Splash { pos: Vec3::from(position), intensity: (-velocity[1] / 6.0).clamp(0.2, 1.4) });
                }
                GameplayEvent::WeaponFire { weapon_id, .. } => a.audio.mix.play(IslandSound::Gunshot { weapon: weapon_id as u8 }),
                GameplayEvent::VehicleImpact { position, impulse, .. } => {
                    if impulse > 60.0 {
                        a.audio.mix.play(IslandSound::Crash { pos: Vec3::from(position), impulse });
                    }
                }
                _ => {}
            }
        }
        if a.stamps.len() > 512 {
            let cut = a.stamps.len() - 512;
            a.stamps.drain(..cut);
        }

        // ---- ambience (every quarter second)
        a.amb_t -= DT;
        if a.amb_t <= 0.0 {
            a.amb_t = 0.25;
            let e = a.eye;
            // shore distance: the nearest sea sample on rings around the ears
            let mut shore = 400.0;
            'r: for r in [0.0f32, 8.0, 18.0, 35.0, 60.0, 100.0, 160.0, 250.0, 400.0] {
                for k in 0..12 {
                    let ang = k as f32 / 12.0 * std::f32::consts::TAU;
                    if lay.h(e.x + ang.cos() * r, e.z + ang.sin() * r) < 0.0 {
                        shore = r;
                        break 'r;
                    }
                }
            }
            a.shore = shore;
            let m = lay.masks(e.x, e.z);
            let veg = (m.forest * 0.8 + (1.0 - m.road.max(m.paved)) * 0.45).clamp(0.0, 1.0);
            let under = world.water(e.x, e.z, t).map_or(0.0, |w| (w.height - e.y).max(0.0));
            let st = a.weather.state;
            a.audio.mix.set_ambience(IslandAmbience {
                distance_to_shore_m: shore,
                wave_energy: 0.35 + st.surf_chop * 1.2,
                rain: st.rain_intensity,
                wind_mps: super::weather::wind_at(env.wind, e, t, super::weather::canopy(lay, e)).length(),
                daylight: 1.0 - a.weather.night(),
                vegetation: veg,
                underwater_depth_m: under,
                airspeed_mps: if matches!(anim.mode, AvatarMode::Wingsuit | AvatarMode::Parachute | AvatarMode::Air) { anim.velocity.length() } else { 0.0 },
                wingsuit: matches!(anim.mode, AvatarMode::Wingsuit),
            });
            if a.tick < 40 {
                a.audio.mix.snap_ambience();
            }
            a.society.set_listener_distance_m(nearest_plaza_distance_m(lay, e));
            a.society_hist = a.society.push_acoustics(&mut a.audio);
            if let Some(local) = local_crowd_hist {
                a.audio.apply_society_acoustics(merge_crowd_histograms(local, a.society_hist));
            }
        } else if let Some(local) = local_crowd_hist {
            a.audio.apply_society_acoustics(merge_crowd_histograms(local, a.society_hist));
        }
        a.audio.tick(DT);
    }

    /// Everybody in town and at the games takes a pose for the next [`Self::frame`], seen from `eye`.
    pub fn pose_people(&mut self, eye: Vec3, world: &IslandWorld, garage: &Garage, t: f32) {
        use crate::workers::both;
        let (crowd, games, birds, beasts) = (&mut self.crowd, &mut self.games, &self.birds, &self.beasts);
        let (riders, traffic, out) = (&mut self.riders, &self.traffic, &mut self.bailout.people);
        let town = || {
            let Some(c) = crowd.as_mut() else { return Default::default() };
            // Feet on what is drawn, like the hero's.
            let seen = crate::play::hero::ground::built_roads(world.lay).map(|roads| crate::play::hero::ground::FootGround { world, roads });
            c.draws(eye, seen.as_ref().map_or(world as &(dyn foreplay_gameplay::WorldQuery + Sync), |s| s), t)
        };
        let at_wheels = || {
            let Some(r) = riders.as_mut() else { return Vec::new() };
            let mut all = r.draws(traffic.at_the_wheel(), garage, eye, world, t);
            all.extend(r.outside(out, eye, world, t));
            all
        };
        let people = || both(town, || games.draws(eye, t));
        let others = || both(at_wheels, || both(|| birds.draws(eye, t), || beasts.draws(eye, t)));
        let (((townsfolk, textured), players), (riders, (birds, beasts))) = both(people, others);
        self.posed = (townsfolk, textured, players, [birds, beasts, riders]);
    }

    /// Frame hook: lighting environment, ground marks, rain, traffic and crowd
    /// bodies, the listener, the clock on the HUD.
    pub fn frame(g: &mut IslandGame, frame: &mut PlayFrame, dt: f32, t: f32) {
        let scene = g.alive.scene.clone();
        let world = IslandWorld::new(&scene.layout);
        let a = &mut g.alive;
        if a.live {
            a.audio.start_device();
        }
        let eye = frame.view.eye;
        a.look = (frame.view.target - eye).normalize_or(Vec3::NEG_Z);
        let vel = match a.prev_eye {
            Some(p) if dt > 0.0 => (eye - p) / dt,
            _ => Vec3::ZERO,
        };
        a.prev_eye = Some(eye);
        a.eye = eye;
        a.audio.mix.set_listener(eye, a.look, vel);
        let env = a.weather.env();
        frame.env = env;
        frame.ground_stamps = std::mem::take(&mut a.stamps);
        // passers-by, posed by [`Self::pose_people`]
        let (townsfolk, textured, players, others) = std::mem::take(&mut a.posed);
        frame.draws.extend(townsfolk);
        frame.textured.extend(textured);
        if let Some(c) = a.crowd.as_ref() {
            frame.trample.extend(c.walkers.iter().filter(|w| w.inside.is_none() && w.pos.distance(eye) < 40.0).map(|w| (w.pos + Vec3::Y * 0.1, 0.3)));
        }
        frame.draws.extend(players);
        frame.draws.extend(others.into_iter().flatten());
        frame.trample.extend(a.games.positions().iter().filter(|p| p.distance(eye) < 40.0).map(|p| (*p + Vec3::Y * 0.1, 0.3)));
        // rain: splashes on the ground around the camera, lightning bolts
        let mut segs = Vec::new();
        let n_splash = (env.rain * 220.0) as usize;
        for _ in 0..n_splash {
            let ang = a.rand() * std::f32::consts::TAU;
            let r = a.rand().sqrt() * 14.0;
            let x = eye.x + ang.cos() * r;
            let z = eye.z + ang.sin() * r;
            let y = world.ground_below(Vec3::new(x, eye.y + 2.0, z));
            if (y - eye.y).abs() > 12.0 {
                continue;
            }
            let hgt = 0.04 + a.rand() * 0.07;
            segs.push(RainSeg { a: [x, y + 0.01, z, 0.03 + a.rand() * 0.03], b: [x, y + hgt, z, 0.0], col: [1.0, 1.0, 1.0, 0.5] });
        }
        for s in &a.weather.strikes {
            if s.age > 0.35 {
                continue;
            }
            let k = (1.0 - s.age / 0.35).max(0.0);
            let mut h = s.seed;
            let mut rnd = || {
                h ^= h << 13;
                h ^= h >> 17;
                h ^= h << 5;
                (h % 10_000) as f32 / 10_000.0 - 0.5
            };
            let mut p = Vec3::new(s.pos.x + rnd() * 200.0, 1100.0, s.pos.z + rnd() * 200.0);
            let steps = 16;
            for i in 0..steps {
                let left = steps - i;
                let to = Vec3::new(s.pos.x, 0.0, s.pos.z);
                let mut q = p + (to - p) / left as f32;
                q.x += rnd() * 90.0;
                q.z += rnd() * 90.0;
                if i == steps - 1 {
                    q = to;
                }
                segs.push(RainSeg { a: [p.x, p.y, p.z, 5.0], b: [q.x, q.y, q.z, 1.0], col: [0.85, 0.9, 1.0, 6.0 * k] });
                if i == 5 || i == 9 {
                    // a branch
                    let br = q + Vec3::new(rnd() * 260.0, -180.0, rnd() * 260.0);
                    segs.push(RainSeg { a: [q.x, q.y, q.z, 3.0], b: [br.x, br.y, br.z, 1.0], col: [0.8, 0.85, 1.0, 3.0 * k] });
                }
                p = q;
            }
        }
        a.rain.env = env;
        a.rain.segs = segs;
        if a.live {
            a.audio.pump();
        }
    }
}

// ---------------------------------------------------------------------------
// GPU rain
// ---------------------------------------------------------------------------

/// A lit line segment: `a` = (xyz, width), `b` = (xyz, kind: 0 splash,
/// 1 lightning), `col` = rgb + intensity.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RainSeg {
    pub a: [f32; 4],
    pub b: [f32; 4],
    pub col: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct RainUniforms {
    view_proj: [[f32; 4]; 4],
    cam: [f32; 4],
    wind: [f32; 4],
    light: [f32; 4],
}

const RAIN_WGSL: &str = r#"
struct U { vp: mat4x4f, cam: vec4f, wind: vec4f, light: vec4f }
@group(0) @binding(0) var<uniform> u: U;
struct VO { @builtin(position) p: vec4f, @location(0) uv: vec2f, @location(1) col: vec4f }

fn hash(n: u32) -> f32 {
    var x = n * 747796405u + 2891336453u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    x = (x >> 22u) ^ x;
    return f32(x) / 4294967295.0;
}

fn quad(a: vec3f, b: vec3f, w: f32, vi: u32) -> vec4f {
    let ax = b - a;
    let side = normalize(cross(ax, u.cam.xyz - a) + vec3f(1e-5, 0.0, 0.0)) * w;
    let along = select(0.0, 1.0, vi >= 2u);
    let s = select(-1.0, 1.0, (vi & 1u) == 1u);
    return u.vp * vec4f(mix(a, b, along) + side * s, 1.0);
}

// falling streaks, generated from the instance index in a box that follows the camera
@vertex fn vs_rain(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VO {
    let bx = vec3f(34.0, 24.0, 34.0);
    let seed = vec3f(hash(ii * 3u), hash(ii * 3u + 1u), hash(ii * 3u + 2u));
    let fall = 8.5 + seed.y * 2.5;
    let vel = vec3f(u.wind.x, -fall, u.wind.y);
    let origin = u.cam.xyz - bx * 0.5;
    var p = seed * bx + vel * u.cam.w;
    p = p - bx * floor(p / bx);
    p = origin + p;
    let dir = normalize(vel);
    let len = 0.25 + length(vel) * 0.03;
    let d = distance(p, u.cam.xyz);
    var o: VO;
    o.p = quad(p, p + dir * len, 0.0045 + d * 0.0009, vi);
    o.uv = vec2f(select(0.0, 1.0, (vi & 1u) == 1u), select(0.0, 1.0, vi >= 2u));
    let fade = smoothstep(0.6, 2.0, d) * (1.0 - smoothstep(10.0, 17.0, d));
    o.col = vec4f(u.light.rgb, u.wind.z * fade * (0.5 + 0.5 * seed.x));
    return o;
}

struct SegIn { @location(0) a: vec4f, @location(1) b: vec4f, @location(2) col: vec4f }

@vertex fn vs_seg(@builtin(vertex_index) vi: u32, s: SegIn) -> VO {
    var o: VO;
    o.p = quad(s.a.xyz, s.b.xyz, s.a.w, vi);
    o.uv = vec2f(select(0.0, 1.0, (vi & 1u) == 1u), select(0.0, 1.0, vi >= 2u));
    if (s.b.w > 0.5) {
        o.col = s.col; // lightning: own colour and intensity
    } else {
        o.col = vec4f(u.light.rgb * 1.4, s.col.a * u.wind.z);
    }
    return o;
}

@fragment fn fs(i: VO) -> @location(0) vec4f {
    let across = 1.0 - abs(i.uv.x * 2.0 - 1.0);
    let core = pow(across, 2.0);
    let a = i.col.a * core;
    return vec4f(i.col.rgb * a, 0.0);
}
"#;

/// Rain streaks, splashes and lightning, drawn after the opaque scene
/// (additive, depth-tested against the scene, no depth writes).
#[derive(Default)]
pub struct RainPass {
    pub env: Env,
    pub segs: Vec<RainSeg>,
    gpu: Option<RainGpu>,
}

impl std::fmt::Debug for RainPass {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RainPass").field("rain", &self.env.rain).field("segs", &self.segs.len()).finish()
    }
}

struct RainGpu {
    rain: wgpu::RenderPipeline,
    seg: wgpu::RenderPipeline,
    ubuf: wgpu::Buffer,
    bg: wgpu::BindGroup,
    sbuf: wgpu::Buffer,
    cap: usize,
}

/// Streaks at full rain.
const MAX_STREAKS: u32 = 9000;

impl RainPass {
    /// Gives away the part that draws: another pass, to be given `env` and `segs` for each frame.
    /// `None` before [`OverlayPass::prepare`] and the second time.
    pub fn painter(&mut self) -> Option<Self> {
        self.gpu.take().map(|gpu| Self { gpu: Some(gpu), ..Default::default() })
    }
}

impl OverlayPass for RainPass {
    fn prepare(&mut self, device: &wgpu::Device, _queue: &wgpu::Queue, hdr_format: wgpu::TextureFormat) {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("rain"), source: wgpu::ShaderSource::Wgsl(RAIN_WGSL.into()) });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rain bgl"),
            entries: &[wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::VERTEX_FRAGMENT, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None }],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("rain layout"), bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
        let attrs = wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4, 2 => Float32x4];
        let seg_layout = [Some(wgpu::VertexBufferLayout { array_stride: std::mem::size_of::<RainSeg>() as u64, step_mode: wgpu::VertexStepMode::Instance, attributes: &attrs })];
        let make = |entry: &str, buffers: &[Option<wgpu::VertexBufferLayout>]| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("rain"),
                layout: Some(&layout),
                vertex: wgpu::VertexState { module: &module, entry_point: Some(entry), buffers, compilation_options: Default::default() },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: hdr_format,
                        blend: Some(wgpu::BlendState { color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add }, alpha: wgpu::BlendComponent::OVER }),
                        write_mask: wgpu::ColorWrites::COLOR,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleStrip, cull_mode: None, ..Default::default() },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: crate::render::DEPTH,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let rain = make("vs_rain", &[]);
        let seg = make("vs_seg", &seg_layout);
        let ubuf = device.create_buffer(&wgpu::BufferDescriptor { label: Some("rain u"), size: std::mem::size_of::<RainUniforms>() as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("rain bg"), layout: &bgl, entries: &[wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() }] });
        let cap = 512;
        let sbuf = device.create_buffer(&wgpu::BufferDescriptor { label: Some("rain segs"), size: (cap * std::mem::size_of::<RainSeg>()) as u64, usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        self.gpu = Some(RainGpu { rain, seg, ubuf, bg, sbuf, cap });
    }

    fn record(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, hdr: &wgpu::TextureView, depth: &wgpu::TextureView, view_proj: Mat4, cam_pos: Vec3, time: f32) {
        let env = self.env;
        let streaks = (env.rain * MAX_STREAKS as f32) as u32;
        if (streaks == 0 && self.segs.is_empty()) || depth.texture().format() != crate::render::DEPTH {
            return;
        }
        let Some(g) = self.gpu.as_mut() else { return };
        // drops catch the sky light, the lamps at night and the lightning
        let sky = env.sky_tint * (env.sky_scale * 0.55 + env.ambient * 0.15) + Vec3::new(1.0, 0.7, 0.45) * env.night * 0.05 + Vec3::splat(env.flash * 1.5);
        let air = super::weather::wind_at(env.wind, cam_pos, time, 0.0);
        let u = RainUniforms { view_proj: view_proj.to_cols_array_2d(), cam: [cam_pos.x, cam_pos.y, cam_pos.z, time], wind: [air.x * 0.6, air.y * 0.6, env.rain.min(1.0) * 0.55, 0.0], light: [sky.x, sky.y, sky.z, 0.0] };
        queue.write_buffer(&g.ubuf, 0, bytemuck::bytes_of(&u));
        if self.segs.len() > g.cap {
            g.cap = self.segs.len().next_power_of_two();
            g.sbuf = device.create_buffer(&wgpu::BufferDescriptor { label: Some("rain segs"), size: (g.cap * std::mem::size_of::<RainSeg>()) as u64, usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        }
        if !self.segs.is_empty() {
            queue.write_buffer(&g.sbuf, 0, bytemuck::cast_slice(&self.segs));
        }
        let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("rain"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: hdr, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store } })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: depth, depth_ops: None, stencil_ops: None }),
            ..Default::default()
        });
        rp.set_bind_group(0, &g.bg, &[]);
        if streaks > 0 {
            rp.set_pipeline(&g.rain);
            rp.draw(0..4, 0..streaks);
        }
        if !self.segs.is_empty() {
            rp.set_pipeline(&g.seg);
            rp.set_vertex_buffer(0, g.sbuf.slice(..));
            rp.draw(0..4, 0..self.segs.len() as u32);
        }
    }
}
