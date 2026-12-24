//! The island's driving reactions, fed by the rig's per-tyre
//! [`foreplay_gameplay::SurfaceResponse`]s and its events: tyre dust, mud
//! clods and water spray as Gaussian causal splats (24 Hz per wheel, from the
//! same response the tyre solve used), tyre smoke, scrape sparks, crash dust,
//! engine smoke (grey, then black) and fire, explosions that throw nearby
//! cars and props, the reactive street props ([`Smash`]), bullets denting
//! cars, and the per-wheel telemetry HUD.

use super::Garage;
use crate::play::causal::{CausalFields, ImpulseKind};
use crate::play::combat::{HitSphere, CAR_ID_BASE};
use crate::play::smash::Smash;
use crate::play::{DynDraw, HudRect, HudText};
use bevy_math::{Vec2, Vec3};
use foreplay_fps::ballistics::{HitZone, SurfaceMaterial};
use foreplay_gameplay::vehicle::Fault;
use foreplay_gameplay::{Vehicle, VehicleEvent, WorldQuery, SIM_DT};

/// What the reactions did this tick that the game must apply.
#[derive(Clone, Debug, Default)]
pub struct ReactOut {
    /// Explosion centres this tick (bodies nearby react physically).
    pub blasts: Vec<Vec3>,
    /// Damage to the player on foot (explosions).
    pub player_damage: f32,
    /// Camera shake to add.
    pub shake: f32,
    /// Seconds for which the cars all but stand still, so that a hard hit can be felt.
    pub stop: f32,
    /// Something blew up (for a toast).
    pub exploded: bool,
    /// What broke under the hood of the car being driven.
    pub failed: Vec<Fault>,
}

/// Per-car FX state.
#[derive(Clone, Copy, Debug, Default)]
struct CarFx {
    tyre_acc: f32,
    smoke_acc: f32,
    steam_acc: f32,
    scrape_ready: f32,
    /// Where the last hard hit was (on the car), and until when its metal still grinds there.
    hit_at: Vec3,
    grinds: f32,
}

/// Driving reactions of the island.
#[derive(Debug)]
pub struct DriveReact {
    pub smash: Smash,
    /// Knockable roadside palms and street lamps.
    pub flora: crate::play::flora::Flora,
    /// Water, oil and petrol on the road.
    pub stains: super::stains::Stains,
    cars: Vec<CarFx>,
    time: f32,
    dust_ready: f32,
    part_dust_ready: f32,
    hit_ready: f32,
    hit: Vec3,
}

impl DriveReact {
    #[must_use]
    pub fn new(smash: Smash) -> Self {
        Self { smash, flora: crate::play::flora::Flora::default(), stains: super::stains::Stains::default(), cars: Vec::new(), time: 0.0, dust_ready: 0.0, part_dust_ready: 0.0, hit_ready: 0.0, hit: Vec3::ZERO }
    }

    /// One 120 Hz tick after the garage stepped.
    pub fn step(&mut self, garage: &mut Garage, causal: &mut CausalFields, world: &dyn WorldQuery, driving: Option<usize>, player: Vec3) -> ReactOut {
        let dt = SIM_DT;
        self.time += dt;
        let t = self.time;
        let mut out = ReactOut::default();
        self.cars.resize(garage.cars.len(), CarFx::default());

        // ---- props the cars plough through
        self.smash.step(&mut garage.cars, world, dt);
        for h in self.smash.take_hits() {
            causal.prop_hit(h.pos, h.vel, (h.impulse / 600.0).clamp(0.3, 2.0) * if h.broke { 1.3 } else { 0.8 }, h.fx);
            if let Some(i) = driving {
                if garage.cars[i].pos.distance(h.pos) < 6.0 {
                    out.shake += (h.impulse / 9000.0).min(0.25);
                }
            }
        }

        // ---- palms that bend or snap, lamps that fold over
        self.flora.step(&mut garage.cars, world, dt);
        for h in self.flora.take_hits() {
            causal.prop_hit(h.pos + Vec3::Y * 0.8, h.vel, (h.impulse / 4000.0).clamp(0.2, 0.9) * if h.broke { 1.0 } else { 0.5 }, h.fx);
            if let Some(i) = driving
                && garage.cars[i].pos.distance(h.pos) < 6.0
            {
                out.shake += if h.broke { 0.3 } else { 0.12 };
            }
        }

        // ---- events
        let mut blasts: Vec<Vec3> = Vec::new();
        for i in 0..garage.cars.len() {
            let car = &garage.cars[i];
            for e in car.events().to_vec() {
                match e {
                    VehicleEvent::Impact { point, impulse, .. } if impulse > 3000.0 => {
                        // one dust burst per crash, not one per contact tick
                        if t >= self.dust_ready {
                            self.dust_ready = t + 0.6;
                            causal.impulse(point, (impulse / 12000.0).clamp(0.4, 1.5), ImpulseKind::CrashDust);
                        }
                        if impulse > 8000.0 {
                            let fx = &mut self.cars[i];
                            (fx.hit_at, fx.grinds) = (car.rot.inverse() * (point - car.pos), t + 0.2);
                            // (both cars tell of the same hit)
                            if t >= self.hit_ready || self.hit.distance(point) > 5.0 {
                                (self.hit_ready, self.hit) = (t + 0.3, point);
                                causal.crash_burst(point, car.vel * 0.6, impulse / 30_000.0);
                                let seen = driving.map_or(player, |d| garage.cars[d].pos).distance(point);
                                out.stop = out.stop.max(0.03 * (impulse / 25_000.0).min(1.0) * (1.0 - seen / 60.0).max(0.0));
                                out.shake += (impulse / 60_000.0).min(0.5) / (1.0 + seen / 8.0);
                            }
                        }
                        if Some(i) == driving {
                            out.shake += impulse / 20000.0;
                        }
                    }
                    VehicleEvent::PartDetached { pos, .. } | VehicleEvent::GlassShattered { pos, .. } => {
                        // a crash sheds many parts in one tick: a few puffs, not a whiteout
                        if t >= self.part_dust_ready {
                            self.part_dust_ready = t + 0.25;
                            causal.impulse(pos, 0.25, ImpulseKind::ImpactDust);
                        }
                    }
                    VehicleEvent::Scrape { pos, intensity } => {
                        let fx = &mut self.cars[i];
                        if t >= fx.scrape_ready && intensity > 0.15 {
                            fx.scrape_ready = t + 0.05;
                            causal.scrape_sparks(pos, car.vel, intensity);
                        }
                    }
                    // the scrape that comes with a hard strike throws the sparks
                    VehicleEvent::RimStrike { joules, .. } if Some(i) == driving => out.shake += (joules / 8000.0).min(0.4),
                    VehicleEvent::TyreBurst { pos, .. } | VehicleEvent::TyreShed { pos, .. } => {
                        causal.impulse(pos, 0.3, ImpulseKind::ImpactDust);
                        if Some(i) == driving {
                            out.shake += 0.15;
                        }
                    }
                    VehicleEvent::Failed { fault } if Some(i) == driving => out.failed.push(fault),
                    VehicleEvent::Exploded { pos } => blasts.push(pos),
                    _ => {}
                }
            }
        }
        for c in blasts {
            out.exploded = true;
            out.blasts.push(c);
            causal.impulse(c + Vec3::Y * 0.6, 1.7, ImpulseKind::Explosion);
            for car in &mut garage.cars {
                if car.pos.distance(c) > 0.5 {
                    car.blast(c, 1.0);
                }
            }
            self.smash.blast(c, 1.0);
            let d = player.distance(c);
            out.player_damage += (80.0 / (1.0 + d * d / 16.0)).max(0.0) * if d < 14.0 { 1.0 } else { 0.0 };
            out.shake += (1.6 / (1.0 + d / 10.0)).min(1.0);
        }

        // ---- per car: tyre contact FX, engine smoke and fire
        for (i, car) in garage.cars.iter().enumerate() {
            let fx = &mut self.cars[i];
            let speed = car.vel.length();
            if t < fx.grinds && t >= fx.scrape_ready {
                fx.scrape_ready = t + 0.03;
                causal.scrape_sparks(car.pos + car.rot * fx.hit_at, car.vel, 1.0);
            }
            // tyres at 24 Hz (xtricky contact projection)
            fx.tyre_acc += dt * 24.0;
            if fx.tyre_acc >= 1.0 {
                fx.tyre_acc -= 1.0;
                if speed > 0.4 || car.wheels.iter().any(|w| w.omega.abs() * car.spec.wheel_radius_m > 1.0) {
                    let fwd = car.forward();
                    for (w, tyre) in car.wheels.iter().zip(&car.tyres) {
                        if !w.contact || !w.attached {
                            continue;
                        }
                        let r = &w.response;
                        let slip = w.slip_ratio.abs().max(w.slip_angle.abs() * 0.6);
                        let y = r.dust.max(r.plume).max(r.splash).max(r.mud) * (1.0 + slip);
                        let spin = w.omega.abs() * car.spec.wheel_radius_m;
                        let kick_speed = (speed.max(spin) * (0.35 + slip)).min(8.0);
                        let side = car.rot * Vec3::X;
                        if y > 0.04 {
                            let kick = -fwd * kick_speed * w.omega.signum().max(0.0).max(0.3) + Vec3::Y * 0.2;
                            let k = (speed / 8.0).min(1.0) + slip;
                            causal.tyre_contact(w.contact_point, kick, side, (r.dust.max(r.plume * 0.8) * k).min(1.2), r.mud * k, r.splash * (speed / 3.0).min(1.5), r.tint);
                        }
                        // rubber smokes when it is hot enough, thrown back off the tread
                        if tyre.smoke > 0.03 {
                            let thrown = -fwd * (w.omega * car.spec.wheel_radius_m - car.forward_speed()).clamp(-6.0, 6.0) * 0.35;
                            causal.tyre_smoke(w.contact_point, car.vel + thrown, tyre.smoke);
                        }
                    }
                }
            }
            // water on hot iron: white steam out of the grille and round the hood
            let steam = car.bay.as_ref().filter(|_| !car.wrecked && !car.burning).map_or(0.0, |b| b.steam());
            if steam > 0.05 {
                fx.steam_acc += dt * (4.0 + 9.0 * steam);
                if fx.steam_acc >= 1.0 {
                    fx.steam_acc -= 1.0;
                    let [_, hy, hz] = car.spec.half_extents;
                    causal.steam(car.pos + car.forward() * hz * 0.8 + car.up() * hy * 0.8, car.vel, steam);
                }
            }
            // engine bay: grey -> black smoke -> fire; a wreck burns then smoulders
            let smoke = car.smoke_level();
            if smoke > 0.0 || car.burning {
                fx.smoke_acc += dt * if car.burning { 12.0 } else { 6.0 + 6.0 * smoke };
                if fx.smoke_acc >= 1.0 {
                    fx.smoke_acc -= 1.0;
                    let [_, hy, hz] = car.spec.half_extents;
                    let bay = if car.wrecked { car.pos + Vec3::Y * 0.3 } else { car.pos + car.forward() * hz * 0.62 + car.up() * hy };
                    let flames = car.burning && (!car.wrecked || car.burn_t < 28.0);
                    let level = if car.wrecked { 1.0 } else { smoke.max(0.6 * f32::from(u8::from(car.burning))) };
                    if !car.wrecked || car.burn_t < 75.0 {
                        causal.engine_smoke(bay, car.vel, level, flames);
                    }
                }
            }
        }
        self.stains.step(&garage.cars, world, dt);
        out.shake = out.shake.min(1.0);
        out
    }

    /// Hit spheres for the cars near `player` (3 along each body).
    #[must_use]
    pub fn car_targets(garage: &Garage, player: Vec3) -> Vec<HitSphere> {
        let mut v = Vec::new();
        for (i, c) in garage.cars.iter().enumerate() {
            if c.pos.distance(player) > 160.0 || c.wrecked {
                continue;
            }
            let [hx, hy, hz] = c.spec.half_extents;
            let r = hx.max(hy + c.spec.cabin_height_m * 0.5);
            for k in 0..3 {
                let z = (k as f32 - 1.0) * (hz - r * 0.6).max(0.0);
                let center = c.pos + c.rot * Vec3::new(0.0, c.spec.cabin_height_m * 0.3, z);
                v.push(HitSphere { id: CAR_ID_BASE + i as u64 * 4 + k, center, radius: r, zone: HitZone::Torso, surface: SurfaceMaterial::Metal });
            }
        }
        v
    }

    /// Prop draws (standing props merged, loose bodies and pieces).
    pub fn draws(&mut self, eye: Vec3, out: &mut Vec<DynDraw>) {
        self.smash.draws(eye, out);
        self.flora.draws(eye, 160.0, out);
        self.stains.draws(eye, out);
    }

    /// Compact per-wheel telemetry for the driven car.
    #[must_use]
    pub fn telemetry(car: &Vehicle) -> (Vec<HudText>, Vec<HudRect>) {
        let dim = [0.88, 0.93, 0.97, 0.86];
        let mut texts = Vec::new();
        let mut rects = vec![HudRect { pos: Vec2::new(0.015, 0.775), size: Vec2::new(0.38, 0.165), rgba: [0.0, 0.0, 0.0, 0.38] }];
        let names = ["FL", "FR", "RL", "RR"];
        texts.push(HudText { pos: Vec2::new(0.022, 0.782), size_px: 12.0, rgba: [1.0, 0.95, 0.75, 0.9], text: "TYRE  load   ground        mu   slip  sink  pts  grip".into() });
        for (k, w) in car.wheels.iter().enumerate() {
            let line = if !w.attached {
                format!("{}  -- wheel gone --", names[k])
            } else if !w.contact {
                format!("{}  air", names[k])
            } else {
                let (mu_l, _) = w.response.mu_at(w.omega * car.spec.wheel_radius_m - car.forward_speed(), 0.0);
                format!(
                    "{}  {:4.1}kN  {:<12} {:.2}  {:+.2}  {:2.0}cm  {:2}  {:3.0}%{}",
                    names[k],
                    w.load / 1000.0,
                    w.response.label(),
                    mu_l * car.spec.tire_grip,
                    w.slip_ratio,
                    w.sink * 100.0,
                    w.contacts,
                    (w.traction * 100.0).min(150.0),
                    if w.sidewall > 0.0 { " RUB" } else { "" }
                )
            };
            texts.push(HudText { pos: Vec2::new(0.022, 0.807 + k as f32 * 0.024), size_px: 12.0, rgba: dim, text: line });
        }
        // engine health bar: green -> amber -> red, flashing when on fire
        let h = (car.engine_health / 1000.0).clamp(0.0, 1.0);
        let col = if car.burning || car.bay.as_ref().is_some_and(|b| !b.runs()) { [1.0, 0.25, 0.1, 0.95] } else if h < 0.35 { [0.95, 0.4, 0.15, 0.9] } else if h < 0.65 { [0.95, 0.75, 0.2, 0.9] } else { [0.4, 0.9, 0.45, 0.9] };
        rects.push(HudRect { pos: Vec2::new(0.022, 0.912), size: Vec2::new(0.16, 0.011), rgba: [0.0, 0.0, 0.0, 0.5] });
        rects.push(HudRect { pos: Vec2::new(0.024, 0.9145), size: Vec2::new(0.156 * h, 0.006), rgba: col });
        let state = if car.wrecked {
            "WRECKED".to_string()
        } else if car.burning {
            "ENGINE FIRE".to_string()
        } else if car.submerged > 0.6 {
            "ENGINE FLOODED".to_string()
        } else if let Some(f) = car.bay.as_ref().and_then(|b| b.faults().next()) {
            f.says().to_uppercase()
        } else {
            format!("engine {:.0}", car.engine_health)
        };
        let heat = car.bay.as_ref().filter(|b| b.heat > 100.0).map_or(String::new(), |b| format!("  {:.0} °C", b.heat));
        let pen = car.damage.penalties();
        texts.push(HudText {
            pos: Vec2::new(0.19, 0.906),
            size_px: 12.0,
            rgba: col,
            text: format!("{state}{heat}  pull {:+.2}  travel {:.0}/{:.0}/{:.0}/{:.0}%", pen.steer_bias, pen.travel_scale[0] * 100.0, pen.travel_scale[1] * 100.0, pen.travel_scale[2] * 100.0, pen.travel_scale[3] * 100.0),
        });
        (texts, rects)
    }
}
