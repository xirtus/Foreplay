// SPDX-License-Identifier: MPL-2.0
//! Athenaion GTA Gameplay Loop: Combat, 112-Slot Rivals, Enterable Venues,
//! Rooftop Radio Relays, Field Camera & Casebook.
//!
//! Pure-`std` module with `#![forbid(unsafe_code)]` so it can be unit-tested
//! standalone with `rustc --test` or linked directly into `athenaion_open_world`.

#![forbid(unsafe_code)]
#![allow(dead_code)]

use std::f32::consts::{PI, TAU};

/// Total number of rival patrol & rooftop guard slots.
pub const RIVAL_SLOTS: usize = 112;
/// Number of enterable 1950s Greek venues.
pub const VENUE_COUNT: usize = 5;
/// Number of rooftop radio relays to tune.
pub const RELAY_COUNT: usize = 5;
/// Number of key evidence targets required to close the casebook.
pub const EVIDENCE_COUNT: usize = 5;

/// Sidearm magazine capacity (fictional 1950s *Keraunos M54* 9mm).
pub const SIDEARM_MAG_SIZE: u8 = 8;
/// Initial reserve ammunition carried by the player.
pub const SIDEARM_INITIAL_RESERVE: u16 = 48;
/// Maximum player health.
pub const PLAYER_MAX_HEALTH: f32 = 100.0;
/// Maximum wanted/heat star level.
pub const MAX_HEAT_STARS: u8 = 5;

// ---------------------------------------------------------------------------
// Shared Math Helpers
// ---------------------------------------------------------------------------

#[inline]
fn wrap_angle(mut a: f32) -> f32 {
    while a > PI {
        a -= TAU;
    }
    while a < -PI {
        a += TAU;
    }
    a
}

#[inline]
fn dist_sq_xz(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dz = a[2] - b[2];
    dx * dx + dz * dz
}

#[inline]
fn dist_3d(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

#[inline]
fn forward_vec(yaw: f32, pitch: f32) -> [f32; 3] {
    let cp = pitch.cos();
    [-yaw.sin() * cp, pitch.sin(), -yaw.cos() * cp]
}

// ---------------------------------------------------------------------------
// 1. Combat & Rivals
// ---------------------------------------------------------------------------

/// Per-frame gameplay action triggers mapped to the GTA control scheme.
#[derive(Debug, Clone, Copy, Default)]
pub struct CombatInput {
    /// `V`: Draw or holster the 1950s sidearm.
    pub toggle_sidearm: bool,
    /// Aiming down sights (e.g. Right Mouse Button).
    pub aim: bool,
    /// Fire sidearm (e.g. Left Mouse Button).
    pub fire: bool,
    /// `R`: Reload sidearm magazine.
    pub reload: bool,
    /// `Q`: Melee punch.
    pub punch: bool,
    /// `O`: Melee kick.
    pub kick: bool,
    /// `X`: Evasive dodge roll/step.
    pub dodge: bool,
}

/// Active melee strike kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeleeMove {
    Punch,
    Kick,
}

/// Player weapon, melee, and health state.
#[derive(Debug, Clone)]
pub struct PlayerCombatState {
    pub health: f32,
    pub max_health: f32,
    pub sidearm_drawn: bool,
    pub aiming: bool,
    pub mag_ammo: u8,
    pub reserve_ammo: u16,
    pub fire_cooldown: f32,
    pub reload_timer: f32,
    pub melee_cooldown: f32,
    pub dodge_timer: f32,
    pub dodge_cooldown: f32,
    pub active_melee: Option<MeleeMove>,
    pub parked_car_pos: [f32; 3],
    pub parked_car_yaw: f32,
    pub respawn_count: u32,
}

impl PlayerCombatState {
    pub fn new(parked_car_pos: [f32; 3], parked_car_yaw: f32) -> Self {
        Self {
            health: PLAYER_MAX_HEALTH,
            max_health: PLAYER_MAX_HEALTH,
            sidearm_drawn: false,
            aiming: false,
            mag_ammo: SIDEARM_MAG_SIZE,
            reserve_ammo: SIDEARM_INITIAL_RESERVE,
            fire_cooldown: 0.0,
            reload_timer: 0.0,
            melee_cooldown: 0.0,
            dodge_timer: 0.0,
            dodge_cooldown: 0.0,
            active_melee: None,
            parked_car_pos,
            parked_car_yaw,
            respawn_count: 0,
        }
    }

    #[inline]
    pub fn is_reloading(&self) -> bool {
        self.reload_timer > 0.0
    }

    #[inline]
    pub fn is_dodging(&self) -> bool {
        self.dodge_timer > 0.0
    }
}

/// Ballistic projectile / tracer emitted by the sidearm or an armed rival.
#[derive(Debug, Clone, Copy)]
pub struct BallisticProjectile {
    pub pos: [f32; 3],
    pub prev_pos: [f32; 3],
    pub vel: [f32; 3],
    pub damage: f32,
    pub ttl: f32,
    pub from_player: bool,
    pub active: bool,
}

/// Rival AI state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RivalState {
    Patrol,
    Alert,
    Search,
    Pursue,
    Engage,
    Stagger,
    Down,
}

/// A single rival patrol or rooftop guard in the 112-slot pool.
#[derive(Debug, Clone, Copy)]
pub struct RivalSlot {
    pub id: usize,
    pub pos: [f32; 3],
    pub home_pos: [f32; 3],
    pub heading: f32,
    pub span: f32,
    /// `None` for street patrols, `Some(venue_idx)` for rooftop guards.
    pub roof_venue: Option<usize>,
    pub hp: f32,
    pub state: RivalState,
    pub aware_timer: f32,
    pub alert_windup: f32,
    pub attack_cooldown: f32,
    pub stagger_timer: f32,
    pub retire_timer: f32,
    /// Last known player XZ position.
    pub last_known_xz: [f32; 2],
    pub visible_to_player: bool,
    pub active: bool,
}

impl RivalSlot {
    fn new(id: usize, pos: [f32; 3], span: f32, roof_venue: Option<usize>) -> Self {
        Self {
            id,
            pos,
            home_pos: pos,
            heading: PI,
            span,
            roof_venue,
            hp: 100.0,
            state: RivalState::Patrol,
            aware_timer: 0.0,
            alert_windup: 0.0,
            attack_cooldown: 0.0,
            stagger_timer: 0.0,
            retire_timer: 0.0,
            last_known_xz: [pos[0], pos[2]],
            visible_to_player: false,
            active: true,
        }
    }

    fn restore(&mut self) {
        self.pos = self.home_pos;
        self.heading = PI;
        self.hp = 100.0;
        self.state = RivalState::Patrol;
        self.aware_timer = 0.0;
        self.alert_windup = 0.0;
        self.attack_cooldown = 0.0;
        self.stagger_timer = 0.0;
        self.retire_timer = 0.0;
        self.last_known_xz = [self.home_pos[0], self.home_pos[2]];
        self.visible_to_player = false;
        self.active = true;
    }

    /// Apply damage to this rival. Returns `true` if the rival went down.
    pub fn apply_hit(&mut self, damage: f32, attacker_pos: [f32; 3]) -> bool {
        if !self.active || damage <= 0.0 {
            return false;
        }
        self.hp = (self.hp - damage).max(0.0);
        self.last_known_xz = [attacker_pos[0], attacker_pos[2]];
        self.aware_timer = 14.0;
        self.alert_windup = 0.0;
        if self.hp <= 0.0 {
            self.active = false;
            self.state = RivalState::Down;
            self.retire_timer = 32.0;
            self.aware_timer = 0.0;
            true
        } else {
            self.state = RivalState::Stagger;
            self.stagger_timer = 0.36;
            self.attack_cooldown = 0.58;
            false
        }
    }
}

/// Red compass alert arc descriptor for HUD rendering.
#[derive(Debug, Clone, Copy, Default)]
pub struct CompassAlertArc {
    /// Whether any rival is currently alerted/pursuing/engaging.
    pub active: bool,
    /// Relative bearing in radians from player forward (`-PI..=PI`, 0 = ahead).
    pub relative_bearing_rad: f32,
    /// Half-width of the red arc in radians.
    pub arc_half_angle_rad: f32,
    /// Intensity in `0.0..=1.0` (higher when closer or engaging).
    pub intensity: f32,
    /// Count of rivals currently aware of the player.
    pub aware_count: usize,
}

/// Result of a single `CombatAndRivals::step` tick.
#[derive(Debug, Clone, Copy, Default)]
pub struct CombatStepReport {
    pub shots_fired: u32,
    pub melee_hits: u32,
    pub rivals_downed: u32,
    pub player_damage_taken: f32,
    pub player_respawned: bool,
    pub respawn_pos: Option<[f32; 3]>,
}

/// Complete combat, ballistic, 112-slot rival AI, and heat/wanted system.
#[derive(Debug, Clone)]
pub struct CombatAndRivals {
    pub player: PlayerCombatState,
    pub rivals: Vec<RivalSlot>,
    pub projectiles: Vec<BallisticProjectile>,
    pub heat_points: f32,
    pub heat_stars: u8,
    pub heat_decay_delay: f32,
    pub time_sec: f32,
    pub alert_arc: CompassAlertArc,
}

impl CombatAndRivals {
    /// Build the 112-slot rival roster (107 street patrols + 5 rooftop guards)
    /// anchored around the 5 venue rooftops and Old Town / Harbor streets.
    pub fn new(
        parked_car_pos: [f32; 3],
        parked_car_yaw: f32,
        venues: &[Venue; VENUE_COUNT],
    ) -> Self {
        let mut rivals = Vec::with_capacity(RIVAL_SLOTS);

        // 5 rooftop guards (one guarding each rooftop relay).
        for (idx, venue) in venues.iter().enumerate() {
            let guard_pos = [
                venue.relay_pos[0] + 3.0,
                venue.roof_y,
                venue.relay_pos[2] - 2.5,
            ];
            rivals.push(RivalSlot::new(idx, guard_pos, 2.5, Some(idx)));
        }

        // 107 deterministic street patrol slots across Old Town & Harbor blocks.
        let mut slot_id = rivals.len();
        let mut ring = 0i32;
        while rivals.len() < RIVAL_SLOTS {
            let i = (ring % 11) - 5;
            let j = (ring / 11) - 4;
            let side = if (i + j) & 1 != 0 { 1.0 } else { -1.0 };
            let x = i as f32 * 85.0 + side * 8.5;
            let z = j as f32 * 85.0 + 16.0;
            let span = 2.0 + ((slot_id % 4) as f32) * 1.1;
            rivals.push(RivalSlot::new(slot_id, [x, 0.0, z], span, None));
            slot_id += 1;
            ring += 1;
        }

        Self {
            player: PlayerCombatState::new(parked_car_pos, parked_car_yaw),
            rivals,
            projectiles: Vec::with_capacity(32),
            heat_points: 0.0,
            heat_stars: 0,
            heat_decay_delay: 0.0,
            time_sec: 0.0,
            alert_arc: CompassAlertArc::default(),
        }
    }

    /// Raise wanted/heat level (`0..=5` stars).
    pub fn add_heat(&mut self, points: f32) {
        self.heat_points = (self.heat_points + points).clamp(0.0, 50.0);
        self.heat_stars = ((self.heat_points / 10.0).ceil() as u8).min(MAX_HEAT_STARS);
        self.heat_decay_delay = 8.0;
    }

    /// Alert nearby rivals within `radius_m` of `origin`.
    pub fn alert_rivals_near(&mut self, origin: [f32; 3], radius_m: f32) {
        let r2 = radius_m * radius_m;
        for rival in &mut self.rivals {
            if !rival.active {
                continue;
            }
            if (rival.pos[1] - origin[1]).abs() > 5.0 {
                continue;
            }
            if dist_sq_xz(rival.pos, origin) <= r2 {
                rival.last_known_xz = [origin[0], origin[2]];
                rival.aware_timer = 12.0;
                if matches!(rival.state, RivalState::Patrol) {
                    rival.state = RivalState::Alert;
                    rival.alert_windup = 0.45;
                }
            }
        }
    }

    /// Step player combat, ballistic tracers, 112-slot rival AI, and heat/compass arc.
    pub fn step(
        &mut self,
        dt: f32,
        player_pos: &mut [f32; 3],
        player_yaw: f32,
        player_pitch: f32,
        on_foot: bool,
        input: &CombatInput,
    ) -> CombatStepReport {
        let dt = dt.clamp(0.0, 0.05);
        self.time_sec += dt;
        let mut report = CombatStepReport::default();

        // Cooldowns & timers.
        self.player.fire_cooldown = (self.player.fire_cooldown - dt).max(0.0);
        self.player.melee_cooldown = (self.player.melee_cooldown - dt).max(0.0);
        self.player.dodge_cooldown = (self.player.dodge_cooldown - dt).max(0.0);
        self.player.dodge_timer = (self.player.dodge_timer - dt).max(0.0);
        if self.player.melee_cooldown <= 0.15 {
            self.player.active_melee = None;
        }

        // Reload completion.
        if self.player.reload_timer > 0.0 {
            self.player.reload_timer = (self.player.reload_timer - dt).max(0.0);
            if self.player.reload_timer == 0.0 {
                let needed = SIDEARM_MAG_SIZE.saturating_sub(self.player.mag_ammo) as u16;
                let loaded = needed.min(self.player.reserve_ammo);
                self.player.mag_ammo += loaded as u8;
                self.player.reserve_ammo -= loaded;
            }
        }

        // Toggle sidearm (`V`).
        if on_foot && input.toggle_sidearm {
            self.player.sidearm_drawn = !self.player.sidearm_drawn;
            if !self.player.sidearm_drawn {
                self.player.aiming = false;
                self.player.reload_timer = 0.0;
            }
        }
        if !on_foot {
            self.player.sidearm_drawn = false;
            self.player.aiming = false;
        }

        self.player.aiming = on_foot && self.player.sidearm_drawn && input.aim;

        // Reload (`R`).
        if on_foot
            && self.player.sidearm_drawn
            && input.reload
            && !self.player.is_reloading()
            && self.player.mag_ammo < SIDEARM_MAG_SIZE
            && self.player.reserve_ammo > 0
        {
            self.player.reload_timer = 1.25;
        }

        // Dodge (`X`).
        if on_foot && input.dodge && self.player.dodge_cooldown <= 0.0 {
            self.player.dodge_timer = 0.35;
            self.player.dodge_cooldown = 0.90;
        }

        // Fire sidearm.
        if on_foot
            && self.player.sidearm_drawn
            && input.fire
            && self.player.fire_cooldown <= 0.0
            && !self.player.is_reloading()
            && self.player.mag_ammo > 0
        {
            self.player.mag_ammo -= 1;
            self.player.fire_cooldown = 0.22;
            report.shots_fired += 1;

            let dir = forward_vec(player_yaw, player_pitch);
            let muzzle = [
                player_pos[0] + dir[0] * 0.7,
                player_pos[1] + 1.45 + dir[1] * 0.7,
                player_pos[2] + dir[2] * 0.7,
            ];
            let speed = 135.0;
            self.projectiles.push(BallisticProjectile {
                pos: muzzle,
                prev_pos: muzzle,
                vel: [dir[0] * speed, dir[1] * speed, dir[2] * speed],
                damage: 38.0,
                ttl: 1.1,
                from_player: true,
                active: true,
            });
            self.alert_rivals_near(*player_pos, 38.0);
            self.add_heat(3.5);
        }

        // Melee punch (`Q`) / kick (`O`).
        if on_foot && self.player.melee_cooldown <= 0.0 && (input.punch || input.kick) {
            let (move_kind, damage, range) = if input.kick {
                (MeleeMove::Kick, 34.0, 2.3)
            } else {
                (MeleeMove::Punch, 24.0, 2.0)
            };
            self.player.active_melee = Some(move_kind);
            self.player.melee_cooldown = 0.42;

            let fwd = forward_vec(player_yaw, 0.0);
            let range_sq = range * range;
            for rival in &mut self.rivals {
                if !rival.active || (rival.pos[1] - player_pos[1]).abs() > 1.8 {
                    continue;
                }
                let d2 = dist_sq_xz(rival.pos, *player_pos);
                if d2 <= range_sq {
                    let dx = rival.pos[0] - player_pos[0];
                    let dz = rival.pos[2] - player_pos[2];
                    let len = (dx * dx + dz * dz).sqrt().max(1e-4);
                    let dot = (dx * fwd[0] + dz * fwd[2]) / len;
                    if dot > 0.25 {
                        report.melee_hits += 1;
                        if rival.apply_hit(damage, *player_pos) {
                            report.rivals_downed += 1;
                        }
                    }
                }
            }
            if report.melee_hits > 0 {
                self.alert_rivals_near(*player_pos, 18.0);
                self.add_heat(2.5 * report.melee_hits as f32);
            }
        }

        // Step ballistic projectiles & test hits.
        let mut heat_from_hits = 0.0f32;
        let mut alert_origin: Option<[f32; 3]> = None;
        for proj in &mut self.projectiles {
            if !proj.active {
                continue;
            }
            proj.prev_pos = proj.pos;
            proj.pos[0] += proj.vel[0] * dt;
            proj.pos[1] += proj.vel[1] * dt;
            proj.pos[2] += proj.vel[2] * dt;
            proj.ttl -= dt;
            if proj.ttl <= 0.0 || proj.pos[1] < -2.0 {
                proj.active = false;
                continue;
            }

            if proj.from_player {
                for rival in &mut self.rivals {
                    if !rival.active {
                        continue;
                    }
                    let center = [rival.pos[0], rival.pos[1] + 1.0, rival.pos[2]];
                    if dist_3d(proj.pos, center) <= 0.85 {
                        proj.active = false;
                        if rival.apply_hit(proj.damage, *player_pos) {
                            report.rivals_downed += 1;
                            heat_from_hits += 8.0;
                        } else {
                            heat_from_hits += 3.0;
                        }
                        alert_origin = Some(rival.pos);
                        break;
                    }
                }
            } else if on_foot && !self.player.is_dodging() {
                let p_center = [player_pos[0], player_pos[1] + 1.0, player_pos[2]];
                if dist_3d(proj.pos, p_center) <= 0.65 {
                    proj.active = false;
                    self.player.health = (self.player.health - proj.damage).max(0.0);
                    report.player_damage_taken += proj.damage;
                }
            }
        }
        self.projectiles.retain(|p| p.active);
        if let Some(origin) = alert_origin {
            self.alert_rivals_near(origin, 26.0);
        }
        if heat_from_hits > 0.0 {
            self.add_heat(heat_from_hits);
        }

        // Step 112-slot Rival AI.
        let mut aware_count = 0usize;
        let mut best_arc_score = 0.0f32;
        let mut best_rel_bearing = 0.0f32;

        for rival in &mut self.rivals {
            if !rival.active {
                rival.retire_timer = (rival.retire_timer - dt).max(0.0);
                if rival.retire_timer == 0.0
                    && dist_sq_xz(rival.home_pos, *player_pos) > 16.0 * 16.0
                {
                    rival.restore();
                }
                continue;
            }

            rival.attack_cooldown = (rival.attack_cooldown - dt).max(0.0);
            rival.stagger_timer = (rival.stagger_timer - dt).max(0.0);

            let d2 = dist_sq_xz(rival.pos, *player_pos);
            let d = d2.sqrt();
            let same_elevation = (rival.pos[1] - player_pos[1]).abs() <= 2.2;
            rival.visible_to_player = on_foot && d <= 28.0 && same_elevation;

            if rival.stagger_timer > 0.0 {
                rival.state = RivalState::Stagger;
                continue;
            }

            if rival.visible_to_player
                && (self.player.sidearm_drawn || self.heat_stars > 0 || d <= 5.5)
            {
                rival.last_known_xz = [player_pos[0], player_pos[2]];
                if rival.aware_timer <= 0.0 {
                    rival.state = RivalState::Alert;
                    rival.alert_windup = 0.40;
                }
                rival.aware_timer = 10.0;
            } else {
                rival.aware_timer = (rival.aware_timer - dt).max(0.0);
            }

            if rival.aware_timer > 0.0 {
                aware_count += 1;
                if rival.alert_windup > 0.0 {
                    rival.alert_windup = (rival.alert_windup - dt).max(0.0);
                    rival.state = RivalState::Alert;
                } else if rival.visible_to_player && d <= 14.0 {
                    rival.state = RivalState::Engage;
                    if rival.attack_cooldown <= 0.0 {
                        rival.attack_cooldown = 1.05;
                        if d <= 2.2 && !self.player.is_dodging() {
                            let dmg = 12.0;
                            self.player.health = (self.player.health - dmg).max(0.0);
                            report.player_damage_taken += dmg;
                        } else if d > 2.2 {
                            // Rival fires a tracer toward the player.
                            let dx = player_pos[0] - rival.pos[0];
                            let dy = (player_pos[1] + 1.1) - (rival.pos[1] + 1.3);
                            let dz = player_pos[2] - rival.pos[2];
                            let len = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-4);
                            let speed = 85.0;
                            self.projectiles.push(BallisticProjectile {
                                pos: [rival.pos[0], rival.pos[1] + 1.3, rival.pos[2]],
                                prev_pos: [rival.pos[0], rival.pos[1] + 1.3, rival.pos[2]],
                                vel: [dx / len * speed, dy / len * speed, dz / len * speed],
                                damage: 9.0,
                                ttl: 0.7,
                                from_player: false,
                                active: true,
                            });
                        }
                    }
                } else if rival.visible_to_player {
                    rival.state = RivalState::Pursue;
                    let dx = player_pos[0] - rival.pos[0];
                    let dz = player_pos[2] - rival.pos[2];
                    let len = (dx * dx + dz * dz).sqrt().max(1e-4);
                    let speed = 3.4;
                    rival.pos[0] += (dx / len) * speed * dt;
                    rival.pos[2] += (dz / len) * speed * dt;
                    rival.heading = (-dx).atan2(-dz);
                } else {
                    rival.state = RivalState::Search;
                    let dx = rival.last_known_xz[0] - rival.pos[0];
                    let dz = rival.last_known_xz[1] - rival.pos[2];
                    let len = (dx * dx + dz * dz).sqrt();
                    if len > 0.75 {
                        let speed = 1.9;
                        rival.pos[0] += (dx / len) * speed * dt;
                        rival.pos[2] += (dz / len) * speed * dt;
                        rival.heading = (-dx).atan2(-dz);
                    }
                }

                // Track strongest threat for the red compass alert arc.
                let score = (1.0 / (d + 2.0))
                    * if rival.state == RivalState::Engage {
                        2.0
                    } else {
                        1.0
                    };
                if score > best_arc_score {
                    best_arc_score = score;
                    let world_bearing =
                        (-(rival.pos[0] - player_pos[0])).atan2(-(rival.pos[2] - player_pos[2]));
                    best_rel_bearing = wrap_angle(world_bearing - player_yaw);
                }
            } else {
                rival.state = RivalState::Patrol;
                let target_z = rival.home_pos[2]
                    + (self.time_sec * 0.55 + rival.id as f32 * 1.7).sin() * rival.span;
                let dz = target_z - rival.pos[2];
                let dx = rival.home_pos[0] - rival.pos[0];
                let len = (dx * dx + dz * dz).sqrt();
                if len > 0.1 {
                    let step = (1.15 * dt).min(len);
                    rival.pos[0] += (dx / len) * step;
                    rival.pos[2] += (dz / len) * step;
                    rival.heading = (-dx).atan2(-dz);
                }
            }
        }

        // Update red compass alert arc.
        self.alert_arc = if aware_count > 0 {
            CompassAlertArc {
                active: true,
                relative_bearing_rad: best_rel_bearing,
                arc_half_angle_rad: (0.28 + 0.06 * aware_count.min(5) as f32).min(0.65),
                intensity: (best_arc_score * 10.0).clamp(0.25, 1.0),
                aware_count,
            }
        } else {
            CompassAlertArc::default()
        };

        // Heat decay when no rivals are actively engaging.
        if self.heat_decay_delay > 0.0 {
            self.heat_decay_delay = (self.heat_decay_delay - dt).max(0.0);
        } else if aware_count == 0 && self.heat_points > 0.0 {
            self.heat_points = (self.heat_points - 1.5 * dt).max(0.0);
            self.heat_stars = ((self.heat_points / 10.0).ceil() as u8).min(MAX_HEAT_STARS);
        }

        // Player health == 0 -> respawn at parked car.
        if self.player.health <= 0.0 {
            self.respawn_at_parked_car(player_pos);
            report.player_respawned = true;
            report.respawn_pos = Some(*player_pos);
        }

        report
    }

    /// Respawn the player at their parked car with full health and cleared heat.
    pub fn respawn_at_parked_car(&mut self, player_pos: &mut [f32; 3]) {
        *player_pos = self.player.parked_car_pos;
        self.player.health = self.player.max_health;
        self.player.sidearm_drawn = false;
        self.player.aiming = false;
        self.player.reload_timer = 0.0;
        self.player.dodge_timer = 0.0;
        self.player.active_melee = None;
        self.player.respawn_count += 1;
        self.heat_points = 0.0;
        self.heat_stars = 0;
        self.alert_arc = CompassAlertArc::default();
        self.projectiles.clear();
    }
}

// ---------------------------------------------------------------------------
// 2. Enterable Venues & Rooftop Radio Relays
// ---------------------------------------------------------------------------

/// Axis-aligned bounding box for venue interiors and rooftop surfaces.
#[derive(Debug, Clone, Copy)]
pub struct AabbBounds {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl AabbBounds {
    #[inline]
    pub fn contains_xz(&self, pos: [f32; 3]) -> bool {
        pos[0] >= self.min[0]
            && pos[0] <= self.max[0]
            && pos[2] >= self.min[2]
            && pos[2] <= self.max[2]
    }

    #[inline]
    pub fn clamp_xz(&self, pos: &mut [f32; 3], margin: f32) {
        pos[0] = pos[0].clamp(self.min[0] + margin, self.max[0] - margin);
        pos[2] = pos[2].clamp(self.min[2] + margin, self.max[2] - margin);
    }
}

/// Exterior walkable stone stairway leading from street level to a terracotta rooftop.
#[derive(Debug, Clone, Copy)]
pub struct StoneStairway {
    pub start_xz: [f32; 2],
    pub end_xz: [f32; 2],
    pub y_bottom: f32,
    pub y_top: f32,
    pub half_width: f32,
}

impl StoneStairway {
    /// Sample the walkable stairway height at `pos_xz`, if the player is on the steps.
    pub fn sample_elevation(&self, pos_xz: [f32; 2]) -> Option<f32> {
        let vx = self.end_xz[0] - self.start_xz[0];
        let vz = self.end_xz[1] - self.start_xz[1];
        let len_sq = vx * vx + vz * vz;
        if len_sq < 1e-4 {
            return None;
        }
        let len = len_sq.sqrt();
        let wx = pos_xz[0] - self.start_xz[0];
        let wz = pos_xz[1] - self.start_xz[1];
        let t = (wx * vx + wz * vz) / len_sq;
        if !(0.0..=1.0).contains(&t) {
            return None;
        }
        let perp = ((wx * vz - wz * vx) / len).abs();
        if perp <= self.half_width {
            Some(self.y_bottom + t * (self.y_top - self.y_bottom))
        } else {
            None
        }
    }
}

/// Enterable 1950s Greek venue with doorway trigger, interior, stone stairs, and rooftop relay.
#[derive(Debug, Clone)]
pub struct Venue {
    pub id: usize,
    pub name: &'static str,
    pub doorway_pos: [f32; 3],
    pub doorway_radius: f32,
    pub interior_spawn: [f32; 3],
    pub exterior_exit: [f32; 3],
    pub interior_bounds: AabbBounds,
    pub stairway: StoneStairway,
    pub roof_bounds: AabbBounds,
    pub roof_y: f32,
    pub relay_pos: [f32; 3],
    pub relay_tuned: bool,
    pub relay_frequency_mhz: f32,
}

/// Compass bearing to the nearest untuned rooftop relay (`Tab`).
#[derive(Debug, Clone, Copy)]
pub struct RelayCompassBearing {
    pub venue_id: usize,
    pub venue_name: &'static str,
    pub distance_m: f32,
    pub world_bearing_rad: f32,
    pub relative_bearing_rad: f32,
}

/// Manages the 5 enterable 1950s Greek venues and their 5 rooftop radio relays.
#[derive(Debug, Clone)]
pub struct EnterableVenuesAndRelays {
    pub venues: [Venue; VENUE_COUNT],
    pub inside_venue: Option<usize>,
    pub compass_overlay_active: bool,
}

impl Default for EnterableVenuesAndRelays {
    fn default() -> Self {
        Self::new()
    }
}

impl EnterableVenuesAndRelays {
    /// Construct the 5 canonical 1950s Greek venues and their rooftop relays.
    pub fn new() -> Self {
        let venues = [
            Venue {
                id: 0,
                name: "Kafeneio Mariposa",
                doorway_pos: [24.0, 0.0, 18.0],
                doorway_radius: 2.2,
                interior_spawn: [24.0, 0.2, 22.0],
                exterior_exit: [24.0, 0.0, 15.0],
                interior_bounds: AabbBounds {
                    min: [18.0, 0.0, 19.0],
                    max: [30.0, 4.2, 31.0],
                },
                stairway: StoneStairway {
                    start_xz: [31.5, 19.0],
                    end_xz: [31.5, 31.0],
                    y_bottom: 0.0,
                    y_top: 5.5,
                    half_width: 1.4,
                },
                roof_bounds: AabbBounds {
                    min: [18.0, 5.4, 19.0],
                    max: [30.0, 7.5, 31.0],
                },
                roof_y: 5.5,
                relay_pos: [24.0, 5.5, 25.0],
                relay_tuned: false,
                relay_frequency_mhz: 94.2,
            },
            Venue {
                id: 1,
                name: "Radio & Telegraph Atelier",
                doorway_pos: [-42.0, 0.0, 32.0],
                doorway_radius: 2.2,
                interior_spawn: [-42.0, 0.2, 36.0],
                exterior_exit: [-42.0, 0.0, 29.0],
                interior_bounds: AabbBounds {
                    min: [-48.0, 0.0, 33.0],
                    max: [-36.0, 4.5, 45.0],
                },
                stairway: StoneStairway {
                    start_xz: [-34.5, 33.0],
                    end_xz: [-34.5, 45.0],
                    y_bottom: 0.0,
                    y_top: 6.0,
                    half_width: 1.4,
                },
                roof_bounds: AabbBounds {
                    min: [-48.0, 5.9, 33.0],
                    max: [-36.0, 8.0, 45.0],
                },
                roof_y: 6.0,
                relay_pos: [-42.0, 6.0, 39.0],
                relay_tuned: false,
                relay_frequency_mhz: 97.6,
            },
            Venue {
                id: 2,
                name: "Photo Studio Helios",
                doorway_pos: [68.0, 0.0, -28.0],
                doorway_radius: 2.2,
                interior_spawn: [68.0, 0.2, -24.0],
                exterior_exit: [68.0, 0.0, -31.0],
                interior_bounds: AabbBounds {
                    min: [62.0, 0.0, -27.0],
                    max: [74.0, 4.2, -15.0],
                },
                stairway: StoneStairway {
                    start_xz: [75.5, -27.0],
                    end_xz: [75.5, -15.0],
                    y_bottom: 0.0,
                    y_top: 5.8,
                    half_width: 1.4,
                },
                roof_bounds: AabbBounds {
                    min: [62.0, 5.7, -27.0],
                    max: [74.0, 7.8, -15.0],
                },
                roof_y: 5.8,
                relay_pos: [68.0, 5.8, -21.0],
                relay_tuned: false,
                relay_frequency_mhz: 101.4,
            },
            Venue {
                id: 3,
                name: "Harbor Taverna",
                doorway_pos: [-86.0, 0.0, -64.0],
                doorway_radius: 2.4,
                interior_spawn: [-86.0, 0.2, -60.0],
                exterior_exit: [-86.0, 0.0, -67.0],
                interior_bounds: AabbBounds {
                    min: [-94.0, 0.0, -63.0],
                    max: [-78.0, 4.4, -49.0],
                },
                stairway: StoneStairway {
                    start_xz: [-76.5, -63.0],
                    end_xz: [-76.5, -49.0],
                    y_bottom: 0.0,
                    y_top: 5.2,
                    half_width: 1.5,
                },
                roof_bounds: AabbBounds {
                    min: [-94.0, 5.1, -63.0],
                    max: [-78.0, 7.2, -49.0],
                },
                roof_y: 5.2,
                relay_pos: [-86.0, 5.2, -56.0],
                relay_tuned: false,
                relay_frequency_mhz: 104.8,
            },
            Venue {
                id: 4,
                name: "Agora Archive",
                doorway_pos: [112.0, 0.0, 84.0],
                doorway_radius: 2.4,
                interior_spawn: [112.0, 0.2, 88.0],
                exterior_exit: [112.0, 0.0, 81.0],
                interior_bounds: AabbBounds {
                    min: [104.0, 0.0, 85.0],
                    max: [120.0, 5.0, 101.0],
                },
                stairway: StoneStairway {
                    start_xz: [121.5, 85.0],
                    end_xz: [121.5, 101.0],
                    y_bottom: 0.0,
                    y_top: 6.4,
                    half_width: 1.5,
                },
                roof_bounds: AabbBounds {
                    min: [104.0, 6.3, 85.0],
                    max: [120.0, 8.5, 101.0],
                },
                roof_y: 6.4,
                relay_pos: [112.0, 6.4, 93.0],
                relay_tuned: false,
                relay_frequency_mhz: 107.2,
            },
        ];

        Self {
            venues,
            inside_venue: None,
            compass_overlay_active: false,
        }
    }

    /// Number of tuned rooftop radio relays (`0..=5`).
    pub fn tuned_relay_count(&self) -> usize {
        self.venues.iter().filter(|v| v.relay_tuned).count()
    }

    /// Sample walkable elevation from any venue's exterior stone stairway or terracotta rooftop.
    pub fn sample_walkable_elevation(&self, pos: [f32; 3]) -> Option<f32> {
        if self.inside_venue.is_some() {
            return None;
        }
        for venue in &self.venues {
            if let Some(y) = venue.stairway.sample_elevation([pos[0], pos[2]]) {
                return Some(y);
            }
            if pos[1] >= venue.roof_y - 1.2 && venue.roof_bounds.contains_xz(pos) {
                return Some(venue.roof_y);
            }
        }
        None
    }

    /// Clamp player XZ inside the active venue interior if inside.
    pub fn constrain_interior(&self, player_pos: &mut [f32; 3]) {
        if let Some(idx) = self.inside_venue {
            let bounds = self.venues[idx].interior_bounds;
            bounds.clamp_xz(player_pos, 0.45);
            player_pos[1] = bounds.min[1] + 0.2;
        }
    }

    /// Handle `E` interaction: tune a nearby rooftop relay OR enter/exit a venue doorway.
    /// Returns `Some(venue_idx)` if a relay was newly tuned.
    pub fn interact(&mut self, player_pos: &mut [f32; 3], interact_pressed: bool) -> Option<usize> {
        if !interact_pressed {
            return None;
        }

        // Priority 1: Tune a nearby untuned rooftop relay (`E`).
        if self.inside_venue.is_none() {
            for (idx, venue) in self.venues.iter_mut().enumerate() {
                if !venue.relay_tuned && dist_3d(*player_pos, venue.relay_pos) <= 3.0 {
                    venue.relay_tuned = true;
                    return Some(idx);
                }
            }
        }

        // Priority 2: Exit current venue interior if near doorway/spawn.
        if let Some(idx) = self.inside_venue {
            let venue = &self.venues[idx];
            if dist_sq_xz(*player_pos, venue.interior_spawn) <= 3.2 * 3.2 {
                *player_pos = venue.exterior_exit;
                self.inside_venue = None;
            }
            return None;
        }

        // Priority 3: Enter a venue doorway.
        for (idx, venue) in self.venues.iter().enumerate() {
            if dist_3d(*player_pos, venue.doorway_pos) <= venue.doorway_radius {
                *player_pos = venue.interior_spawn;
                self.inside_venue = Some(idx);
                return None;
            }
        }

        None
    }

    /// Toggle `Tab` compass bearing overlay and return the bearing to the nearest untuned relay.
    pub fn step_compass(
        &mut self,
        player_pos: [f32; 3],
        player_yaw: f32,
        tab_pressed: bool,
    ) -> Option<RelayCompassBearing> {
        if tab_pressed {
            self.compass_overlay_active = !self.compass_overlay_active;
        }
        self.nearest_untuned_relay_bearing(player_pos, player_yaw)
    }

    /// Compute distance and bearing to the nearest untuned rooftop radio relay.
    pub fn nearest_untuned_relay_bearing(
        &self,
        player_pos: [f32; 3],
        player_yaw: f32,
    ) -> Option<RelayCompassBearing> {
        let mut best: Option<(usize, f32)> = None;
        for (idx, venue) in self.venues.iter().enumerate() {
            if venue.relay_tuned {
                continue;
            }
            let d = dist_3d(player_pos, venue.relay_pos);
            if best.map_or(true, |(_, best_d)| d < best_d) {
                best = Some((idx, d));
            }
        }
        best.map(|(idx, d)| {
            let v = &self.venues[idx];
            let dx = v.relay_pos[0] - player_pos[0];
            let dz = v.relay_pos[2] - player_pos[2];
            let world_bearing = (-dx).atan2(-dz);
            RelayCompassBearing {
                venue_id: idx,
                venue_name: v.name,
                distance_m: d,
                world_bearing_rad: world_bearing,
                relative_bearing_rad: wrap_angle(world_bearing - player_yaw),
            }
        })
    }
}

// ---------------------------------------------------------------------------
// 3. Field Camera & Casebook
// ---------------------------------------------------------------------------

/// Classification of key evidence targets photographed with the field camera.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvidenceKind {
    AncientInscription,
    RooftopRelay,
    Contraband,
}

/// An evidence target in the world that can be photographed with `U`.
#[derive(Debug, Clone)]
pub struct EvidenceTarget {
    pub id: usize,
    pub label: &'static str,
    pub kind: EvidenceKind,
    pub pos: [f32; 3],
    pub max_capture_dist_m: f32,
    pub photographed: bool,
}

/// Per-frame field camera & casebook input flags.
#[derive(Debug, Clone, Copy, Default)]
pub struct CameraAndCasebookInput {
    /// `I`: Toggle field camera lens on/off.
    pub toggle_camera: bool,
    /// Step zoom (`1.0x..=4.0x`) while camera is active.
    pub zoom_delta: f32,
    /// `U`: Capture evidence photo.
    pub capture_photo: bool,
    /// `K`: Toggle casebook completion overlay.
    pub toggle_casebook: bool,
}

/// Result of pressing `U` to capture an evidence photo.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhotoCaptureResult {
    CameraNotActive,
    CapturedTarget(usize),
    NoValidTargetInFrustum,
    BlockedByLineOfSight,
}

/// Snapshot of casebook completion state (`0/5` relays, `0/5` evidence photos).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CasebookSummary {
    pub relays_tuned: usize,
    pub relays_total: usize,
    pub evidence_captured: usize,
    pub evidence_total: usize,
    pub case_closed: bool,
}

/// Field camera (`I` toggle, `1x..4x` zoom, `U` capture) & casebook (`K`).
#[derive(Debug, Clone)]
pub struct FieldCameraAndCasebook {
    pub camera_active: bool,
    pub zoom: f32,
    pub casebook_open: bool,
    pub targets: [EvidenceTarget; EVIDENCE_COUNT],
}

impl Default for FieldCameraAndCasebook {
    fn default() -> Self {
        Self::new()
    }
}

impl FieldCameraAndCasebook {
    pub fn new() -> Self {
        let targets = [
            EvidenceTarget {
                id: 0,
                label: "Acropolis Doric Inscription",
                kind: EvidenceKind::AncientInscription,
                pos: [12.0, 2.0, -48.0],
                max_capture_dist_m: 32.0,
                photographed: false,
            },
            EvidenceTarget {
                id: 1,
                label: "Mariposa Rooftop Relay",
                kind: EvidenceKind::RooftopRelay,
                pos: [24.0, 5.5, 25.0],
                max_capture_dist_m: 36.0,
                photographed: false,
            },
            EvidenceTarget {
                id: 2,
                label: "Harbor Contraband Crates",
                kind: EvidenceKind::Contraband,
                pos: [-82.0, 1.0, -54.0],
                max_capture_dist_m: 30.0,
                photographed: false,
            },
            EvidenceTarget {
                id: 3,
                label: "Agora Archive Stele",
                kind: EvidenceKind::AncientInscription,
                pos: [110.0, 1.8, 90.0],
                max_capture_dist_m: 32.0,
                photographed: false,
            },
            EvidenceTarget {
                id: 4,
                label: "Atelier Telegraph Cipher",
                kind: EvidenceKind::Contraband,
                pos: [-40.0, 6.0, 39.0],
                max_capture_dist_m: 34.0,
                photographed: false,
            },
        ];

        Self {
            camera_active: false,
            zoom: 1.0,
            casebook_open: false,
            targets,
        }
    }

    #[inline]
    pub fn captured_count(&self) -> usize {
        self.targets.iter().filter(|t| t.photographed).count()
    }

    /// Casebook completion summary (`0/5` relays, `0/5` evidence photos).
    pub fn casebook_summary(&self, venues: &EnterableVenuesAndRelays) -> CasebookSummary {
        let relays_tuned = venues.tuned_relay_count();
        let evidence_captured = self.captured_count();
        CasebookSummary {
            relays_tuned,
            relays_total: RELAY_COUNT,
            evidence_captured,
            evidence_total: EVIDENCE_COUNT,
            case_closed: relays_tuned == RELAY_COUNT && evidence_captured == EVIDENCE_COUNT,
        }
    }

    /// Step camera toggles, zoom (`1.0x..=4.0x`), casebook toggle (`K`), and photo capture (`U`).
    ///
    /// `has_line_of_sight` receives `(camera_eye, target_pos)` and returns `true` when unoccluded.
    pub fn step<F>(
        &mut self,
        input: &CameraAndCasebookInput,
        camera_eye: [f32; 3],
        camera_yaw: f32,
        camera_pitch: f32,
        has_line_of_sight: F,
    ) -> Option<PhotoCaptureResult>
    where
        F: FnMut([f32; 3], [f32; 3]) -> bool,
    {
        if input.toggle_camera {
            self.camera_active = !self.camera_active;
            if !self.camera_active {
                self.zoom = 1.0;
            }
        }
        if self.camera_active && input.zoom_delta.abs() > 1e-4 {
            self.zoom = (self.zoom + input.zoom_delta).clamp(1.0, 4.0);
        }
        if input.toggle_casebook {
            self.casebook_open = !self.casebook_open;
        }
        if input.capture_photo {
            Some(self.try_capture_photo(camera_eye, camera_yaw, camera_pitch, has_line_of_sight))
        } else {
            None
        }
    }

    /// Evaluate frustum, distance (scaled by `1x..4x` zoom), and LOS against evidence targets.
    pub fn try_capture_photo<F>(
        &mut self,
        camera_eye: [f32; 3],
        camera_yaw: f32,
        camera_pitch: f32,
        mut has_line_of_sight: F,
    ) -> PhotoCaptureResult
    where
        F: FnMut([f32; 3], [f32; 3]) -> bool,
    {
        if !self.camera_active {
            return PhotoCaptureResult::CameraNotActive;
        }

        let fwd = forward_vec(camera_yaw, camera_pitch);
        // Base half-FOV 28 deg narrows with zoom (`1x..4x`), while effective range scales up.
        let half_fov_cos = (0.48 / self.zoom.sqrt()).cos();
        let mut blocked_candidate = false;
        let mut best_idx: Option<usize> = None;
        let mut best_score = f32::NEG_INFINITY;

        for (idx, target) in self.targets.iter().enumerate() {
            if target.photographed {
                continue;
            }
            let dx = target.pos[0] - camera_eye[0];
            let dy = target.pos[1] - camera_eye[1];
            let dz = target.pos[2] - camera_eye[2];
            let dist = (dx * dx + dy * dy + dz * dz).sqrt();
            let effective_max_dist = target.max_capture_dist_m * (0.75 + 0.25 * self.zoom);
            if dist < 0.5 || dist > effective_max_dist {
                continue;
            }

            let dot = (dx * fwd[0] + dy * fwd[1] + dz * fwd[2]) / dist;
            if dot < half_fov_cos {
                continue;
            }

            if !has_line_of_sight(camera_eye, target.pos) {
                blocked_candidate = true;
                continue;
            }

            let score = dot * 10.0 - dist * 0.05;
            if score > best_score {
                best_score = score;
                best_idx = Some(idx);
            }
        }

        if let Some(idx) = best_idx {
            self.targets[idx].photographed = true;
            PhotoCaptureResult::CapturedTarget(idx)
        } else if blocked_candidate {
            PhotoCaptureResult::BlockedByLineOfSight
        } else {
            PhotoCaptureResult::NoValidTargetInFrustum
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Unified GTA Gameplay Loop Coordinator
// ---------------------------------------------------------------------------

/// Top-level coordinator combining combat/rivals, venues/relays, and camera/casebook.
#[derive(Debug, Clone)]
pub struct AthenaionGtaLoop {
    pub combat: CombatAndRivals,
    pub venues: EnterableVenuesAndRelays,
    pub camera: FieldCameraAndCasebook,
}

impl AthenaionGtaLoop {
    pub fn new(parked_car_pos: [f32; 3], parked_car_yaw: f32) -> Self {
        let venues = EnterableVenuesAndRelays::new();
        let combat = CombatAndRivals::new(parked_car_pos, parked_car_yaw, &venues.venues);
        let camera = FieldCameraAndCasebook::new();
        Self {
            combat,
            venues,
            camera,
        }
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weapon_draw_fire_reload_and_respawn() {
        let parked = [5.0, 0.0, 5.0];
        let mut loop_state = AthenaionGtaLoop::new(parked, 0.0);
        let mut player_pos = [20.0, 0.0, 20.0];

        // Cannot fire while holstered.
        let r0 = loop_state.combat.step(
            0.016,
            &mut player_pos,
            0.0,
            0.0,
            true,
            &CombatInput {
                fire: true,
                ..Default::default()
            },
        );
        assert_eq!(r0.shots_fired, 0);
        assert_eq!(loop_state.combat.player.mag_ammo, SIDEARM_MAG_SIZE);

        // Draw sidearm with `V`.
        loop_state.combat.step(
            0.016,
            &mut player_pos,
            0.0,
            0.0,
            true,
            &CombatInput {
                toggle_sidearm: true,
                ..Default::default()
            },
        );
        assert!(loop_state.combat.player.sidearm_drawn);

        // Empty the 8-round magazine (step 0.25s in 0.05s substeps between shots).
        for _ in 0..SIDEARM_MAG_SIZE {
            let r = loop_state.combat.step(
                0.05,
                &mut player_pos,
                0.0,
                0.0,
                true,
                &CombatInput {
                    fire: true,
                    ..Default::default()
                },
            );
            assert_eq!(r.shots_fired, 1);
            for _ in 0..4 {
                loop_state.combat.step(
                    0.05,
                    &mut player_pos,
                    0.0,
                    0.0,
                    true,
                    &CombatInput::default(),
                );
            }
        }
        assert_eq!(loop_state.combat.player.mag_ammo, 0);
        assert!(!loop_state.combat.projectiles.is_empty());

        // Firing on empty magazine fails.
        let r_empty = loop_state.combat.step(
            0.25,
            &mut player_pos,
            0.0,
            0.0,
            true,
            &CombatInput {
                fire: true,
                ..Default::default()
            },
        );
        assert_eq!(r_empty.shots_fired, 0);

        // Reload with `R` and advance past reload timer (1.25s).
        loop_state.combat.step(
            0.016,
            &mut player_pos,
            0.0,
            0.0,
            true,
            &CombatInput {
                reload: true,
                ..Default::default()
            },
        );
        assert!(loop_state.combat.player.is_reloading());
        for _ in 0..30 {
            loop_state.combat.step(
                0.05,
                &mut player_pos,
                0.0,
                0.0,
                true,
                &CombatInput::default(),
            );
        }
        assert!(!loop_state.combat.player.is_reloading());
        assert_eq!(loop_state.combat.player.mag_ammo, SIDEARM_MAG_SIZE);
        assert_eq!(
            loop_state.combat.player.reserve_ammo,
            SIDEARM_INITIAL_RESERVE - SIDEARM_MAG_SIZE as u16
        );

        // Health reaching 0 respawns player at parked car and clears heat.
        loop_state.combat.player.health = 0.0;
        let r_dead = loop_state.combat.step(
            0.016,
            &mut player_pos,
            0.0,
            0.0,
            true,
            &CombatInput::default(),
        );
        assert!(r_dead.player_respawned);
        assert_eq!(player_pos, parked);
        assert_eq!(loop_state.combat.player.health, PLAYER_MAX_HEALTH);
        assert_eq!(loop_state.combat.heat_stars, 0);
        assert!(!loop_state.combat.player.sidearm_drawn);
    }

    #[test]
    fn rival_alert_pursuit_engage_search_transitions() {
        let mut loop_state = AthenaionGtaLoop::new([0.0, 0.0, 0.0], 0.0);
        assert_eq!(loop_state.combat.rivals.len(), RIVAL_SLOTS);

        // Pick street rival slot 5 and place player 20m away with sidearm drawn.
        let rival_pos = loop_state.combat.rivals[5].pos;
        let mut player_pos = [rival_pos[0], rival_pos[1], rival_pos[2] - 20.0];

        assert_eq!(loop_state.combat.rivals[5].state, RivalState::Patrol);

        // Draw sidearm -> rival enters Alert, then Pursue.
        loop_state.combat.step(
            0.02,
            &mut player_pos,
            0.0,
            0.0,
            true,
            &CombatInput {
                toggle_sidearm: true,
                ..Default::default()
            },
        );
        assert_eq!(loop_state.combat.rivals[5].state, RivalState::Alert);
        assert!(loop_state.combat.alert_arc.active);

        // Advance past alert windup (0.40s) -> Pursue.
        for _ in 0..12 {
            loop_state.combat.step(
                0.05,
                &mut player_pos,
                0.0,
                0.0,
                true,
                &CombatInput::default(),
            );
        }
        assert_eq!(loop_state.combat.rivals[5].state, RivalState::Pursue);

        // Move within 10m -> Engage.
        player_pos = [
            loop_state.combat.rivals[5].pos[0],
            rival_pos[1],
            loop_state.combat.rivals[5].pos[2] - 8.0,
        ];
        loop_state.combat.step(
            0.05,
            &mut player_pos,
            0.0,
            0.0,
            true,
            &CombatInput::default(),
        );
        assert_eq!(loop_state.combat.rivals[5].state, RivalState::Engage);

        // Break LOS by moving 40m away -> Search, then back to Patrol after aware_timer expires.
        player_pos = [rival_pos[0] + 40.0, rival_pos[1], rival_pos[2] + 40.0];
        loop_state.combat.step(
            0.05,
            &mut player_pos,
            0.0,
            0.0,
            true,
            &CombatInput::default(),
        );
        assert_eq!(loop_state.combat.rivals[5].state, RivalState::Search);

        // Melee punch (`Q`) test on another rival.
        let r6_pos = loop_state.combat.rivals[6].pos;
        let mut close_pos = [r6_pos[0], r6_pos[1], r6_pos[2] + 1.2];
        let r_melee = loop_state.combat.step(
            0.05,
            &mut close_pos,
            0.0,
            0.0,
            true,
            &CombatInput {
                punch: true,
                ..Default::default()
            },
        );
        assert!(r_melee.melee_hits >= 1);
        assert_eq!(loop_state.combat.rivals[6].state, RivalState::Stagger);
    }

    #[test]
    fn venues_stairway_and_rooftop_relay_tuning_5_of_5() {
        let mut loop_state = AthenaionGtaLoop::new([0.0, 0.0, 0.0], 0.0);

        // Enter Kafeneio Mariposa via doorway trigger.
        let mut player_pos = loop_state.venues.venues[0].doorway_pos;
        loop_state.venues.interact(&mut player_pos, true);
        assert_eq!(loop_state.venues.inside_venue, Some(0));

        // Interior bounds clamping.
        player_pos[0] = 999.0;
        loop_state.venues.constrain_interior(&mut player_pos);
        assert!(
            loop_state.venues.venues[0]
                .interior_bounds
                .contains_xz(player_pos)
        );

        // Exit venue.
        player_pos = loop_state.venues.venues[0].interior_spawn;
        loop_state.venues.interact(&mut player_pos, true);
        assert_eq!(loop_state.venues.inside_venue, None);

        // Walk up exterior stone stairway to terracotta rooftop.
        let stair = loop_state.venues.venues[0].stairway;
        let mid_x = (stair.start_xz[0] + stair.end_xz[0]) * 0.5;
        let mid_z = (stair.start_xz[1] + stair.end_xz[1]) * 0.5;
        let elev = loop_state
            .venues
            .sample_walkable_elevation([mid_x, 0.0, mid_z])
            .unwrap();
        assert!((elev - (stair.y_bottom + stair.y_top) * 0.5).abs() < 1e-3);

        // Tab compass points to nearest untuned relay.
        let bearing = loop_state.venues.step_compass([0.0, 0.0, 0.0], 0.0, true);
        assert!(loop_state.venues.compass_overlay_active);
        assert!(bearing.is_some());

        // Tune all 5 rooftop relays with `E`.
        for idx in 0..RELAY_COUNT {
            let mut pos = loop_state.venues.venues[idx].relay_pos;
            let tuned = loop_state.venues.interact(&mut pos, true);
            assert_eq!(tuned, Some(idx));
        }
        assert_eq!(loop_state.venues.tuned_relay_count(), 5);
        assert!(
            loop_state
                .venues
                .nearest_untuned_relay_bearing([0.0, 0.0, 0.0], 0.0)
                .is_none()
        );
    }

    #[test]
    fn field_camera_evidence_capture_and_casebook_completion() {
        let mut loop_state = AthenaionGtaLoop::new([0.0, 0.0, 0.0], 0.0);

        // Cannot capture while camera is off.
        let res_off = loop_state.camera.step(
            &CameraAndCasebookInput {
                capture_photo: true,
                ..Default::default()
            },
            [0.0, 1.6, 0.0],
            0.0,
            0.0,
            |_, _| true,
        );
        assert_eq!(res_off, Some(PhotoCaptureResult::CameraNotActive));

        // Toggle camera (`I`) and zoom to 3.0x.
        loop_state.camera.step(
            &CameraAndCasebookInput {
                toggle_camera: true,
                zoom_delta: 2.0,
                ..Default::default()
            },
            [0.0, 1.6, 0.0],
            0.0,
            0.0,
            |_, _| true,
        );
        assert!(loop_state.camera.camera_active);
        assert!((loop_state.camera.zoom - 3.0).abs() < 1e-4);

        // Occluded LOS rejects capture.
        let t0 = loop_state.camera.targets[0].pos;
        let eye0 = [t0[0], t0[1], t0[2] + 10.0];
        let res_blocked = loop_state
            .camera
            .try_capture_photo(eye0, 0.0, 0.0, |_, _| false);
        assert_eq!(res_blocked, PhotoCaptureResult::BlockedByLineOfSight);

        // Unoccluded LOS captures all 5 evidence targets.
        for idx in 0..EVIDENCE_COUNT {
            let target_pos = loop_state.camera.targets[idx].pos;
            let eye = [target_pos[0], target_pos[1], target_pos[2] + 8.0];
            let res = loop_state
                .camera
                .try_capture_photo(eye, 0.0, 0.0, |_, _| true);
            assert_eq!(res, PhotoCaptureResult::CapturedTarget(idx));
        }

        // Toggle casebook (`K`) and tune all 5 relays -> case closed (`5/5` & `5/5`).
        loop_state.camera.step(
            &CameraAndCasebookInput {
                toggle_casebook: true,
                ..Default::default()
            },
            [0.0, 1.6, 0.0],
            0.0,
            0.0,
            |_, _| true,
        );
        assert!(loop_state.camera.casebook_open);

        for idx in 0..RELAY_COUNT {
            let mut pos = loop_state.venues.venues[idx].relay_pos;
            loop_state.venues.interact(&mut pos, true);
        }

        let summary = loop_state.camera.casebook_summary(&loop_state.venues);
        assert_eq!(summary.relays_tuned, 5);
        assert_eq!(summary.evidence_captured, 5);
        assert!(summary.case_closed);
    }
}
