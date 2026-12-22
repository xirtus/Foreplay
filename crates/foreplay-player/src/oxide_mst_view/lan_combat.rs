// SPDX-License-Identifier: MPL-2.0
//! The LAN host decides which attacks connect and owns the resulting combat state.

use std::collections::{BTreeMap, VecDeque};
use std::f32::consts::{FRAC_PI_2, TAU};

use bevy_math::{Quat, Vec3};
use foreplay_player::oxide_mst::combat_ui::{
    ActiveElementalStatus, CombatStatusState, DODGE_STAMINA_COST, ElementalStatus,
    IncomingAttackOutcome,
};
use foreplay_player::oxide_mst::weapons::{
    CreatureHitTarget, OxideArsenal, OxideWeaponKind, WeaponInput,
};
use oxide_mst::PlayerId;
use serde::{Deserialize, Serialize};

use super::network::RemotePlayer;
use super::systems::{HUNTING_BLADE_ROW, SurvivalHost};
use super::{
    CreatureActor, CreatureArchetype, HotbarTool, OxideCollisionWorld, PlacedStructure,
    island_creatures, segment_tri_t,
};

const COMBAT_STEP_S: f32 = 1.0 / 60.0;
const MELEE_INTERVAL_S: f32 = 0.38;
const PLAYER_MELEE_RANGE: f32 = 3.5;
const LOCKED_MELEE_RANGE: f32 = 3.8;
const STANDARD_ATTACK_REACH: f32 = 2.2;
const GIANT_ATTACK_REACH: f32 = 2.65;
const STANDARD_WINDUP_S: f32 = 0.43;
pub(super) const GIANT_WINDUP_S: f32 = 0.64;
pub(super) const ATTACK_RECOVERY_S: f32 = 1.6;
pub(super) const HIT_REACTION_S: f32 = 0.30;
const EFFECT_REPEAT_S: f32 = 1.4;
const CONTROL_TIMEOUT_S: f32 = 0.45;
const MAX_RECENT_EFFECTS: usize = 72;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(super) enum CombatIntent {
    Melee {
        tool: HotbarTool,
        aim_yaw: f32,
        target: Option<u64>,
    },
    Control {
        weapon: Option<OxideWeaponKind>,
        hunting_blade: bool,
        trigger: bool,
        guard: bool,
        reload: bool,
        aim_yaw: f32,
        aim_pitch: f32,
    },
    Dodge,
    Respawn,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(super) enum Defense {
    Hit,
    Blocked,
    Parried,
    Dodged,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(super) enum CombatEffectKind {
    Swing,
    Fire {
        weapon: OxideWeaponKind,
        direction: Vec3,
    },
    Hit {
        damage: f32,
        critical: bool,
    },
    CreatureWindup,
    PlayerHit {
        damage: f32,
        defense: Defense,
    },
    CreatureDown,
    PlayerDown,
    Respawn,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(super) struct CombatEffect {
    pub sequence: u64,
    pub player: Option<PlayerId>,
    pub creature: Option<u64>,
    pub position: Vec3,
    pub kind: CombatEffectKind,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(super) struct WeaponHud {
    pub kind: OxideWeaponKind,
    pub magazine: u32,
    pub reserve: u32,
    pub reloading: bool,
    pub reload_progress: f32,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub(super) struct CombatSnapshot {
    pub creatures: Vec<CreatureActor>,
    pub effects: Vec<CombatEffect>,
    pub weapon: Option<WeaponHud>,
    pub defeated: bool,
    pub statuses: Vec<ActiveElementalStatus>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
struct CreatureCheckpoint {
    id: u64,
    pos: Vec3,
    yaw: f32,
    hp: f32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(super) struct CombatCheckpoint {
    creatures: Vec<CreatureCheckpoint>,
}

#[derive(Debug, Default)]
struct Combatant {
    defense: CombatStatusState,
    arsenal: OxideArsenal,
    weapon: Option<OxideWeaponKind>,
    hunting_blade: bool,
    aim_yaw: f32,
    aim_pitch: f32,
    trigger: bool,
    trigger_edge: bool,
    guard: bool,
    reload_edge: bool,
    command_age: f32,
    melee_cd: f32,
    defeated: bool,
}

impl Combatant {
    fn release_controls(&mut self) {
        self.trigger = false;
        self.trigger_edge = false;
        self.guard = false;
        self.reload_edge = false;
        self.arsenal.cancel_bow_draw();
        self.defense.end_block();
    }

    fn weapon_hud(&self) -> Option<WeaponHud> {
        let kind = self.weapon?;
        Some(WeaponHud {
            kind,
            magazine: self.arsenal.mag(kind),
            reserve: self.arsenal.reserve(kind.ammo_kind()),
            reloading: self.arsenal.reloading_weapon() == Some(kind),
            reload_progress: self.arsenal.reload_progress(),
        })
    }

    fn sync_inventory_weapon(
        &mut self,
        id: PlayerId,
        kind: OxideWeaponKind,
        survival: &SurvivalHost,
    ) {
        let ammo = kind.ammo_kind();
        self.arsenal
            .set_reserve(ammo, survival.combat_ammo(id, ammo));
        self.arsenal
            .set_mag(kind, survival.combat_magazine(id, kind));
    }
}

#[derive(Debug)]
pub(super) struct CombatHost {
    creatures: Vec<CreatureActor>,
    players: BTreeMap<PlayerId, Combatant>,
    windup_targets: BTreeMap<u64, PlayerId>,
    creature_status: CombatStatusState,
    status_credit: BTreeMap<u64, PlayerId>,
    effects: VecDeque<(f64, CombatEffect)>,
    sequence: u64,
    time: f64,
    debt: f32,
}

impl CombatHost {
    pub(super) fn new(collider: &OxideCollisionWorld) -> Self {
        Self {
            creatures: island_creatures(collider),
            players: BTreeMap::new(),
            windup_targets: BTreeMap::new(),
            creature_status: CombatStatusState::new(),
            status_credit: BTreeMap::new(),
            effects: VecDeque::new(),
            sequence: 0,
            time: 0.0,
            debt: 0.0,
        }
    }

    pub(super) fn act(
        &mut self,
        id: PlayerId,
        intent: CombatIntent,
        survival: &mut SurvivalHost,
        collider: &OxideCollisionWorld,
    ) -> Result<(), String> {
        let pos = survival
            .combat_position(id)
            .ok_or("No combat position for this player")?;
        if matches!(intent, CombatIntent::Respawn) {
            if survival.combat_is_alive(id) || !survival.combat_respawn(id) {
                return Err("Respawn is available after defeat".to_owned());
            }
            let player = self.players.entry(id).or_default();
            player.release_controls();
            player.defense = CombatStatusState::new();
            player.defeated = false;
            let spawn = survival.combat_position(id).unwrap_or(pos);
            self.emit(Some(id), None, spawn, CombatEffectKind::Respawn);
            return Ok(());
        }
        if !survival.combat_is_alive(id) {
            return Err("Respawn to return to combat".to_owned());
        }

        let player = self.players.entry(id).or_default();
        match intent {
            CombatIntent::Control {
                weapon,
                hunting_blade,
                trigger,
                guard,
                reload,
                aim_yaw,
                aim_pitch,
            } => {
                if !aim_yaw.is_finite() || !(-FRAC_PI_2..=FRAC_PI_2).contains(&aim_pitch) {
                    return Err("Invalid combat aim".to_owned());
                }
                if weapon.is_some_and(|kind| !survival.combat_has_weapon(id, kind)) {
                    player.release_controls();
                    player.arsenal.cancel_reload();
                    player.weapon = None;
                    return Err("This weapon is not in your inventory".to_owned());
                }
                if hunting_blade
                    && (weapon.is_some() || !survival.combat_has_item(id, HUNTING_BLADE_ROW))
                {
                    player.release_controls();
                    player.arsenal.cancel_reload();
                    player.weapon = None;
                    player.hunting_blade = false;
                    return Err("The Hunting Blade is not available".to_owned());
                }
                if player.weapon != weapon {
                    player.release_controls();
                    player.arsenal.cancel_reload();
                }
                player.weapon = weapon;
                player.hunting_blade = hunting_blade;
                if let Some(kind) = weapon {
                    player.sync_inventory_weapon(id, kind, survival);
                }
                player.aim_yaw = aim_yaw.rem_euclid(TAU);
                player.aim_pitch = aim_pitch;
                player.trigger_edge |= trigger && !player.trigger;
                player.trigger = trigger;
                player.guard = guard;
                player.reload_edge |= reload;
                player.command_age = 0.0;
                if weapon.is_none() && guard {
                    player.defense.begin_block();
                } else {
                    player.defense.end_block();
                }
            }
            CombatIntent::Melee {
                tool,
                aim_yaw,
                target,
            } => {
                if !aim_yaw.is_finite() || tool == HotbarTool::HealingTonic {
                    return Err("Invalid melee attack".to_owned());
                }
                let rows: &[&str] = match tool {
                    HotbarTool::HuntingBlade => &[HUNTING_BLADE_ROW],
                    HotbarTool::Hatchet => &["Stone_Hatchet", "Iron_Hatchet", "Steel_Hatchet"],
                    HotbarTool::Pickaxe => &["Stone_Pickaxe", "Iron_Pickaxe", "Steel_Pickaxe"],
                    HotbarTool::Torch => &["Torch"],
                    HotbarTool::HealingTonic => &[],
                };
                if !rows.iter().any(|row| survival.combat_has_item(id, row)) {
                    return Err(format!("{} is not in your inventory", tool.label()));
                }
                if player.melee_cd > 0.0 {
                    return Ok(());
                }
                player.melee_cd = MELEE_INTERVAL_S;
                let aim = heading(aim_yaw.rem_euclid(TAU));
                let victim = self
                    .creatures
                    .iter()
                    .filter_map(|creature| {
                        let requested = target == Some(creature.id);
                        let range = if requested {
                            LOCKED_MELEE_RANGE
                        } else {
                            PLAYER_MELEE_RANGE
                        };
                        let offset = creature.pos - pos;
                        (creature.hp > 0.0
                            && swing_reaches(offset, aim, range)
                            && combat_segment_hit(
                                collider,
                                survival.structures(),
                                pos + Vec3::Y * 1.15,
                                creature.pos + Vec3::Y * 1.02,
                            )
                            .is_none())
                        .then_some((
                            creature.id,
                            !requested,
                            offset.length_squared(),
                            creature.pos,
                        ))
                    })
                    .min_by(|a, b| {
                        a.1.cmp(&b.1)
                            .then_with(|| a.2.total_cmp(&b.2))
                            .then(a.0.cmp(&b.0))
                    });
                self.emit(
                    Some(id),
                    victim.map(|hit| hit.0),
                    pos,
                    CombatEffectKind::Swing,
                );
                if let Some((creature, _, _, center)) = victim {
                    let mut damage = match tool {
                        HotbarTool::HuntingBlade => 28.0,
                        _ => 18.0,
                    };
                    if self.creature_status.is_creature_staggered(creature) {
                        damage *= 1.5;
                    }
                    self.hit_creature(
                        Some(id),
                        creature,
                        center + Vec3::Y,
                        damage,
                        false,
                        survival,
                    );
                    if tool == HotbarTool::Torch
                        && self
                            .creatures
                            .iter()
                            .any(|c| c.id == creature && c.hp > 0.0)
                    {
                        self.creature_status.apply_creature_status(
                            creature,
                            ElementalStatus::Burn,
                            None,
                        );
                        self.status_credit.insert(creature, id);
                    }
                }
            }
            CombatIntent::Dodge => {
                if player.defense.dodge_cooldown_remaining_s <= 0.0
                    && survival.combat_try_spend_stamina(id, DODGE_STAMINA_COST)
                {
                    player.release_controls();
                    player.arsenal.cancel_reload();
                    player.defense.trigger_dodge_unconditional();
                }
            }
            CombatIntent::Respawn => unreachable!("respawn handled before alive check"),
        }
        Ok(())
    }

    pub(super) fn step(
        &mut self,
        dt: f32,
        players: &BTreeMap<i32, RemotePlayer>,
        survival: &mut SurvivalHost,
        collider: &OxideCollisionWorld,
    ) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        self.debt += dt.min(0.25);
        while self.debt >= COMBAT_STEP_S {
            self.debt -= COMBAT_STEP_S;
            self.tick(players, survival, collider);
        }
    }

    fn tick(
        &mut self,
        players: &BTreeMap<i32, RemotePlayer>,
        survival: &mut SurvivalHost,
        collider: &OxideCollisionWorld,
    ) {
        let dt = COMBAT_STEP_S;
        self.time += f64::from(dt);
        while self
            .effects
            .front()
            .is_some_and(|&(time, _)| self.time - time > f64::from(EFFECT_REPEAT_S))
        {
            self.effects.pop_front();
        }
        for (creature, damage) in self.creature_status.step(dt).creature_dot_damage {
            if let Some(pos) = self
                .creatures
                .iter()
                .find(|c| c.id == creature)
                .map(|c| c.pos)
            {
                let attacker = self.status_credit.get(&creature).copied();
                self.hit_creature(attacker, creature, pos + Vec3::Y, damage, false, survival);
            }
        }
        self.status_credit.retain(|creature, _| {
            self.creature_status
                .creature_statuses
                .contains_key(creature)
        });

        for remote in players.values() {
            let id = remote.id;
            let Some(pos) = survival.combat_position(id) else {
                continue;
            };
            let was_alive = survival.combat_is_alive(id);
            let (damage, shot, hits) = {
                let player = self.players.entry(id).or_default();
                player.command_age += dt;
                player.melee_cd = (player.melee_cd - dt).max(0.0);
                if player.command_age > CONTROL_TIMEOUT_S || !was_alive {
                    player.release_controls();
                }
                if let Some(kind) = player.weapon {
                    if survival.combat_has_weapon(id, kind) {
                        player.sync_inventory_weapon(id, kind, survival);
                    } else {
                        player.weapon = None;
                        player.release_controls();
                        player.arsenal.cancel_reload();
                    }
                }
                if player.hunting_blade && !survival.combat_has_item(id, HUNTING_BLADE_ROW) {
                    player.hunting_blade = false;
                }
                if !was_alive {
                    player.arsenal.cancel_reload();
                }
                let damage = player.defense.step(dt).player_dot_damage;
                let forward = heading(player.aim_yaw);
                let right = Vec3::new(player.aim_yaw.cos(), 0.0, -player.aim_yaw.sin());
                let muzzle = pos + Vec3::Y * 1.38 + forward * 0.55 + right * 0.18;
                let (yaw, pitch) = player
                    .arsenal
                    .apply_recoil_to_aim(player.aim_yaw, player.aim_pitch);
                let aim = heading(yaw) * pitch.cos() + Vec3::Y * pitch.sin();
                let gun_ready =
                    was_alive && !player.defense.is_invulnerable() && player.weapon.is_some();
                let input = WeaponInput {
                    trigger_held: player.trigger && gun_ready,
                    trigger_just_pressed: std::mem::take(&mut player.trigger_edge) && gun_ready,
                    ads_held: player.guard && gun_ready,
                    reload_just_pressed: std::mem::take(&mut player.reload_edge) && gun_ready,
                    select_weapon: player.weapon,
                };
                // A predicted muzzle in a wall must not let a shot originate behind it.
                let firing = input.trigger_held
                    || input.trigger_just_pressed
                    || player.arsenal.is_bow_drawing();
                let origin = if firing
                    && combat_segment_hit(
                        collider,
                        survival.structures(),
                        pos + Vec3::Y * 1.38,
                        muzzle,
                    )
                    .is_some()
                {
                    pos + Vec3::Y * 1.38
                } else {
                    muzzle
                };
                let shot =
                    player
                        .arsenal
                        .step_with_inventory(dt, input, origin, aim, |ammo, amount| {
                            survival.take_combat_ammo(id, ammo, amount)
                        });
                if let Some(kind) = player.weapon {
                    let rounds = player.arsenal.mag(kind);
                    if survival.combat_magazine(id, kind) != rounds {
                        survival.set_combat_magazine(id, kind, rounds);
                    }
                }
                let hits = if player.arsenal.projectiles().is_empty() {
                    Vec::new()
                } else {
                    let targets: Vec<_> = self
                        .creatures
                        .iter()
                        .filter(|c| c.hp > 0.0)
                        .map(creature_hit_target)
                        .collect();
                    player
                        .arsenal
                        .step_projectiles_with_world(dt, &targets, |a, b| {
                            combat_segment_hit(collider, survival.structures(), a, b)
                        })
                };
                (damage, shot, hits)
            };
            if was_alive && damage > 0.0 {
                survival.damage(id, damage);
            }
            self.check_defeated(id, pos, survival);
            if let Some(shot) = shot {
                self.emit(
                    Some(id),
                    None,
                    shot.origin,
                    CombatEffectKind::Fire {
                        weapon: shot.weapon,
                        direction: shot.aim_dir,
                    },
                );
            }
            for hit in hits {
                self.hit_creature(
                    Some(id),
                    hit.target_id as u64,
                    hit.hit_pos,
                    hit.damage,
                    hit.critical,
                    survival,
                );
            }
        }

        let upright: Vec<_> = players
            .values()
            .filter(|remote| survival.combat_is_alive(remote.id))
            .filter_map(|remote| {
                survival
                    .combat_position(remote.id)
                    .map(|pos| (remote.id, pos))
            })
            .collect();
        let mut actions = Vec::new();
        for creature in &mut self.creatures {
            let staggered = self.creature_status.is_creature_staggered(creature.id);
            if let Some(action) = step_creature(
                creature,
                &upright,
                &mut self.windup_targets,
                staggered,
                collider,
                survival.structures(),
            ) {
                actions.push(action);
            }
        }
        for action in actions {
            match action {
                CreatureAction::Windup { id, victim, origin } => {
                    self.emit(
                        Some(victim),
                        Some(id),
                        origin,
                        CombatEffectKind::CreatureWindup,
                    );
                }
                CreatureAction::Strike {
                    id,
                    victim,
                    origin,
                    archetype,
                } => {
                    self.strike_player(id, victim, origin, archetype, survival);
                }
            }
        }
    }

    fn strike_player(
        &mut self,
        attacker: u64,
        target: PlayerId,
        origin: Vec3,
        archetype: CreatureArchetype,
        survival: &mut SurvivalHost,
    ) {
        if !survival.combat_is_alive(target) {
            return;
        }
        let element = match archetype {
            CreatureArchetype::Khaimera => Some(ElementalStatus::Burn),
            CreatureArchetype::Teuthisan => Some(ElementalStatus::Frost),
            _ => None,
        };
        let player = self.players.entry(target).or_default();
        let (damage, defense) =
            match player
                .defense
                .resolve_incoming_hit(attacker, archetype.label(), 14.0, element)
            {
                IncomingAttackOutcome::Hit { damage_taken } => (damage_taken, Defense::Hit),
                IncomingAttackOutcome::Blocked { damage_taken } => (damage_taken, Defense::Blocked),
                IncomingAttackOutcome::Dodged => (0.0, Defense::Dodged),
                IncomingAttackOutcome::Parried { stagger_duration_s } => {
                    self.creature_status
                        .creature_staggers
                        .insert(attacker, stagger_duration_s);
                    if let Some(creature) = self.creatures.iter_mut().find(|c| c.id == attacker) {
                        creature.hit_reaction = HIT_REACTION_S;
                    }
                    (0.0, Defense::Parried)
                }
            };
        if damage > 0.0 {
            survival.damage(target, damage);
        }
        let impact = survival
            .combat_position(target)
            .map_or(origin, |pos| pos + Vec3::Y);
        self.emit(
            Some(target),
            Some(attacker),
            impact,
            CombatEffectKind::PlayerHit { damage, defense },
        );
        self.check_defeated(target, impact - Vec3::Y, survival);
    }

    fn check_defeated(&mut self, id: PlayerId, pos: Vec3, survival: &SurvivalHost) {
        let defeated = !survival.combat_is_alive(id);
        let player = self.players.entry(id).or_default();
        if defeated && !player.defeated {
            player.defeated = true;
            player.release_controls();
            player.arsenal.cancel_reload();
            self.emit(Some(id), None, pos, CombatEffectKind::PlayerDown);
        }
    }

    fn hit_creature(
        &mut self,
        player: Option<PlayerId>,
        id: u64,
        hit_pos: Vec3,
        damage: f32,
        critical: bool,
        survival: &mut SurvivalHost,
    ) {
        let Some(creature) = self.creatures.iter_mut().find(|c| c.id == id && c.hp > 0.0) else {
            return;
        };
        let inflicted = damage.min(creature.hp);
        creature.hp = (creature.hp - inflicted).max(0.0);
        creature.hit_reaction = HIT_REACTION_S;
        creature.alerted = true;
        let killed = (creature.hp <= 0.0).then_some((creature.archetype, creature.pos));
        if killed.is_some() {
            creature.speed = 0.0;
            creature.attack_windup = 0.0;
            creature.death_time = 0.0;
        } else if creature.archetype == CreatureArchetype::RedDeer {
            creature.flee_timer = 6.0;
        } else {
            creature.hostile = true;
            creature.aggro_timer = 12.0;
        }
        self.emit(
            player,
            Some(id),
            hit_pos,
            CombatEffectKind::Hit {
                damage: inflicted,
                critical,
            },
        );
        if let Some((archetype, pos)) = killed {
            self.windup_targets.remove(&id);
            self.creature_status.creature_statuses.remove(&id);
            self.status_credit.remove(&id);
            if let Some(player) = player {
                survival.combat_reward(player, archetype);
            }
            self.emit(player, Some(id), pos, CombatEffectKind::CreatureDown);
        }
    }

    fn emit(
        &mut self,
        player: Option<PlayerId>,
        creature: Option<u64>,
        position: Vec3,
        kind: CombatEffectKind,
    ) {
        self.sequence += 1;
        self.effects.push_back((
            self.time,
            CombatEffect {
                sequence: self.sequence,
                player,
                creature,
                position,
                kind,
            },
        ));
        if self.effects.len() > MAX_RECENT_EFFECTS {
            self.effects.pop_front();
        }
    }

    pub(super) fn snapshot(&self, id: PlayerId) -> CombatSnapshot {
        let player = self.players.get(&id);
        CombatSnapshot {
            creatures: self.creatures.clone(),
            effects: self.effects.iter().map(|&(_, event)| event).collect(),
            weapon: player.and_then(Combatant::weapon_hud),
            defeated: player.is_some_and(|player| player.defeated),
            statuses: player.map_or_else(Vec::new, |player| player.defense.player_statuses.clone()),
        }
    }

    pub(super) fn weapon_kind(&self, id: PlayerId) -> Option<OxideWeaponKind> {
        self.players
            .get(&id)
            .filter(|player| !player.defeated)
            .and_then(|player| player.weapon)
    }

    pub(super) fn held_hunting_blade(&self, id: PlayerId) -> bool {
        self.players
            .get(&id)
            .is_some_and(|player| !player.defeated && player.hunting_blade)
    }

    pub(super) fn checkpoint(&self) -> CombatCheckpoint {
        CombatCheckpoint {
            creatures: self
                .creatures
                .iter()
                .map(|creature| CreatureCheckpoint {
                    id: creature.id,
                    pos: creature.pos,
                    yaw: creature.yaw,
                    hp: creature.hp,
                })
                .collect(),
        }
    }

    pub(super) fn restore_checkpoint(&mut self, checkpoint: CombatCheckpoint) {
        for saved in checkpoint.creatures {
            if !saved.pos.is_finite() || !saved.yaw.is_finite() || !saved.hp.is_finite() {
                continue;
            }
            if let Some(creature) = self
                .creatures
                .iter_mut()
                .find(|creature| creature.id == saved.id)
            {
                creature.pos = saved.pos;
                creature.yaw = saved.yaw;
                creature.hp = saved.hp.clamp(0.0, creature.max_hp);
                if creature.hp == 0.0 {
                    creature.death_time = 30.0;
                }
            }
        }
    }

    pub(super) fn disconnect(&mut self, id: PlayerId) {
        self.players.remove(&id);
        self.windup_targets.retain(|_, player| *player != id);
        // Leave already-applied statuses ticking, but drop the departed loot recipient.
        self.status_credit.retain(|_, player| *player != id);
    }
}

fn heading(yaw: f32) -> Vec3 {
    Vec3::new(-yaw.sin(), 0.0, -yaw.cos())
}

fn swing_reaches(offset: Vec3, aim: Vec3, range: f32) -> bool {
    offset.length_squared() <= range * range
        && offset.y.abs() <= 1.55
        && aim.dot(offset.with_y(0.0).normalize_or(aim)) >= 0.35
}

fn creature_hit_target(creature: &CreatureActor) -> CreatureHitTarget {
    let (height, radius) = match creature.archetype {
        CreatureArchetype::RedDeer => (1.45, 0.55),
        CreatureArchetype::Teuthisan => (1.85, 0.60),
        CreatureArchetype::Khaimera => (2.15, 0.75),
        _ => (1.75, 0.45),
    };
    CreatureHitTarget::from_standing(creature.id as usize, creature.pos, height, radius)
}

fn combat_segment_hit(
    collider: &OxideCollisionWorld,
    builds: &[PlacedStructure],
    from: Vec3,
    to: Vec3,
) -> Option<f32> {
    let mut nearest = collider.segment_hit_t(from, to);
    let movement = to - from;
    let extent_sq = movement.length_squared();
    if extent_sq <= 1e-8 {
        return nearest;
    }
    for build in builds {
        let t = ((build.pos - from).dot(movement) / extent_sq).clamp(0.0, 1.0);
        if build.pos.distance_squared(from + movement * t) > 25.0 {
            continue;
        }
        let Some(mesh) = collider.build_meshes.get(&build.category) else {
            continue;
        };
        let inverse = Quat::from_rotation_y(-build.yaw);
        let start = inverse * (from - build.pos);
        let direction = inverse * movement;
        for &tri in &mesh.col_tris {
            if let Some(t) = segment_tri_t(start, direction, tri) {
                nearest = Some(nearest.map_or(t, |before| before.min(t)));
            }
        }
    }
    nearest
}

enum CreatureAction {
    Windup {
        id: u64,
        victim: PlayerId,
        origin: Vec3,
    },
    Strike {
        id: u64,
        victim: PlayerId,
        origin: Vec3,
        archetype: CreatureArchetype,
    },
}

fn step_creature(
    creature: &mut CreatureActor,
    players: &[(PlayerId, Vec3)],
    windup_targets: &mut BTreeMap<u64, PlayerId>,
    staggered: bool,
    collider: &OxideCollisionWorld,
    builds: &[PlacedStructure],
) -> Option<CreatureAction> {
    let dt = COMBAT_STEP_S;
    if creature.hp <= 0.0 {
        creature.death_time = (creature.death_time + dt).min(30.0);
        return None;
    }
    creature.phase += dt;
    creature.hit_reaction = (creature.hit_reaction - dt).max(0.0);
    creature.attack_cd = (creature.attack_cd - dt).max(0.0);
    creature.flee_timer = (creature.flee_timer - dt).max(0.0);
    creature.aggro_timer = (creature.aggro_timer - dt).max(0.0);
    if staggered {
        creature.speed = 0.0;
        creature.attack_windup = 0.0;
        windup_targets.remove(&creature.id);
        return None;
    }

    let giant = creature.archetype == CreatureArchetype::Khaimera;
    let reach = if giant {
        GIANT_ATTACK_REACH
    } else {
        STANDARD_ATTACK_REACH
    };
    let closest = players.iter().copied().min_by(|a, b| {
        a.1.distance_squared(creature.pos)
            .total_cmp(&b.1.distance_squared(creature.pos))
            .then(a.0.cmp(&b.0))
    });
    if creature.attack_windup > 0.0 {
        creature.speed = 0.0;
        creature.attack_windup = (creature.attack_windup - dt).max(0.0);
        if creature.attack_windup > 0.0 {
            return None;
        }
        creature.attack_cd = ATTACK_RECOVERY_S;
        let victim = windup_targets.remove(&creature.id)?;
        let &(_, pos) = players.iter().find(|(id, _)| *id == victim)?;
        let origin = creature.pos + Vec3::Y * 1.16;
        let aim = heading(creature.yaw);
        if pos.distance_squared(creature.pos) <= (reach + 0.30).powi(2)
            && aim.dot((pos - creature.pos).with_y(0.0).normalize_or(aim)) > 0.20
            && combat_segment_hit(collider, builds, origin, pos + Vec3::Y).is_none()
        {
            return Some(CreatureAction::Strike {
                id: creature.id,
                victim,
                origin,
                archetype: creature.archetype,
            });
        }
        return None;
    }

    let Some((target, target_pos)) = closest else {
        creature.speed = 0.0;
        return None;
    };
    let delta = target_pos - creature.pos;
    let horizontal = delta.with_y(0.0);
    let distance = horizontal.length();
    let active_radius = if creature.aggro_timer > 0.0 {
        42.0
    } else {
        18.0
    };
    if distance > 48.0 {
        creature.speed = 0.0;
        return None;
    }

    if creature.flee_timer > 0.0 {
        creature.alerted = true;
        advance_creature(creature, -horizontal, 5.6, collider, builds);
    } else if creature.hostile && distance < active_radius && delta.y.abs() < 4.0 {
        creature.alerted = true;
        if distance > reach * 0.91 {
            advance_creature(creature, horizontal, 3.4, collider, builds);
        } else {
            creature.speed = 0.0;
            if horizontal.length_squared() > 1e-6 {
                creature.yaw = (-horizontal.x).atan2(-horizontal.z);
            }
            let origin = creature.pos + Vec3::Y * 1.16;
            if creature.attack_cd <= 0.0
                && combat_segment_hit(collider, builds, origin, target_pos + Vec3::Y).is_none()
            {
                creature.attack_windup = if giant {
                    GIANT_WINDUP_S
                } else {
                    STANDARD_WINDUP_S
                };
                windup_targets.insert(creature.id, target);
                return Some(CreatureAction::Windup {
                    id: creature.id,
                    victim: target,
                    origin,
                });
            }
        }
    } else {
        creature.alerted = false;
        let path = creature.home
            + Vec3::new(
                (creature.phase * 0.35).cos() * 6.0,
                0.0,
                (creature.phase * 0.29).sin() * 6.0,
            );
        advance_creature(creature, path - creature.pos, 1.4, collider, builds);
    }
    None
}

fn advance_creature(
    creature: &mut CreatureActor,
    direction: Vec3,
    pace: f32,
    collider: &OxideCollisionWorld,
    builds: &[PlacedStructure],
) {
    let movement = direction.with_y(0.0);
    if movement.length_squared() < 0.09 {
        creature.speed = 0.0;
        return;
    }
    let direction = movement.normalize();
    creature.yaw = (-direction.x).atan2(-direction.z);
    let mut position = creature.pos + direction * pace * COMBAT_STEP_S;
    collider.push_out_walls(&mut position, 0.48);
    let base =
        collider.ground_height_at(position.x, position.z, position.y + 0.7, position.y - 1.5);
    let build = collider.collide_with_builds(builds, &mut position, creature.pos.y + 0.7);
    if let Some(ground) = base.into_iter().chain(build).reduce(f32::max) {
        position.y = ground;
        creature.speed = (position - creature.pos).with_y(0.0).length() / COMBAT_STEP_S;
        creature.pos = position;
    } else {
        creature.speed = 0.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn melee_cone_rejects_attacks_behind_above_and_out_of_reach() {
        let aim = heading(0.0);
        assert!(swing_reaches(
            Vec3::new(0.0, 0.2, -3.0),
            aim,
            PLAYER_MELEE_RANGE
        ));
        assert!(!swing_reaches(
            Vec3::new(0.0, 0.2, 3.0),
            aim,
            PLAYER_MELEE_RANGE
        ));
        assert!(!swing_reaches(
            Vec3::new(0.0, 1.8, -1.0),
            aim,
            PLAYER_MELEE_RANGE
        ));
        assert!(!swing_reaches(
            Vec3::new(0.0, 0.0, -4.0),
            aim,
            PLAYER_MELEE_RANGE
        ));
    }
    fn flat_collider() -> OxideCollisionWorld {
        use crate::oxide_mst_view::Heightfield;
        use bevy_math::Vec2;

        OxideCollisionWorld {
            heightfield: std::sync::Arc::new(Heightfield {
                width: 2,
                height: 2,
                origin: Vec3::new(-350.0, 0.0, -350.0),
                step_x: 700.0,
                step_z: 700.0,
                heights: vec![0.0; 4],
                road_detail: None,
            }),
            water_level_y: -10.0,
            tris: Vec::new(),
            normals: Vec::new(),
            tri_surfaces: Vec::new(),
            grid: Default::default(),
            large_tris: Vec::new(),
            bounds_min: Vec2::splat(-350.0),
            bounds_max: Vec2::splat(350.0),
            build_meshes: Default::default(),
            watershed_site: Default::default(),
        }
    }

    fn giant_at_origin(combat: &mut CombatHost) -> u64 {
        combat
            .creatures
            .retain(|c| c.archetype == CreatureArchetype::Khaimera);
        let giant = &mut combat.creatures[0];
        giant.pos = Vec3::ZERO;
        giant.home = Vec3::ZERO;
        giant.id
    }

    #[test]
    fn hosted_melee_counts_both_attackers_and_awards_defeat_once() {
        let collider = flat_collider();
        let mut host = CombatHost::new(&collider);
        let giant = giant_at_origin(&mut host);
        host.creatures[0].hp = 56.0;
        let mut survival = SurvivalHost::new().unwrap();
        let first = survival.connect("Ranger").unwrap();
        let second = survival.connect("Forester").unwrap();
        survival.move_player(first, Vec3::Z * 2.5, 0.0).unwrap();
        survival
            .move_player(second, Vec3::Z * -2.5, FRAC_PI_2 * 2.0)
            .unwrap();
        let strike = |aim_yaw| CombatIntent::Melee {
            tool: HotbarTool::HuntingBlade,
            aim_yaw,
            target: Some(giant),
        };

        host.act(first, strike(0.0), &mut survival, &collider)
            .unwrap();
        host.act(first, strike(0.0), &mut survival, &collider)
            .unwrap();
        assert_eq!(host.snapshot(second).creatures[0].hp, 28.0);
        host.act(second, strike(FRAC_PI_2 * 2.0), &mut survival, &collider)
            .unwrap();
        host.act(second, strike(FRAC_PI_2 * 2.0), &mut survival, &collider)
            .unwrap();
        let a = host.snapshot(first);
        let b = host.snapshot(second);
        assert_eq!(a.creatures[0].id, b.creatures[0].id);
        assert_eq!((a.creatures[0].hp, b.creatures[0].hp), (0.0, 0.0));
        let hits = a
            .effects
            .iter()
            .filter(|event| matches!(event.kind, CombatEffectKind::Hit { .. }))
            .map(|event| event.player)
            .collect::<Vec<_>>();
        assert_eq!(hits, [Some(first), Some(second)]);
        let defeats = b
            .effects
            .iter()
            .filter(|event| matches!(event.kind, CombatEffectKind::CreatureDown))
            .collect::<Vec<_>>();
        assert_eq!(defeats.len(), 1);
        assert_eq!(defeats[0].player, Some(second));
    }

    #[test]
    fn hosted_giant_parry_staggers_the_shared_creature() {
        let collider = flat_collider();
        let mut host = CombatHost::new(&collider);
        let giant = giant_at_origin(&mut host);
        let mut survival = SurvivalHost::new().unwrap();
        let first = survival.connect("Ranger").unwrap();
        let second = survival.connect("Forester").unwrap();
        survival.move_player(first, Vec3::Z * 2.0, 0.0).unwrap();
        survival.move_player(second, Vec3::Z * -7.0, 0.0).unwrap();
        let players = BTreeMap::from([
            (
                1,
                RemotePlayer {
                    id: first,
                    pose: Default::default(),
                    weapon: None,
                    hunting_blade: false,
                },
            ),
            (
                2,
                RemotePlayer {
                    id: second,
                    pose: Default::default(),
                    weapon: None,
                    hunting_blade: false,
                },
            ),
        ]);
        host.step(COMBAT_STEP_S, &players, &mut survival, &collider);
        assert!(host.snapshot(second).effects.iter().any(|effect| {
            effect.creature == Some(giant)
                && effect.player == Some(first)
                && matches!(effect.kind, CombatEffectKind::CreatureWindup)
        }));
        for _ in 0..60 {
            if host.creatures[0].attack_windup <= 0.12 {
                break;
            }
            host.step(COMBAT_STEP_S, &players, &mut survival, &collider);
        }
        assert!((0.0..=0.12).contains(&host.creatures[0].attack_windup));
        let guard = CombatIntent::Control {
            weapon: None,
            hunting_blade: false,
            trigger: false,
            guard: true,
            reload: false,
            aim_yaw: 0.0,
            aim_pitch: 0.0,
        };
        host.act(first, guard, &mut survival, &collider).unwrap();
        for _ in 0..12 {
            host.step(COMBAT_STEP_S, &players, &mut survival, &collider);
        }
        assert!(host.creature_status.is_creature_staggered(giant));
        assert!(host.snapshot(second).effects.iter().any(|effect| matches!(
            effect.kind,
            CombatEffectKind::PlayerHit {
                damage: 0.0,
                defense: Defense::Parried
            }
        ) && effect.player
            == Some(first)));
    }

    #[test]
    fn hosted_sidearm_consumes_ammo_and_cannot_hit_through_cover() {
        let mut collider = flat_collider();
        collider.tris.extend([
            [
                Vec3::new(-2.0, 0.0, 4.7),
                Vec3::new(2.0, 0.0, 4.7),
                Vec3::new(2.0, 4.0, 4.7),
            ],
            [
                Vec3::new(-2.0, 0.0, 4.7),
                Vec3::new(2.0, 4.0, 4.7),
                Vec3::new(-2.0, 4.0, 4.7),
            ],
        ]);
        collider.normals = vec![Vec3::Z; 2];
        collider.large_tris = vec![0, 1];
        let mut host = CombatHost::new(&collider);
        let giant = giant_at_origin(&mut host);
        host.creatures[0].hostile = false;
        let mut survival = SurvivalHost::new().unwrap();
        let ranger = survival.connect("Ranger").unwrap();
        let ammo = OxideWeaponKind::Pistol.ammo_kind();
        let starting_reserve = survival.combat_ammo(ranger, ammo);
        assert!(starting_reserve > 0);
        survival.move_player(ranger, Vec3::Z * 5.0, 0.0).unwrap();
        let players = BTreeMap::from([(
            1,
            RemotePlayer {
                id: ranger,
                pose: Default::default(),
                weapon: None,
                hunting_blade: false,
            },
        )]);
        let trigger = |held| CombatIntent::Control {
            weapon: Some(OxideWeaponKind::Pistol),
            hunting_blade: false,
            trigger: held,
            guard: false,
            reload: false,
            aim_yaw: 0.0,
            aim_pitch: 0.0,
        };
        host.act(ranger, trigger(true), &mut survival, &collider)
            .unwrap();
        let magazine = host.snapshot(ranger).weapon.unwrap().magazine;
        for _ in 0..20 {
            host.step(COMBAT_STEP_S, &players, &mut survival, &collider);
        }
        assert_eq!(host.snapshot(ranger).weapon.unwrap().magazine, magazine - 1);
        assert_eq!(survival.combat_ammo(ranger, ammo), starting_reserve);
        assert_eq!(host.creatures[0].hp, host.creatures[0].max_hp);
        host.act(ranger, trigger(false), &mut survival, &collider)
            .unwrap();
        for _ in 0..60 {
            host.step(COMBAT_STEP_S, &players, &mut survival, &collider);
        }
        collider.large_tris.clear();
        host.creatures[0].pos = Vec3::ZERO;
        host.act(ranger, trigger(true), &mut survival, &collider)
            .unwrap();
        for _ in 0..12 {
            host.step(COMBAT_STEP_S, &players, &mut survival, &collider);
        }
        let view = host.snapshot(ranger);
        assert_eq!(view.weapon.unwrap().magazine, magazine - 2);
        assert!(view.creatures[0].hp < view.creatures[0].max_hp);
        assert!(view.effects.iter().any(|effect| {
            effect.creature == Some(giant)
                && effect.player == Some(ranger)
                && matches!(effect.kind, CombatEffectKind::Hit { .. })
        }));

        host.creatures.clear();
        let reload = CombatIntent::Control {
            reload: true,
            weapon: Some(OxideWeaponKind::Pistol),
            hunting_blade: false,
            trigger: false,
            guard: false,
            aim_yaw: 0.0,
            aim_pitch: 0.0,
        };
        host.act(ranger, reload, &mut survival, &collider).unwrap();
        host.step(COMBAT_STEP_S, &players, &mut survival, &collider);
        assert!(host.snapshot(ranger).weapon.unwrap().reloading);
        host.act(ranger, CombatIntent::Dodge, &mut survival, &collider)
            .unwrap();
        let canceled = host.snapshot(ranger).weapon.unwrap();
        assert!(!canceled.reloading);
        assert_eq!(canceled.magazine, magazine - 2);
        assert_eq!(survival.combat_ammo(ranger, ammo), starting_reserve);
        for _ in 0..60 {
            host.step(COMBAT_STEP_S, &players, &mut survival, &collider);
        }
        host.act(ranger, reload, &mut survival, &collider).unwrap();
        let reload_steps =
            (OxideWeaponKind::Pistol.spec().reload_duration_s / COMBAT_STEP_S).ceil() as u32 + 2;
        for _ in 0..reload_steps {
            host.step(COMBAT_STEP_S, &players, &mut survival, &collider);
        }
        let reloaded = host.snapshot(ranger).weapon.unwrap();
        assert_eq!(reloaded.magazine, magazine);
        assert_eq!(reloaded.reserve, canceled.reserve - 2);
        assert_eq!(survival.combat_ammo(ranger, ammo), starting_reserve - 2);
        assert!(!reloaded.reloading);

        assert_eq!(
            survival.take_combat_ammo(ranger, ammo, u32::MAX),
            starting_reserve - 2
        );
        survival.set_combat_magazine(ranger, OxideWeaponKind::Pistol, 0);
        host.act(ranger, trigger(true), &mut survival, &collider)
            .unwrap();
        host.act(ranger, reload, &mut survival, &collider).unwrap();
        for _ in 0..reload_steps {
            host.step(COMBAT_STEP_S, &players, &mut survival, &collider);
        }
        let dry = host.snapshot(ranger).weapon.unwrap();
        assert_eq!((dry.magazine, dry.reserve, dry.reloading), (0, 0, false));
    }

    #[test]
    fn hosted_inventory_owns_the_hunting_blade_and_blocks_unowned_guns() {
        let collider = flat_collider();
        let mut host = CombatHost::new(&collider);
        let mut survival = SurvivalHost::new().unwrap();
        let id = survival.connect("Forester").unwrap();
        let inventory = survival.snapshot(id).unwrap().inventory;
        assert_eq!(inventory.get(HUNTING_BLADE_ROW), Some(&1));
        assert_eq!(inventory.get("Pistol"), Some(&1));
        let select = |weapon, hunting_blade| CombatIntent::Control {
            weapon,
            hunting_blade,
            trigger: false,
            guard: false,
            reload: false,
            aim_yaw: 0.0,
            aim_pitch: 0.0,
        };
        for missing in [
            OxideWeaponKind::Rifle,
            OxideWeaponKind::Shotgun,
            OxideWeaponKind::Bow,
        ] {
            assert!(
                host.act(id, select(Some(missing), false), &mut survival, &collider)
                    .is_err()
            );
            assert!(host.snapshot(id).weapon.is_none());
        }
        host.act(id, select(None, true), &mut survival, &collider)
            .unwrap();
        assert!(host.held_hunting_blade(id));
        host.act(
            id,
            select(Some(OxideWeaponKind::Pistol), false),
            &mut survival,
            &collider,
        )
        .unwrap();
        assert!(!host.held_hunting_blade(id));
        assert_eq!(host.weapon_kind(id), Some(OxideWeaponKind::Pistol));
    }

    #[test]
    fn checkpoint_restores_the_same_defeated_giant_without_a_new_reward() {
        let collider = flat_collider();
        let mut host = CombatHost::new(&collider);
        let giant = giant_at_origin(&mut host);
        host.creatures[0].hp = 0.0;
        host.creatures[0].pos = Vec3::X;
        let round_trip = serde_json::to_string(&host.checkpoint()).unwrap();
        let mut restored = CombatHost::new(&collider);
        restored.restore_checkpoint(serde_json::from_str(&round_trip).unwrap());
        let mut survival = SurvivalHost::new().unwrap();
        let id = survival.connect("Forester").unwrap();
        restored.hit_creature(Some(id), giant, Vec3::X, 100.0, false, &mut survival);
        let snapshot = restored.snapshot(id);
        let enemy = snapshot
            .creatures
            .iter()
            .find(|creature| creature.id == giant)
            .unwrap();
        assert_eq!((enemy.hp, enemy.pos), (0.0, Vec3::X));
        assert_eq!(enemy.death_time, 30.0);
        assert!(snapshot.effects.is_empty());
        assert!(
            !survival
                .snapshot(id)
                .unwrap()
                .inventory
                .contains_key("Hide")
        );
    }
}
