// SPDX-License-Identifier: MPL-2.0
//! Three-mode hybrid combat (**KOTOR RTwP d20** ↔ **Action Duel** ↔ **Encore Rhythm**),
//! full party & boss combat roster (including 3-phase **Lord Dobrai**), real **`foreplay-ai`**
//! tactical enemy decision-making, all **7 TekkaJem Action Pillars**, **IceHackingGrid**
//! Station Zero preset, and **Echo Deck** (20-beat harmonic Pazaak duel).

use std::collections::BTreeMap;

use bevy_math::Vec3;
use foreplay_ai::{
    AiAgentComponent, Consideration, EntityId, ResponseCurve, SenseKind, StimulusEvent,
    UtilityAction, UtilityDecision,
};
use foreplay_rpg::kotor_immersive::{
    D20CombatantStats, IceHackingGrid, IceNode, IceNodeKind, KotorImmersiveError,
    SavingThrowBonuses,
};
use foreplay_rpg::kotor_modules::{CombatPlayMode, DualCombatController};
use serde::{Deserialize, Serialize};

use crate::world_water::WaterGameplayState;

/// Total combatants registered in [`build_dual_combat`] (10 playable party heroes + 8 enemies/bosses).
pub const FULL_COMBAT_ROSTER_COUNT: usize = 18;

fn make_combatant(
    id: &str,
    hp: i32,
    attack_bonus: i32,
    defense_ac: i32,
    dice_count: u8,
    die_sides: u8,
    damage_bonus: i32,
    crit_min: u8,
    saves: (i32, i32, i32),
) -> D20CombatantStats {
    D20CombatantStats {
        id: id.to_string(),
        hp,
        max_hp: hp,
        attack_bonus,
        defense_ac,
        damage_dice_count: dice_count,
        damage_die_sides: die_sides,
        damage_bonus,
        crit_threat_min: crit_min,
        crit_multiplier: 2,
        saves: SavingThrowBonuses {
            fortitude: saves.0,
            reflex: saves.1,
            will: saves.2,
        },
    }
}

/// Creates the full playable hybrid combat controller initialized with all key party heroes,
/// faction enemies, and the multi-phase **Lord Dobrai** boss.
pub fn build_dual_combat(seed: u64, default_mode: CombatPlayMode) -> DualCombatController {
    let mut ctrl = DualCombatController::new(seed);
    ctrl.switch_mode(default_mode);

    let roster = [
        // --- 10 Playable Party Heroes ---
        make_combatant("jem", 120, 11, 19, 2, 8, 6, 19, (7, 9, 10)),
        make_combatant("bramble", 165, 12, 17, 2, 10, 8, 20, (11, 6, 6)),
        make_combatant("rio", 135, 12, 19, 2, 8, 7, 19, (9, 10, 8)),
        make_combatant("kimber", 100, 9, 17, 1, 10, 5, 19, (6, 10, 9)),
        make_combatant("aja", 105, 9, 18, 1, 8, 5, 20, (7, 8, 10)),
        make_combatant("shana", 110, 10, 18, 2, 6, 5, 19, (6, 9, 12)),
        make_combatant("mutan", 95, 8, 18, 1, 8, 4, 20, (8, 7, 8)),
        make_combatant("andro", 115, 12, 20, 2, 6, 7, 18, (7, 12, 7)),
        make_combatant("static9", 130, 13, 18, 2, 8, 9, 19, (10, 9, 5)),
        make_combatant("pegas", 185, 11, 21, 2, 10, 8, 20, (12, 6, 7)),
        // --- 8 Enemies & Bosses (Syndicate, Radam, Rift, Leviathan, Skimmer Raiders, Lord Dobrai) ---
        make_combatant("red_soldier_01", 75, 8, 15, 1, 8, 5, 20, (6, 5, 3)),
        make_combatant("syndicate_trooper_02", 80, 9, 16, 1, 8, 5, 20, (6, 6, 4)),
        make_combatant("radam_drone_01", 65, 9, 16, 1, 6, 4, 20, (4, 9, 4)),
        make_combatant("radam_drone_02", 70, 10, 16, 1, 8, 5, 19, (4, 9, 5)),
        make_combatant("rift_walker_01", 110, 11, 17, 2, 6, 6, 19, (7, 10, 8)),
        make_combatant("abyssal_leviathan", 220, 13, 18, 3, 8, 9, 20, (14, 5, 9)),
        make_combatant("skimmer_raider_01", 85, 10, 17, 1, 10, 6, 19, (6, 11, 4)),
        make_combatant("lord_dobrai", 360, 15, 20, 3, 8, 10, 18, (13, 11, 12)),
    ];

    for c in roster {
        ctrl.rtwp.register_combatant(c);
    }
    ctrl
}

// ============================================================================
// Multi-Phase Lord Dobrai Boss State Machine
// ============================================================================

/// Three escalating combat phases for **Lord Dobrai** (Obsidian Choir & Shattered Echo).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DobraiBossPhase {
    /// Phase 1 (HP > 66%): Heavy resonance shield, Radam drone summons, shockwave telegraph.
    ShieldedOverlord,
    /// Phase 2 (33% < HP <= 66%): Drops shield for high-speed Rift Dash flanking cleaves.
    RiftDash,
    /// Phase 3 (HP <= 33%): Overdriven dark Voltekka beam telegraph & maximum aggression.
    VoltekkaOverdrive,
}

impl DobraiBossPhase {
    #[must_use]
    pub const fn armor_damage_reduction(self) -> f32 {
        match self {
            Self::ShieldedOverlord => 0.35,
            Self::RiftDash => 0.15,
            Self::VoltekkaOverdrive => 0.05,
        }
    }

    #[must_use]
    pub const fn telegraph_ability_name(self) -> &'static str {
        match self {
            Self::ShieldedOverlord => "Resonance Shield Shockwave",
            Self::RiftDash => "Rift Phase-Dash Cleave",
            Self::VoltekkaOverdrive => "Dark Voltekka Overdrive Beam",
        }
    }
}

/// Receipt emitted whenever Lord Dobrai takes damage.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DobraiDamageReceipt {
    pub raw_damage: i32,
    pub mitigated_damage: i32,
    pub remaining_hp: i32,
    pub phase_before: DobraiBossPhase,
    pub phase_after: DobraiBossPhase,
    pub phase_shifted: bool,
    pub defeated: bool,
}

/// Live multi-phase boss controller for **Lord Dobrai**.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DobraiBossState {
    pub hp: i32,
    pub max_hp: i32,
    pub phase: DobraiBossPhase,
    pub shield_integrity: f32,
    pub overdrive_charge: f32,
    pub summons_spawned: u32,
    pub telegraphed_attack: Option<String>,
}

impl Default for DobraiBossState {
    fn default() -> Self {
        Self::new()
    }
}

impl DobraiBossState {
    #[must_use]
    pub fn new() -> Self {
        Self {
            hp: 360,
            max_hp: 360,
            phase: DobraiBossPhase::ShieldedOverlord,
            shield_integrity: 100.0,
            overdrive_charge: 0.0,
            summons_spawned: 0,
            telegraphed_attack: Some(DobraiBossPhase::ShieldedOverlord.telegraph_ability_name().into()),
        }
    }

    #[must_use]
    pub fn hp_ratio(&self) -> f32 {
        (self.hp.max(0) as f32) / (self.max_hp.max(1) as f32)
    }

    #[must_use]
    pub const fn is_defeated(&self) -> bool {
        self.hp <= 0
    }

    /// Applies damage to Lord Dobrai, accounting for current phase armor reduction and
    /// transitioning across `ShieldedOverlord -> RiftDash -> VoltekkaOverdrive`.
    pub fn apply_damage(&mut self, raw_damage: i32) -> DobraiDamageReceipt {
        let phase_before = self.phase;
        let dr = if self.phase == DobraiBossPhase::ShieldedOverlord && self.shield_integrity > 0.0 {
            self.phase.armor_damage_reduction()
        } else {
            self.phase.armor_damage_reduction() * 0.5
        };
        let mitigated = ((raw_damage.max(0) as f32) * (1.0 - dr)).round().max(1.0) as i32;
        if self.phase == DobraiBossPhase::ShieldedOverlord {
            self.shield_integrity = (self.shield_integrity - (raw_damage.max(0) as f32) * 0.8).max(0.0);
        }
        self.hp = (self.hp - mitigated).max(0);
        self.overdrive_charge = (self.overdrive_charge + 0.28).min(1.0);

        let ratio = self.hp_ratio();
        let phase_after = if ratio > 0.66 {
            DobraiBossPhase::ShieldedOverlord
        } else if ratio > 0.33 {
            DobraiBossPhase::RiftDash
        } else {
            DobraiBossPhase::VoltekkaOverdrive
        };

        let phase_shifted = phase_after != phase_before;
        if phase_shifted {
            self.phase = phase_after;
            self.telegraphed_attack = Some(phase_after.telegraph_ability_name().to_string());
            if phase_after == DobraiBossPhase::RiftDash {
                self.summons_spawned += 2; // Reinforcing Radam drones
            } else if phase_after == DobraiBossPhase::VoltekkaOverdrive {
                self.overdrive_charge = 1.0;
            }
        }

        DobraiDamageReceipt {
            raw_damage,
            mitigated_damage: mitigated,
            remaining_hp: self.hp,
            phase_before,
            phase_after,
            phase_shifted,
            defeated: self.is_defeated(),
        }
    }
}

// ============================================================================
// Real `foreplay-ai` Enemy Tactical Decision Brain
// ============================================================================

/// High-level tactical intent produced by [`StarlightEnemyAi`] via `foreplay_ai::UtilityBrain`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EnemyTacticalIntent {
    /// Redirected onto Synergy's active Hologram Decoy!
    EngageDecoy,
    /// Retreating to cover when wounded and under fire.
    SeekCover,
    /// Telegraphing a heavy attack (shockwave / Voltekka / beam) when charge is ready.
    TelegraphHeavyAttack,
    /// Lateral flanking maneuver around the player's guard arc.
    FlankTarget,
}

/// Complete tactical decision frame produced by [`StarlightEnemyAi::decide_tactical_action`].
#[derive(Clone, Debug, PartialEq)]
pub struct TacticalAiDecision {
    pub enemy_id: String,
    pub intent: EnemyTacticalIntent,
    pub utility_decision: UtilityDecision,
    pub target_position: Vec3,
    pub steering_velocity: Vec3,
    pub distracted_by_decoy: bool,
}

/// Real `foreplay-ai` (`AiAgentComponent` + `UtilityBrain` + `SensoryPerception`) enemy
/// tactical controller supporting cover-seeking, flanking, heavy telegraphs, and aggro
/// redirection onto Synergy's Hologram Decoys.
#[derive(Clone, Debug)]
pub struct StarlightEnemyAi {
    pub enemy_id: String,
    pub agent: AiAgentComponent,
}

impl StarlightEnemyAi {
    /// Creates a tactical enemy AI agent wired with Dave Mark response curves in `foreplay-ai`.
    #[must_use]
    pub fn new(enemy_id: impl Into<String>, position: Vec3, forward: Vec3) -> Self {
        let mut agent = AiAgentComponent::new(position, forward);
        agent.utility_brain.switch_threshold = 0.05;

        // 1. Engage Synergy Hologram Decoy (highest weight when active & perceived!)
        agent.utility_brain.add_action(UtilityAction {
            id: "engage_hologram_decoy".to_string(),
            base_weight: 2.20,
            inertia_bonus: 0.15,
            priority: 100,
            considerations: vec![Consideration {
                blackboard_key: "decoy_active".to_string(),
                min_input: 0.0,
                max_input: 1.0,
                curve: ResponseCurve::Step {
                    threshold: 0.5,
                    low: 0.0,
                    high: 1.0,
                },
                invert: false,
            }],
        });

        // 2. Seek Cover when HP ratio is low (< 40%) and under fire
        agent.utility_brain.add_action(UtilityAction {
            id: "seek_cover".to_string(),
            base_weight: 1.50,
            inertia_bonus: 0.10,
            priority: 80,
            considerations: vec![
                Consideration {
                    blackboard_key: "hp_ratio".to_string(),
                    min_input: 0.0,
                    max_input: 1.0,
                    curve: ResponseCurve::Step {
                        threshold: 0.40,
                        low: 1.0,
                        high: 0.0,
                    },
                    invert: false,
                },
                Consideration {
                    blackboard_key: "under_fire".to_string(),
                    min_input: 0.0,
                    max_input: 1.0,
                    curve: ResponseCurve::Linear {
                        slope: 1.0,
                        intercept: 0.0,
                    },
                    invert: false,
                },
            ],
        });

        // 3. Telegraph Heavy Attack when charge >= 0.85 and target is within engagement range
        agent.utility_brain.add_action(UtilityAction {
            id: "telegraph_heavy_attack".to_string(),
            base_weight: 1.35,
            inertia_bonus: 0.08,
            priority: 70,
            considerations: vec![
                Consideration {
                    blackboard_key: "heavy_charge".to_string(),
                    min_input: 0.0,
                    max_input: 1.0,
                    curve: ResponseCurve::Step {
                        threshold: 0.85,
                        low: 0.0,
                        high: 1.0,
                    },
                    invert: false,
                },
                Consideration {
                    blackboard_key: "target_dist".to_string(),
                    min_input: 0.0,
                    max_input: 25.0,
                    curve: ResponseCurve::Linear {
                        slope: 1.0,
                        intercept: 0.0,
                    },
                    invert: true,
                },
            ],
        });

        // 4. Flank Target (default aggressive lateral flanking maneuver)
        agent.utility_brain.add_action(UtilityAction {
            id: "flank_target".to_string(),
            base_weight: 0.95,
            inertia_bonus: 0.05,
            priority: 50,
            considerations: vec![Consideration {
                blackboard_key: "hp_ratio".to_string(),
                min_input: 0.0,
                max_input: 1.0,
                curve: ResponseCurve::Linear {
                    slope: 0.85,
                    intercept: 0.15,
                },
                invert: false,
            }],
        });

        Self {
            enemy_id: enemy_id.into(),
            agent,
        }
    }

    /// Evaluates sensory stimuli (player & optional Synergy Hologram Decoy), ticks the real
    /// `foreplay_ai::AiAgentComponent`, and returns the chosen tactical action & steering vector.
    pub fn decide_tactical_action(
        &mut self,
        hp_ratio: f32,
        under_fire: bool,
        heavy_charge: f32,
        player_pos: Vec3,
        cover_pos: Vec3,
        tekka_state: Option<&TekkaJemActionState>,
    ) -> TacticalAiDecision {
        // Feed real sensory stimulus for player visibility / presence.
        let player_stim = StimulusEvent {
            source: EntityId(1),
            sense: SenseKind::Sight,
            position: player_pos,
            strength: 0.9,
            priority: 120,
            occluded: false,
        };
        let _ = self.agent.on_stimulus(&player_stim);

        let decoy_pos = tekka_state.and_then(|s| s.active_decoy_position());
        if let Some(dpos) = decoy_pos {
            let decoy_stim = StimulusEvent {
                source: EntityId(99),
                sense: SenseKind::Hearing,
                position: dpos,
                strength: 1.0,
                priority: 255,
                occluded: false,
            };
            let _ = self.agent.on_stimulus(&decoy_stim);
        }

        let target_dist = self.agent.position.distance(player_pos);
        self.agent
            .blackboard
            .set_float("hp_ratio", f64::from(hp_ratio.clamp(0.0, 1.0)));
        self.agent
            .blackboard
            .set_float("under_fire", if under_fire { 1.0 } else { 0.0 });
        self.agent
            .blackboard
            .set_float("heavy_charge", f64::from(heavy_charge.clamp(0.0, 1.0)));
        self.agent
            .blackboard
            .set_float("target_dist", f64::from(target_dist));
        self.agent
            .blackboard
            .set_float("decoy_active", if decoy_pos.is_some() { 1.0 } else { 0.0 });

        let tick_out = self.agent.step_tick(None);
        let decision = tick_out.selected_utility.unwrap_or(UtilityDecision {
            action_id: "flank_target".to_string(),
            score: 0.1,
        });

        let (intent, target_position, distracted_by_decoy) = match decision.action_id.as_str() {
            "engage_hologram_decoy" => (
                EnemyTacticalIntent::EngageDecoy,
                decoy_pos.unwrap_or(player_pos),
                true,
            ),
            "seek_cover" => (EnemyTacticalIntent::SeekCover, cover_pos, false),
            "telegraph_heavy_attack" => {
                (EnemyTacticalIntent::TelegraphHeavyAttack, player_pos, false)
            }
            _ => {
                // Compute a lateral flanking point 45 deg off the target line.
                let to_player = (player_pos - self.agent.position).normalize_or_zero();
                let lateral = Vec3::new(-to_player.z, 0.0, to_player.x);
                let flank_pt = player_pos + lateral * 4.5 - to_player * 2.0;
                (EnemyTacticalIntent::FlankTarget, flank_pt, false)
            }
        };

        let dir = (target_position - self.agent.position).normalize_or_zero();
        let speed = match intent {
            EnemyTacticalIntent::SeekCover => 6.5,
            EnemyTacticalIntent::EngageDecoy => 5.5,
            EnemyTacticalIntent::TelegraphHeavyAttack => 1.5,
            EnemyTacticalIntent::FlankTarget => 5.0,
        };
        let steering_velocity = dir * speed;
        self.agent.velocity = steering_velocity;
        if dir.length_squared() > 1e-4 {
            self.agent.forward = dir;
        }

        TacticalAiDecision {
            enemy_id: self.enemy_id.clone(),
            intent,
            utility_decision: decision,
            target_position,
            steering_velocity,
            distracted_by_decoy,
        }
    }
}

// ============================================================================
// All 7 TekkaJem Action Pillars (`TekkaJemActionState` + `TekkaJemActionCommand`)
// ============================================================================

/// Active Synergy Hologram Decoy pulling `foreplay-ai` enemy aggro for `remaining_ticks`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ActiveHologramDecoy {
    pub position: [f32; 3],
    pub remaining_ticks: u32,
}

/// Active boomerang Twin Lance projectile flight state.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TwinLanceFlight {
    pub target: [f32; 3],
    pub outbound_distance_m: f32,
    pub recalled: bool,
}

/// Commands invoking all **7 core TekkaJem Action Pillars**.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum TekkaJemActionCommand {
    /// Pillar 1: Activate Tekkaman Crystal armor (+AC, +Vibe regen, 52s launch/overdrive meter).
    CrystalTransform,
    /// Pillar 2: Fire high-damage linear plasma Voltekka beam (+ water steam flash coordinates).
    VoltekkaBeam {
        origin: [f32; 3],
        direction: [f32; 3],
        range_m: f32,
    },
    /// Pillar 3: Spawn Synergy Hologram Decoy pulling `foreplay-ai` enemy aggro for N ticks.
    SynergyHologramDecoy {
        position: [f32; 3],
        duration_ticks: u32,
    },
    /// Pillar 4: Summon/mount or dismount Pegas mech-surfboard for high-speed canyon/water traversal.
    PegasSurfMount { engage: bool },
    /// Pillar 5: Surface-normal gravity lock for Orbital Ring rotating hull traversal.
    MagBootsToggle {
        enabled: bool,
        surface_normal: [f32; 3],
    },
    /// Pillar 6: Zip-line Tek-Wire grapple pull toward an anchor point or enemy.
    TekWireGrapple { anchor: [f32; 3] },
    /// Pillar 7: Throw boomerang Twin Lance (`recall: false`) or active recall slash (`recall: true`).
    TwinLanceThrowAndRecall { target: [f32; 3], recall: bool },
}

/// Telemetry receipt emitted when executing a [`TekkaJemActionCommand`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TekkaJemActionReceipt {
    pub damage_dealt: i32,
    pub steam_flash_segment: Option<([f32; 3], [f32; 3])>,
    pub grapple_pull_velocity: Option<[f32; 3]>,
    pub decoy_spawned: bool,
    pub lance_recall_damage: i32,
}

/// Authoritative runtime state across all **7 TekkaJem Action Pillars**.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TekkaJemActionState {
    pub actor_position: [f32; 3],
    /// Pillar 1: Crystal Transform armor state.
    pub crystal_armor_active: bool,
    pub crystal_overdrive_secs: f32,
    pub armor_ac_bonus: i32,
    pub vibe_regen_per_sec: f32,
    /// Pillar 2: Last Voltekka beam discharge telemetry.
    pub voltekka_cooldown_secs: f32,
    pub voltekka_shots_fired: u32,
    /// Pillar 3: Active Synergy Hologram Decoy.
    pub hologram_decoy: Option<ActiveHologramDecoy>,
    /// Pillar 4: Pegas mech-surfboard mount state.
    pub pegas_surf_mounted: bool,
    pub traversal_speed_scale: f32,
    pub aerial_boost_charge: f32,
    /// Pillar 5: Mag-Boots surface-normal gravity lock.
    pub mag_boots_locked: bool,
    pub gravity_up_normal: [f32; 3],
    /// Pillar 6: Tek-Wire grapple anchor target.
    pub active_grapple_anchor: Option<[f32; 3]>,
    /// Pillar 7: Twin Lance boomerang throw/recall state.
    pub twin_lance_flight: Option<TwinLanceFlight>,
}

impl Default for TekkaJemActionState {
    fn default() -> Self {
        Self::new(Vec3::ZERO)
    }
}

impl TekkaJemActionState {
    /// Canonical 52-second Tekkaman Crystal overdrive ceiling.
    pub const CRYSTAL_OVERDRIVE_DURATION_SECS: f32 = 52.0;

    #[must_use]
    pub fn new(actor_position: Vec3) -> Self {
        Self {
            actor_position: actor_position.to_array(),
            crystal_armor_active: false,
            crystal_overdrive_secs: 0.0,
            armor_ac_bonus: 0,
            vibe_regen_per_sec: 4.0,
            voltekka_cooldown_secs: 0.0,
            voltekka_shots_fired: 0,
            hologram_decoy: None,
            pegas_surf_mounted: false,
            traversal_speed_scale: 1.0,
            aerial_boost_charge: 1.0,
            mag_boots_locked: false,
            gravity_up_normal: [0.0, 1.0, 0.0],
            active_grapple_anchor: None,
            twin_lance_flight: None,
        }
    }

    /// Returns the world position of an active Synergy Hologram Decoy if one is live.
    #[must_use]
    pub fn active_decoy_position(&self) -> Option<Vec3> {
        self.hologram_decoy
            .filter(|d| d.remaining_ticks > 0)
            .map(|d| Vec3::from_array(d.position))
    }

    /// Executes one of the **7 TekkaJem Action Pillars**, coupling directly to
    /// [`WaterGameplayState`] (Voltekka steam-flash) and [`DobraiBossState`] when supplied.
    pub fn execute_command(
        &mut self,
        cmd: TekkaJemActionCommand,
        water: Option<&mut WaterGameplayState>,
        boss: Option<&mut DobraiBossState>,
    ) -> TekkaJemActionReceipt {
        let mut receipt = TekkaJemActionReceipt {
            damage_dealt: 0,
            steam_flash_segment: None,
            grapple_pull_velocity: None,
            decoy_spawned: false,
            lance_recall_damage: 0,
        };

        match cmd {
            TekkaJemActionCommand::CrystalTransform => {
                self.crystal_armor_active = true;
                self.crystal_overdrive_secs = Self::CRYSTAL_OVERDRIVE_DURATION_SECS;
                self.armor_ac_bonus = 6;
                self.vibe_regen_per_sec = 12.0;
            }
            TekkaJemActionCommand::VoltekkaBeam {
                origin,
                direction,
                range_m,
            } => {
                let start = Vec3::from_array(origin);
                let dir = Vec3::from_array(direction).normalize_or_zero();
                let clean_dir = if dir.length_squared() > 1e-4 {
                    dir
                } else {
                    Vec3::NEG_Z
                };
                let end = start + clean_dir * range_m.clamp(4.0, 120.0);
                let base_dmg = if self.crystal_armor_active { 135 } else { 85 };
                self.voltekka_cooldown_secs = 4.5;
                self.voltekka_shots_fired += 1;

                if let Some(w) = water {
                    w.trigger_voltekka_steam_flash(start, end);
                }
                if let Some(b) = boss {
                    let res = b.apply_damage(base_dmg);
                    receipt.damage_dealt = res.mitigated_damage;
                } else {
                    receipt.damage_dealt = base_dmg;
                }
                receipt.steam_flash_segment = Some((start.to_array(), end.to_array()));
            }
            TekkaJemActionCommand::SynergyHologramDecoy {
                position,
                duration_ticks,
            } => {
                self.hologram_decoy = Some(ActiveHologramDecoy {
                    position,
                    remaining_ticks: duration_ticks.max(1),
                });
                receipt.decoy_spawned = true;
            }
            TekkaJemActionCommand::PegasSurfMount { engage } => {
                self.pegas_surf_mounted = engage;
                self.traversal_speed_scale = if engage { 2.4 } else { 1.0 };
                if engage {
                    self.aerial_boost_charge = 1.0;
                }
            }
            TekkaJemActionCommand::MagBootsToggle {
                enabled,
                surface_normal,
            } => {
                self.mag_boots_locked = enabled;
                if enabled {
                    let n = Vec3::from_array(surface_normal).normalize_or_zero();
                    self.gravity_up_normal = if n.length_squared() > 1e-4 {
                        n.to_array()
                    } else {
                        [0.0, 1.0, 0.0]
                    };
                } else {
                    self.gravity_up_normal = [0.0, 1.0, 0.0];
                }
            }
            TekkaJemActionCommand::TekWireGrapple { anchor } => {
                let start = Vec3::from_array(self.actor_position);
                let target = Vec3::from_array(anchor);
                let delta = target - start;
                let pull_vel = delta.normalize_or_zero() * 28.0;
                self.active_grapple_anchor = Some(anchor);
                // Advance actor partway along the zip-line pull vector.
                let next_pos = start + delta * 0.65;
                self.actor_position = next_pos.to_array();
                receipt.grapple_pull_velocity = Some(pull_vel.to_array());
            }
            TekkaJemActionCommand::TwinLanceThrowAndRecall { target, recall } => {
                let actor = Vec3::from_array(self.actor_position);
                let tgt = Vec3::from_array(target);
                if !recall {
                    let throw_dmg = if self.crystal_armor_active { 46 } else { 32 };
                    self.twin_lance_flight = Some(TwinLanceFlight {
                        target,
                        outbound_distance_m: actor.distance(tgt),
                        recalled: false,
                    });
                    if let Some(b) = boss {
                        receipt.damage_dealt = b.apply_damage(throw_dmg).mitigated_damage;
                    } else {
                        receipt.damage_dealt = throw_dmg;
                    }
                } else if self.twin_lance_flight.take().is_some() {
                    let recall_dmg = if self.crystal_armor_active { 58 } else { 40 };
                    if let Some(b) = boss {
                        let res = b.apply_damage(recall_dmg);
                        receipt.damage_dealt = res.mitigated_damage;
                        receipt.lance_recall_damage = res.mitigated_damage;
                    } else {
                        receipt.damage_dealt = recall_dmg;
                        receipt.lance_recall_damage = recall_dmg;
                    }
                }
            }
        }

        receipt
    }

    /// Advances active TekkaJem timers (Crystal 52s overdrive, Voltekka cooldown, Hologram decoy TTL).
    pub fn step_tick(&mut self, dt_secs: f32) {
        if self.crystal_armor_active {
            self.crystal_overdrive_secs = (self.crystal_overdrive_secs - dt_secs).max(0.0);
            if self.crystal_overdrive_secs <= 0.0 {
                self.crystal_armor_active = false;
                self.armor_ac_bonus = 0;
                self.vibe_regen_per_sec = 4.0;
            }
        }
        if self.voltekka_cooldown_secs > 0.0 {
            self.voltekka_cooldown_secs = (self.voltekka_cooldown_secs - dt_secs).max(0.0);
        }
        if let Some(decoy) = &mut self.hologram_decoy {
            decoy.remaining_ticks = decoy.remaining_ticks.saturating_sub(1);
            if decoy.remaining_ticks == 0 {
                self.hologram_decoy = None;
            }
        }
    }
}

/// Station Zero lockdown intrusion terminal (`IceHackingGrid`).
pub fn build_station_zero_ice_grid() -> Result<IceHackingGrid, KotorImmersiveError> {
    let mut nodes = BTreeMap::new();
    nodes.insert(
        "origin".to_string(),
        IceNode::new(
            "origin",
            IceNodeKind::OriginIoPort,
            1,
            0,
            vec!["relay_a".to_string()],
        ),
    );
    nodes.insert(
        "relay_a".to_string(),
        IceNode::new(
            "relay_a",
            IceNodeKind::Relay,
            1,
            25,
            vec!["turret_bay".to_string(), "dove_hangar_lock".to_string()],
        ),
    );
    nodes.insert(
        "turret_bay".to_string(),
        IceNode::new(
            "turret_bay",
            IceNodeKind::TurretControl,
            2,
            40,
            vec!["firewall".to_string()],
        ),
    );
    nodes.insert(
        "dove_hangar_lock".to_string(),
        IceNode::new(
            "dove_hangar_lock",
            IceNodeKind::Datastore,
            2,
            35,
            vec!["firewall".to_string()],
        ),
    );
    nodes.insert(
        "firewall".to_string(),
        IceNode::new("firewall", IceNodeKind::FirewallSource, 3, 100, vec![]),
    );
    IceHackingGrid::new("origin", nodes, 2, 0.35, 0xD0F5_70A1)
}

// ============================================================================
// Echo Deck — 20-beat harmonic Pazaak-style card minigame
// ============================================================================

/// Side-deck card in **Echo Deck** (played to hit exactly 20 beats without busting).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum EchoCard {
    /// Adds signed harmonic beat shift (`-6..=6`).
    Shift(i32),
    /// Flip card: can be played as `+n` or `-n`.
    Flip(i32),
    /// Rest card: holds exact score for the turn.
    Rest,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum EchoWinner {
    Player,
    Opponent,
    Draw,
}

/// Deterministic single-round Echo Deck duel state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EchoDeckMatch {
    pub player_score: i32,
    pub opponent_score: i32,
    pub player_stood: bool,
    pub opponent_stood: bool,
    pub player_hand: Vec<EchoCard>,
    pub seed: u64,
    pub wager_royalties: u32,
    pub winner: Option<EchoWinner>,
}

impl EchoDeckMatch {
    pub const TARGET: i32 = 20;

    pub fn new(seed: u64, wager_royalties: u32) -> Self {
        Self {
            player_score: 0,
            opponent_score: 0,
            player_stood: false,
            opponent_stood: false,
            player_hand: vec![
                EchoCard::Shift(3),
                EchoCard::Shift(-2),
                EchoCard::Flip(4),
                EchoCard::Rest,
            ],
            seed,
            wager_royalties,
            winner: None,
        }
    }

    fn draw_beat(&mut self) -> i32 {
        self.seed = self.seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        ((z % 10) as i32) + 1
    }

    /// Deals one main beat to the player and optionally plays a side-deck card.
    pub fn player_turn(&mut self, play_card_idx: Option<usize>, flip_negative: bool, stand: bool) {
        if self.winner.is_some() {
            return;
        }
        if !self.player_stood {
            self.player_score += self.draw_beat();
            if let Some(idx) = play_card_idx
                && idx < self.player_hand.len()
            {
                let card = self.player_hand.remove(idx);
                match card {
                    EchoCard::Shift(delta) => self.player_score += delta,
                    EchoCard::Flip(n) => {
                        self.player_score += if flip_negative { -n } else { n };
                    }
                    EchoCard::Rest => {
                        self.player_stood = true;
                    }
                }
            }
            if stand || self.player_score == Self::TARGET {
                self.player_stood = true;
            }
            if self.player_score > Self::TARGET {
                self.winner = Some(EchoWinner::Opponent);
                return;
            }
        }

        if !self.opponent_stood {
            self.opponent_score += self.draw_beat();
            if self.opponent_score >= 17 {
                self.opponent_stood = true;
            }
            if self.opponent_score > Self::TARGET {
                self.winner = Some(EchoWinner::Player);
                return;
            }
        }

        if self.player_stood && self.opponent_stood {
            self.winner = Some(match self.player_score.cmp(&self.opponent_score) {
                std::cmp::Ordering::Greater => EchoWinner::Player,
                std::cmp::Ordering::Less => EchoWinner::Opponent,
                std::cmp::Ordering::Equal => EchoWinner::Draw,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_combat_roster_and_three_phase_dobrai_boss_transitions() {
        let ctrl = build_dual_combat(42, CombatPlayMode::ActionDuel);
        assert_eq!(ctrl.rtwp.combatants.len(), FULL_COMBAT_ROSTER_COUNT);
        for id in [
            "jem",
            "bramble",
            "rio",
            "kimber",
            "static9",
            "pegas",
            "red_soldier_01",
            "radam_drone_01",
            "rift_walker_01",
            "abyssal_leviathan",
            "skimmer_raider_01",
            "lord_dobrai",
        ] {
            assert!(
                ctrl.rtwp.combatants.contains_key(id),
                "missing combatant `{id}`"
            );
        }

        let mut boss = DobraiBossState::new();
        assert_eq!(boss.phase, DobraiBossPhase::ShieldedOverlord);
        assert!(!boss.is_defeated());

        // Phase 1 -> Phase 2 (RiftDash)
        let r1 = boss.apply_damage(195);
        assert_eq!(r1.phase_after, DobraiBossPhase::RiftDash);
        assert!(r1.phase_shifted);
        assert_eq!(boss.summons_spawned, 2);

        // Phase 2 -> Phase 3 (VoltekkaOverdrive)
        let r2 = boss.apply_damage(155);
        assert_eq!(r2.phase_after, DobraiBossPhase::VoltekkaOverdrive);
        assert!(r2.phase_shifted);
        assert_eq!(boss.overdrive_charge, 1.0);

        // Phase 3 -> Defeated
        let r3 = boss.apply_damage(160);
        assert!(r3.defeated);
        assert!(boss.is_defeated());
    }

    #[test]
    fn foreplay_ai_enemy_brain_switches_flank_cover_heavy_and_synergy_decoy_aggro() {
        let mut ai = StarlightEnemyAi::new(
            "syndicate_trooper_02",
            Vec3::new(0.0, 0.0, 12.0),
            Vec3::NEG_Z,
        );
        let player_pos = Vec3::new(0.0, 0.0, 0.0);
        let cover_pos = Vec3::new(-8.0, 0.0, 15.0);

        // Healthy & uncharged -> FlankTarget
        let d_flank = ai.decide_tactical_action(0.95, false, 0.20, player_pos, cover_pos, None);
        assert_eq!(d_flank.intent, EnemyTacticalIntent::FlankTarget);
        assert!(!d_flank.distracted_by_decoy);

        // Low HP & under fire -> SeekCover
        let d_cover = ai.decide_tactical_action(0.25, true, 0.20, player_pos, cover_pos, None);
        assert_eq!(d_cover.intent, EnemyTacticalIntent::SeekCover);
        assert_eq!(d_cover.target_position, cover_pos);

        // Healthy & heavy charge ready -> TelegraphHeavyAttack
        let d_heavy = ai.decide_tactical_action(0.90, false, 0.95, player_pos, cover_pos, None);
        assert_eq!(d_heavy.intent, EnemyTacticalIntent::TelegraphHeavyAttack);

        // Synergy Hologram Decoy spawned -> pulls aggro immediately!
        let mut tekka = TekkaJemActionState::new(player_pos);
        let decoy_pos = Vec3::new(9.0, 0.0, 5.0);
        tekka.execute_command(
            TekkaJemActionCommand::SynergyHologramDecoy {
                position: decoy_pos.to_array(),
                duration_ticks: 3,
            },
            None,
            None,
        );
        let d_decoy =
            ai.decide_tactical_action(0.90, false, 0.95, player_pos, cover_pos, Some(&tekka));
        assert_eq!(d_decoy.intent, EnemyTacticalIntent::EngageDecoy);
        assert!(d_decoy.distracted_by_decoy);
        assert_eq!(d_decoy.target_position, decoy_pos);

        // After 3 ticks the decoy expires and aggro returns to the player.
        for _ in 0..3 {
            tekka.step_tick(1.0 / 60.0);
        }
        assert!(tekka.active_decoy_position().is_none());
        let d_after =
            ai.decide_tactical_action(0.90, false, 0.95, player_pos, cover_pos, Some(&tekka));
        assert_eq!(d_after.intent, EnemyTacticalIntent::TelegraphHeavyAttack);
    }

    #[test]
    fn all_seven_tekkajem_action_pillars_integrate_with_water_and_boss() {
        let mut tekka = TekkaJemActionState::new(Vec3::new(0.0, 1.0, 0.0));
        let mut water = WaterGameplayState::new();
        let mut boss = DobraiBossState::new();

        // 1. CrystalTransform
        tekka.execute_command(TekkaJemActionCommand::CrystalTransform, None, None);
        assert!(tekka.crystal_armor_active);
        assert_eq!(tekka.armor_ac_bonus, 6);
        assert!((tekka.crystal_overdrive_secs - 52.0).abs() < 1e-4);

        // 2. VoltekkaBeam -> damages Dobrai AND emits steam flash into WaterGameplayState!
        let beam = tekka.execute_command(
            TekkaJemActionCommand::VoltekkaBeam {
                origin: [0.0, 1.0, 0.0],
                direction: [1.0, 0.0, 0.0],
                range_m: 36.0,
            },
            Some(&mut water),
            Some(&mut boss),
        );
        assert!(beam.damage_dealt >= 80);
        assert!(beam.steam_flash_segment.is_some());
        assert!(water.is_obscured_by_steam(Vec3::new(18.0, 0.0, 1.0)));

        // 3. SynergyHologramDecoy
        let decoy = tekka.execute_command(
            TekkaJemActionCommand::SynergyHologramDecoy {
                position: [5.0, 0.0, -4.0],
                duration_ticks: 10,
            },
            None,
            None,
        );
        assert!(decoy.decoy_spawned);
        assert!(tekka.active_decoy_position().is_some());

        // 4. PegasSurfMount
        tekka.execute_command(TekkaJemActionCommand::PegasSurfMount { engage: true }, None, None);
        assert!(tekka.pegas_surf_mounted);
        assert!(tekka.traversal_speed_scale > 2.0);

        // 5. MagBootsToggle (Orbital Ring rotating hull surface normal)
        tekka.execute_command(
            TekkaJemActionCommand::MagBootsToggle {
                enabled: true,
                surface_normal: [0.0, 0.0, 1.0],
            },
            None,
            None,
        );
        assert!(tekka.mag_boots_locked);
        assert_eq!(tekka.gravity_up_normal, [0.0, 0.0, 1.0]);

        // 6. TekWireGrapple
        let grapple = tekka.execute_command(
            TekkaJemActionCommand::TekWireGrapple {
                anchor: [20.0, 8.0, 0.0],
            },
            None,
            None,
        );
        assert!(grapple.grapple_pull_velocity.is_some());
        assert!(tekka.actor_position[0] > 10.0);

        // 7. TwinLanceThrowAndRecall (outbound throw + active recall slash damage!)
        let throw_rec = tekka.execute_command(
            TekkaJemActionCommand::TwinLanceThrowAndRecall {
                target: [30.0, 1.0, 0.0],
                recall: false,
            },
            None,
            Some(&mut boss),
        );
        assert!(throw_rec.damage_dealt > 0);
        assert!(tekka.twin_lance_flight.is_some());

        let recall_rec = tekka.execute_command(
            TekkaJemActionCommand::TwinLanceThrowAndRecall {
                target: [30.0, 1.0, 0.0],
                recall: true,
            },
            None,
            Some(&mut boss),
        );
        assert!(recall_rec.lance_recall_damage > 0);
        assert!(tekka.twin_lance_flight.is_none());
    }
}
