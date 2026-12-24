// SPDX-License-Identifier: MPL-2.0
//! Explicit, single-target encounter actions for the two authored combat scenes.

use super::{FIXED_STEP_HZ, HydratedGameSession, IrScene, has_group, prop_bool};
use bevy_math::Vec3;
use foreplay_abilities::{
    AttributeModifier, EffectDuration, GameplayAbilitySpec, GameplayEffect, GameplayTagContainer,
    ModifierOp, ResourceCost,
};

const POUND: &str = "ga_skill_ground_pound";
const DECOY: &str = "ga_synergy_hologram_decoy";

pub(super) fn configure(scene: &IrScene, spec: &mut GameplayAbilitySpec) {
    // The fixtures author the grants and starting pools. Mana prices and the
    // half-second ground pound lockout are local balance choices.
    let (amount, ticks) = match spec.id.as_str() {
        POUND => (20.0, 60),
        DECOY => {
            let Some(seconds) = scene.feel_overrides.get("synergy.decoy_duration_s") else {
                return;
            };
            (25.0, (seconds * f64::from(FIXED_STEP_HZ)).round() as u32)
        }
        _ => return,
    };
    spec.cooldown_ticks = ticks.max(1);
    spec.costs.push(ResourceCost {
        attribute: "Mana".into(),
        amount,
    });
}

impl HydratedGameSession {
    /// Resolve a ground pound or hologram immediately on activation. GAS
    /// handles the subsequent recovery and cooldown on the usual 120 Hz clock.
    /// Select the first eligible live opponent in deterministic node order.
    pub fn use_encounter_ability(&mut self, id: &str) -> Result<(), String> {
        let (&player, hero) = self
            .combatants
            .iter()
            .find(|(key, actor)| {
                has_group(&self.scene.nodes[key], "players") && actor.duel.hp > 0.0
            })
            .ok_or("no live player")?;
        let spec = hero
            .abilities
            .granted_abilities
            .get(id)
            .ok_or("skill not granted")?;
        if spec.costs.is_empty() {
            return Err("no encounter rules for this skill".into());
        }

        let (&target, opponent) = self
            .combatants
            .iter()
            .find(|(key, actor)| {
                let node = &self.scene.nodes[key];
                if **key == player || actor.duel.hp <= 0.0 || !has_group(node, "enemies") {
                    return false;
                }
                match id {
                    POUND => has_group(node, "boss"),
                    DECOY => {
                        prop_bool(node, "aggro_prefers_decoy") == Some(true)
                            && self
                                .scene
                                .feel_overrides
                                .get("synergy.decoy_aggro_radius_m")
                                .is_some_and(|radius| {
                                    Vec3::from(hero.position).distance(Vec3::from(actor.position))
                                        <= *radius as f32
                                })
                    }
                    _ => false,
                }
            })
            .ok_or("no eligible opponent")?;

        let (attribute, op, magnitude, duration, tags) = match id {
            POUND => {
                let power = hero
                    .abilities
                    .attributes
                    .current("AttackPower")
                    .ok_or("missing power")?;
                let defense = opponent
                    .abilities
                    .attributes
                    .current("DefensePower")
                    .ok_or("missing defense")?;
                (
                    "Health",
                    ModifierOp::Add,
                    -(power * 3.0 - defense).max(1.0),
                    EffectDuration::Instant,
                    GameplayTagContainer::new(),
                )
            }
            // Represent distraction by suppressing the opponent's attack
            // while the illusion lasts. Expiry restores the underlying power.
            DECOY => (
                "AttackPower",
                ModifierOp::Override,
                0.0,
                EffectDuration::Duration {
                    ticks: spec.cooldown_ticks,
                },
                GameplayTagContainer::from_strs(&["State.Distracted"]),
            ),
            _ => return Err("unsupported skill".into()),
        };

        // All target validation precedes the atomic GAS activation check.
        self.combatants
            .get_mut(&player)
            .unwrap()
            .abilities
            .try_activate(id)
            .map_err(|e| e.to_string())?;
        let actor = self.combatants.get_mut(&target).unwrap();
        actor.abilities.apply_effect(GameplayEffect {
            id: id.into(),
            duration,
            period_ticks: None,
            modifiers: vec![AttributeModifier {
                attribute: attribute.into(),
                op,
                magnitude,
            }],
            granted_tags: tags,
            max_stacks: 1,
        });
        if id == POUND {
            actor.duel.hp = actor.abilities.attributes.current("Health").unwrap();
        }
        Ok(())
    }
}
