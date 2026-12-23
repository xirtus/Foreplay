// SPDX-License-Identifier: MPL-2.0
//! Client input and presentation for the shared combat simulation.

use std::collections::HashMap;
use std::f32::consts::PI;

use bevy_math::Vec3;
use foreplay_player::oxide_mst::weapons::{OxideWeaponKind, WeaponInput};
use oxide_mst::PlayerId;

use super::lan_combat::{CombatEffect, CombatEffectKind, CombatIntent, Defense, WeaponHud};
use super::{
    ActiveHotbarSlot, HotbarTool, InputState, OxideAnimClip, OxideCollisionWorld, OxideSim,
    SurvivalPeer, audio, network, vfx,
};

#[derive(Debug, Default)]
pub(super) struct HostedCombatView {
    last_effect: Option<u64>,
    actions: HashMap<PlayerId, (CombatEffectKind, f32)>,
    pub(super) weapon: Option<WeaponHud>,
    pub(super) defeated: bool,
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct ActionPose {
    pub(super) strike: Option<f32>,
    pub(super) hurt: Option<f32>,
    pub(super) fall: Option<f32>,
    pub(super) reach: f32,
    pub(super) clip: Option<(OxideAnimClip, f32)>,
}

impl HostedCombatView {
    pub(super) fn motion(&self, player: PlayerId, time: f32) -> ActionPose {
        let Some(&(kind, start)) = self.actions.get(&player) else {
            return ActionPose::default();
        };
        let elapsed = time - start;
        match kind {
            CombatEffectKind::Swing if elapsed < 0.48 => ActionPose {
                strike: Some(elapsed / 0.48),
                clip: Some((OxideAnimClip::MeleeAttack, 0.48 - elapsed)),
                ..Default::default()
            },
            CombatEffectKind::Fire { weapon, .. } if elapsed < shot_pose(weapon).1 => {
                let (clip, duration) = shot_pose(weapon);
                ActionPose {
                    reach: 0.54 + (PI * elapsed / duration).sin() * 0.25,
                    clip: Some((clip, duration - elapsed)),
                    ..Default::default()
                }
            }
            CombatEffectKind::PlayerHit {
                defense: Defense::Hit,
                ..
            } if elapsed < 0.40 => ActionPose {
                hurt: Some(elapsed / 0.40),
                clip: Some((OxideAnimClip::HitReact, 0.40 - elapsed)),
                ..Default::default()
            },
            CombatEffectKind::PlayerDown => ActionPose {
                fall: Some((elapsed / 1.24).min(1.0)),
                ..Default::default()
            },
            _ => ActionPose::default(),
        }
    }
}

fn shot_pose(weapon: OxideWeaponKind) -> (OxideAnimClip, f32) {
    match weapon {
        OxideWeaponKind::Pistol => (OxideAnimClip::PistolAim, 0.24),
        OxideWeaponKind::Rifle => (OxideAnimClip::RifleAim, 0.20),
        OxideWeaponKind::Shotgun => (OxideAnimClip::ShotgunAim, 0.48),
        OxideWeaponKind::Bow => (OxideAnimClip::BowDraw, 0.35),
    }
}

impl OxideSim {
    pub(super) fn step_hosted_weapon_input(
        &mut self,
        dt: f32,
        input: &mut InputState,
        blocked: bool,
        collider: &OxideCollisionWorld,
    ) {
        if self.hosted_combat.defeated {
            input.swing_just = false;
            input.reload_just = false;
            return;
        }
        let weapon = self.active_ranged_weapon();
        let locked = self
            .combat
            .locked_target_id()
            .and_then(|id| {
                self.creatures
                    .iter()
                    .find(|enemy| enemy.id == id && enemy.hp > 0.0)
            })
            .map(|enemy| (enemy.id, enemy.pos));
        let muzzle = self.muzzle_origin();
        let (yaw, pitch) = if let Some((_, target)) = locked {
            let direction = (target + Vec3::Y * 1.13 - muzzle).normalize_or(Vec3::NEG_Z);
            ((-direction.x).atan2(-direction.z), direction.y.asin())
        } else {
            (self.cam_yaw, self.cam_pitch)
        };
        let trigger = weapon.is_some() && !blocked && (input.trigger_held || input.swing_just);
        let hunting_blade = matches!(
            self.active_slot(),
            ActiveHotbarSlot::Tool(HotbarTool::HuntingBlade)
        ) && self.item_count(super::systems::HUNTING_BLADE_ROW) > 0;
        let guard = !blocked && input.guard_held;
        let reload = weapon.is_some() && !blocked && input.reload_just;
        let local_swing = !blocked
            && input.swing_just
            && self.swing_timer <= 0.0
            && self.dodge_timer <= 0.12
            && weapon.is_none();
        if guard && weapon.is_none() {
            self.combat.begin_block();
        } else {
            self.combat.end_block();
        }
        if let SurvivalPeer::Remote(client) = &mut self.survival {
            let _ = client.set_combat_input(network::CombatInput {
                weapon,
                hunting_blade,
                trigger,
                guard,
                reload,
                aim_yaw: yaw,
                aim_pitch: pitch,
            });
        }
        if weapon.is_some() {
            let aim = self.aim_direction();
            // Predict handling and camera response. Hits, ammunition and shot effects
            // shown to either client come from the host.
            let _ = self.arsenal.step(
                dt,
                WeaponInput {
                    trigger_held: trigger,
                    trigger_just_pressed: !blocked && input.swing_just,
                    ads_held: guard,
                    reload_just_pressed: reload,
                    select_weapon: weapon,
                },
                muzzle,
                aim,
            );
            self.arsenal.clear_projectiles();
        } else if local_swing && let ActiveHotbarSlot::Tool(tool) = self.active_slot() {
            if tool == HotbarTool::HealingTonic {
                self.use_hotbar_consumable();
            } else {
                self.player_yaw = yaw;
                let target = locked.map(|(id, _)| id).or_else(|| {
                    self.find_melee_warp_target()
                        .map(|(index, _)| self.creatures[index].id)
                });
                if let SurvivalPeer::Remote(client) = &mut self.survival {
                    let _ = client.combat(CombatIntent::Melee {
                        tool,
                        aim_yaw: yaw,
                        target,
                    });
                }
                self.swing_timer = 0.38;
                self.trigger_hero_action(OxideAnimClip::MeleeAttack, 0.48);
                if target.is_some() {
                    self.begin_melee_motion_warp(collider);
                } else if let Some((index, _)) = self.nearest_interactable() {
                    self.perform_interact(index);
                }
            }
        }
        input.swing_just = false;
        input.reload_just = false;
    }

    pub(super) fn refresh_hosted_combat(&mut self, own_id: Option<PlayerId>) {
        let SurvivalPeer::Remote(client) = &mut self.survival else {
            return;
        };
        let respawn = client.take_respawn();
        let snapshot = client.combat_snapshot().cloned();
        let Some(snapshot) = snapshot else {
            if let Some(spawn) = respawn {
                self.apply_hosted_respawn(spawn);
            }
            return;
        };
        self.creatures = snapshot.creatures;
        self.hosted_combat.weapon = snapshot.weapon;
        self.hosted_combat.defeated = snapshot.defeated;
        self.combat.player_statuses = snapshot.statuses;
        if let Some(spawn) = respawn {
            self.apply_hosted_respawn(spawn);
        }
        let Some(last) = self.hosted_combat.last_effect else {
            self.hosted_combat.last_effect =
                Some(snapshot.effects.last().map_or(0, |ev| ev.sequence));
            return;
        };
        for event in snapshot.effects.into_iter().filter(|ev| ev.sequence > last) {
            self.hosted_combat.last_effect = Some(event.sequence);
            self.present_combat_effect(event, own_id);
        }
    }

    fn present_combat_effect(&mut self, event: CombatEffect, own_id: Option<PlayerId>) {
        let local = event.player == own_id && own_id.is_some();
        let nearby = self.player_pos.distance_squared(event.position) < 65.0 * 65.0;
        let creature = event
            .creature
            .and_then(|id| self.creatures.iter().find(|enemy| enemy.id == id));
        let name = creature.map_or("enemy", |enemy| enemy.archetype.label());
        let pos = event.position;
        if let Some(player) = event.player {
            match event.kind {
                CombatEffectKind::Swing
                | CombatEffectKind::Fire { .. }
                | CombatEffectKind::PlayerDown
                | CombatEffectKind::PlayerHit {
                    defense: Defense::Hit,
                    ..
                } => {
                    self.hosted_combat
                        .actions
                        .insert(player, (event.kind, self.time_s));
                }
                CombatEffectKind::Respawn => {
                    self.hosted_combat.actions.remove(&player);
                }
                _ => {}
            }
        }
        match event.kind {
            CombatEffectKind::Swing if nearby => {
                self.play_audio_spatial(audio::OxideAudioEvent::MeleeSwing, pos, 32.0);
            }
            CombatEffectKind::Fire { weapon, direction } if nearby => {
                let sound = if weapon == OxideWeaponKind::Bow {
                    audio::OxideAudioEvent::BowRelease
                } else {
                    audio::OxideAudioEvent::WeaponFire(weapon)
                };
                self.play_audio_spatial(sound, pos, 62.0);
                self.vfx_sys
                    .emit_burst(vfx::OxideVfxKind::WeaponTracer, pos, direction, 6);
                self.vfx_sys.spawn_particle(vfx::OxideParticle {
                    kind: vfx::OxideVfxKind::WeaponTracer,
                    pos: pos + direction * 0.35,
                    vel: direction * 28.0,
                    color_start: [3.4, 2.3, 1.0],
                    color_end: [2.4, 1.3, 0.45],
                    alpha: 0.98,
                    size_m: 0.11,
                    growth_rate: -0.15,
                    age_s: 0.0,
                    max_age_s: 0.18,
                    roll_rad: 0.0,
                    spin_rad_s: 0.0,
                    seed: event.sequence as u16,
                });
                if local {
                    let (clip, seconds) = shot_pose(weapon);
                    self.trigger_hero_action(clip, seconds);
                }
            }
            CombatEffectKind::Hit { critical, .. } if nearby => {
                self.vfx_sys.emit_burst(
                    vfx::OxideVfxKind::HitSpark,
                    pos,
                    Vec3::Y,
                    if critical { 16 } else { 9 },
                );
                self.play_audio_spatial(audio::OxideAudioEvent::HitImpact, pos, 38.0);
            }
            CombatEffectKind::CreatureWindup if nearby => {
                if let Some(enemy) = creature {
                    self.play_audio_spatial(
                        audio::OxideAudioEvent::CreatureCall(enemy.archetype.audio_archetype()),
                        enemy.pos,
                        45.0,
                    );
                }
            }
            CombatEffectKind::CreatureDown if nearby => {
                self.set_toast(format!("{name} defeated"));
            }
            CombatEffectKind::PlayerHit { defense, damage } if nearby => {
                match defense {
                    Defense::Parried => {
                        self.vfx_sys
                            .emit_burst(vfx::OxideVfxKind::HitSpark, pos, Vec3::Y, 18);
                        self.play_audio_spatial(audio::OxideAudioEvent::Parry, pos, 35.0);
                    }
                    Defense::Blocked | Defense::Hit => {
                        self.vfx_sys
                            .emit_burst(vfx::OxideVfxKind::HitSpark, pos, Vec3::Y, 8);
                        self.play_audio_spatial(audio::OxideAudioEvent::HitImpact, pos, 35.0);
                    }
                    Defense::Dodged => {}
                }
                if local {
                    if defense == Defense::Hit {
                        self.trigger_hero_action(OxideAnimClip::HitReact, 0.40);
                    }
                    self.set_toast(match defense {
                        Defense::Parried => format!("Parried {name}"),
                        Defense::Blocked => format!("Blocked {name} · {damage:.0} damage"),
                        Defense::Hit => format!("Hit by {name} · {damage:.0} damage"),
                        Defense::Dodged => format!("Dodged {name}"),
                    });
                }
            }
            CombatEffectKind::PlayerDown if local => {
                self.player_vel = Vec3::ZERO;
                self.active_motion_warp = None;
                self.close_fishing();
            }
            _ => {}
        }
    }

    pub(super) fn apply_hosted_resume(&mut self, pose: network::TravelerPose) {
        self.reset_hosted_pose(Vec3::from_array(pose.position));
        self.cam_yaw = pose.yaw;
        self.player_yaw = pose.yaw;
        self.set_toast("Rejoined at your saved position");
    }

    fn apply_hosted_respawn(&mut self, pos: Vec3) {
        self.reset_hosted_pose(pos);
        self.hosted_combat.defeated = false;
        self.set_toast("Returned to Timber Camp");
    }

    fn reset_hosted_pose(&mut self, pos: Vec3) {
        self.player_pos = pos;
        self.avatar.reset_pose(pos, self.player_yaw);
        self.player_vel = Vec3::ZERO;
        self.active_motion_warp = None;
        self.grounded = true;
        self.swimming = false;
        self.dodge_timer = 0.0;
        self.swing_timer = 0.0;
        self.hero_action_clip = None;
    }

    pub(super) fn request_hosted_respawn(&mut self) {
        if let SurvivalPeer::Remote(client) = &mut self.survival
            && let Err(message) = client.combat(CombatIntent::Respawn)
        {
            self.set_toast(message);
        }
    }
}
