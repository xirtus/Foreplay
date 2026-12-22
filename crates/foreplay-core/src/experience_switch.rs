// SPDX-License-Identifier: MPL-2.0
//! Round-scoped player bindings over the existing experience manager.
//! The host owns asynchronous loading. Only the control projection (bindings,
//! grants, overlays, widget registrations and camera modes) lives here. Main
//! world entities, input preferences and devices are never torn down on switch.
//! See docs/ports/lyra-starter-game/framework.md for the source comparison.

use crate::{ForeplayNodeMeta, experience::*};
use bevy_ecs::prelude::{Entity, World};
use std::{
    collections::{BTreeMap, BTreeSet},
    num::NonZeroU8,
};

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum Asset {
    Pawn(String),
    Feature(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Load {
    pub generation: u64,
    pub asset: Asset,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Progress {
    Stale,
    Waiting,
    Ready,
    Failed,
}

/// A host operation still needs the outgoing projection. Complete each token
/// once via [ExperienceSwitch::finish_teardown] before publication.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[must_use]
pub struct TeardownLease {
    generation: u64,
    serial: u64,
}

/// Valid until leave, successful replacement or deactivation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Binding {
    pub player: u64,
    generation: u64,
    seat: u64,
}

/// One camera claim per activation. Only the latest claim can restore the
/// underlying view, even for two overlapping uses of the same ability.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[must_use]
pub struct CameraClaim {
    binding: Binding,
    serial: u64,
}

#[derive(Debug)]
pub struct ControlFrame {
    pub team: u8,
    pub routed: Vec<RoutedInputDispatch>,
    pub activate: Vec<String>,
    pub release: Vec<String>,
    pub camera: CameraModeView,
}

#[derive(Debug)]
struct Pending {
    generation: u64,
    name: String,
    pawn: PawnData,
    waiting: BTreeSet<Asset>,
}

#[derive(Debug)]
struct Controller {
    entity: Entity,
    spawn: Vec<String>,
    abilities: Vec<AbilityGrantSpec>,
    last_view: Option<CameraModeView>,
    blend_from: Option<(CameraModeView, f32)>,
    focus: Option<(CameraClaim, CameraModeSpec)>,
}

#[derive(Debug)]
struct Round {
    generation: u64,
    manager: ExperienceManager,
    world: World,
    receipt: ExperienceActivationReceipt,
    pawn: PawnData,
    players: BTreeMap<u64, Controller>,
    leases: BTreeSet<u64>,
}

fn invalid(reason: &str) -> ExperienceError {
    ExperienceError::InvalidConfiguration {
        context: "ExperienceSwitch".into(),
        reason: reason.into(),
    }
}

impl Round {
    fn attach(
        &mut self,
        player: u64,
        aliases: Option<&InputTagConfig>,
        previous: Option<CameraModeView>,
    ) -> Result<(), ExperienceError> {
        let mut input = InputTagRouter::new(self.pawn.input_config.clone());
        if let Some(aliases) = aliases {
            // Feature action handles start at one. Zero belongs only to this seat.
            input.add_overlay(0, aliases.clone());
        }
        let mut camera = CameraModeStack::new();
        camera.push_mode(self.pawn.default_camera_mode.clone().unwrap_or_default());
        let entity = self
            .world
            .spawn((
                ForeplayNodeMeta {
                    ir_id: player,
                    name: format!("Player {player}"),
                    godot_class: self.pawn.pawn_class.clone(),
                },
                camera,
                input,
                GrantedAbilitySetRegistry::default(),
            ))
            .id();
        // Active actions address the pawn class, including controllers joining mid-load.
        let result = self
            .manager
            .apply_active_experiences_to_entity(entity, &mut self.world)
            .and_then(|_| self.controller(entity));
        match result {
            Ok(mut c) => {
                c.last_view = previous;
                c.blend_from = previous.map(|v| (v, 0.));
                self.players.insert(player, c);
                Ok(())
            }
            Err(e) => {
                self.world.despawn(entity);
                Err(e)
            }
        }
    }

    fn controller(&self, entity: Entity) -> Result<Controller, ExperienceError> {
        let mut ids = BTreeSet::new();
        let mut spawn = Vec::new();
        let mut abilities = Vec::new();
        let grants = self
            .world
            .get::<GrantedAbilitySetRegistry>(entity)
            .expect("controller grant registry");
        for spec in self
            .pawn
            .ability_sets
            .iter()
            .chain(grants.sets.values())
            .flat_map(|set| &set.abilities)
        {
            if spec.ability_id.trim().is_empty() || spec.level == 0 || !ids.insert(&spec.ability_id)
            {
                return Err(invalid("ambiguous or invalid ability grant"));
            }
            if spec.activation_policy == AbilityActivationPolicy::OnSpawn {
                spawn.push(spec.ability_id.clone());
            } else {
                abilities.push(spec.clone());
            }
        }
        Ok(Controller {
            entity,
            spawn,
            abilities,
            last_view: None,
            blend_from: None,
            focus: None,
        })
    }
}

#[derive(Debug)]
struct Seat {
    number: u64,
    team: u8,
    aliases: Option<InputTagConfig>,
    // Digital action name -> generation at first press. A held key is
    // disarmed through any number of changes until its matching release.
    down: BTreeMap<String, u64>,
}

/// A single owner for one lobby, its stable team roster and the currently
/// playable projection. Controllers resolve player IDs afresh after every cut.
#[derive(Debug)]
pub struct ExperienceSwitch {
    registry: GameFeatureRegistry,
    teams: NonZeroU8,
    seats: BTreeMap<u64, Seat>,
    serial: u64,
    pending: Option<Pending>,
    active: Option<Round>,
}

impl ExperienceSwitch {
    pub fn new(registry: GameFeatureRegistry, teams: NonZeroU8) -> Self {
        Self {
            registry,
            teams,
            seats: BTreeMap::new(),
            serial: 0,
            pending: None,
            active: None,
        }
    }

    fn serial(&mut self) -> Result<u64, ExperienceError> {
        self.serial = self
            .serial
            .checked_add(1)
            .ok_or_else(|| invalid("generation exhausted"))?;
        Ok(self.serial)
    }

    /// Mirrors the active-player count and tie break in ULyraTeamCreationComponent
    /// (Source/LyraGame/Teams/LyraTeamCreationComponent.cpp). Spectators have no seat.
    /// Rejoining an existing seat is idempotent. Ties go to the lowest team index.
    pub fn join(&mut self, player: u64) -> Result<u8, ExperienceError> {
        self.join_with_aliases(player, None)
    }

    /// Optional additional local input mappings remain scoped to one seat
    /// across experience changes. Calling join again preserves those preferences.
    pub fn join_with_aliases(
        &mut self,
        player: u64,
        aliases: Option<InputTagConfig>,
    ) -> Result<u8, ExperienceError> {
        if let Some(existing) = self.seats.get(&player) {
            return Ok(existing.team);
        }
        if let Some(config) = &aliases {
            config.validate()?;
        }
        let mut counts = [0usize; 256];
        for s in self.seats.values() {
            counts[s.team as usize] += 1;
        }
        let team = (0..self.teams.get())
            .min_by_key(|&t| counts[t as usize])
            .expect("nonzero teams");
        let seat = self.serial()?;
        if let Some(round) = &mut self.active {
            round.attach(player, aliases.as_ref(), None)?;
        }
        self.seats.insert(
            player,
            Seat {
                number: seat,
                team,
                aliases,
                down: BTreeMap::new(),
            },
        );
        Ok(team)
    }

    pub fn leave(&mut self, player: u64) -> bool {
        if let Some(round) = &mut self.active
            && let Some(c) = round.players.remove(&player)
        {
            round.world.despawn(c.entity);
        }
        self.seats.remove(&player).is_some()
    }

    /// Validate before superseding a pending request. Features are returned
    /// dependency-first. Hosts may finish the individual loads in any order.
    pub fn begin(&mut self, name: &str) -> Result<Vec<Load>, ExperienceError> {
        let manager = ExperienceManager::new(self.registry.clone());
        let (exp, features, _) = manager.validate_experience(name)?;
        let pawn = exp
            .default_pawn_data
            .ok_or_else(|| invalid("expected pawn data"))?;
        if pawn.id.trim().is_empty() || pawn.pawn_class.trim().is_empty() {
            return Err(invalid("missing pawn identity or class"));
        }
        if let Some(input) = &pawn.input_config {
            input.validate()?;
        }
        let generation = self.serial()?;
        let jobs: Vec<_> = features
            .into_iter()
            .map(Asset::Feature)
            .chain([Asset::Pawn(pawn.id.clone())])
            .map(|asset| Load { generation, asset })
            .collect();
        self.pending = Some(Pending {
            generation,
            name: name.into(),
            pawn,
            waiting: jobs.iter().map(|job| job.asset.clone()).collect(),
        });
        Ok(jobs)
    }

    pub fn complete(&mut self, load: &Load, success: bool) -> Progress {
        let Some(p) = &mut self.pending else {
            return Progress::Stale;
        };
        if p.generation != load.generation || !p.waiting.remove(&load.asset) {
            return Progress::Stale;
        }
        if !success {
            self.pending = None;
            Progress::Failed
        } else if p.waiting.is_empty() {
            Progress::Ready
        } else {
            Progress::Waiting
        }
    }

    /// Mirrors the asynchronous observer barrier in UE_5.9
    /// GameFeatures/Private/GameFeaturePluginStateMachine.cpp (Deactivating).
    pub fn defer_teardown(&mut self) -> Result<TeardownLease, ExperienceError> {
        let serial = self.serial()?;
        let r = self
            .active
            .as_mut()
            .ok_or_else(|| invalid("no live round"))?;
        r.leases.insert(serial);
        Ok(TeardownLease {
            generation: r.generation,
            serial,
        })
    }

    pub fn finish_teardown(&mut self, lease: TeardownLease) -> bool {
        self.active
            .as_mut()
            .is_some_and(|r| r.generation == lease.generation && r.leases.remove(&lease.serial))
    }

    pub fn teardown_pending(&self) -> bool {
        self.active.as_ref().is_some_and(|r| !r.leases.is_empty())
    }

    /// Construct every controller in isolation before unbinding a live player.
    /// A partial candidate is dropped on error. Stale or early commits do nothing.
    pub fn commit(&mut self, generation: u64) -> Result<bool, ExperienceError> {
        if self.teardown_pending()
            || !self
                .pending
                .as_ref()
                .is_some_and(|p| p.generation == generation && p.waiting.is_empty())
        {
            return Ok(false);
        }
        let p = self.pending.take().expect("ready request");
        let mut manager = ExperienceManager::new(self.registry.clone());
        let mut world = World::new();
        let receipt = manager.activate_experience(&p.name, &mut world)?;
        let mut candidate = Round {
            generation,
            manager,
            world,
            receipt,
            pawn: p.pawn,
            players: BTreeMap::new(),
            leases: BTreeSet::new(),
        };
        if self.seats.is_empty() {
            // Exercise the actual class filters and grant overlays before
            // publishing a round that would reject every future join.
            candidate.attach(0, None, None)?;
            let probe = candidate.players.remove(&0).expect("preflight controller");
            candidate.world.despawn(probe.entity);
        }
        for (&player, seat) in &self.seats {
            let previous = self
                .active
                .as_ref()
                .and_then(|r| r.players.get(&player))
                .and_then(|p| p.last_view);
            candidate.attach(player, seat.aliases.as_ref(), previous)?;
        }
        self.retire()?;
        self.active = Some(candidate);
        Ok(true)
    }

    fn retire(&mut self) -> Result<(), ExperienceError> {
        if let Some(round) = &mut self.active {
            round
                .manager
                .deactivate_experience(&round.receipt, &mut round.world)?;
        }
        self.active = None;
        Ok(())
    }

    /// Cancel outstanding loads and release this round's feature actions.
    /// Seats and team assignments survive for the next round.
    pub fn deactivate(&mut self) -> Result<(), ExperienceError> {
        if self.teardown_pending() {
            return Err(invalid("observer work still pending"));
        }
        self.retire()?;
        self.pending = None;
        Ok(())
    }

    pub fn current(&self) -> Option<&ExperienceActivationReceipt> {
        self.active.as_ref().map(|r| &r.receipt)
    }

    pub fn binding(&self, player: u64) -> Option<Binding> {
        let round = self.active.as_ref()?;
        let seat = self.seats.get(&player)?.number;
        Some(Binding {
            player,
            generation: round.generation,
            seat,
        })
    }

    /// Mirrors ULyraHeroComponent::SetAbilityCameraMode
    /// (Source/LyraGame/Character/LyraHeroComponent.cpp). Call only when the
    /// host has **accepted** an input ability. The base stack keeps advancing.
    pub fn focus_camera(
        &mut self,
        binding: Binding,
        ability: &str,
        mode: CameraModeSpec,
    ) -> Result<CameraClaim, ExperienceError> {
        if self.binding(binding.player) != Some(binding) {
            return Err(invalid("expired camera binding"));
        }
        if mode.id.trim().is_empty()
            || !mode.camera_type_tag.is_valid()
            || !mode.pivot_offset.is_finite()
            || !mode.fov_deg.is_finite()
            || !mode.arm_length.is_finite()
            || !mode.pitch_min_deg.is_finite()
            || !mode.pitch_max_deg.is_finite()
            || mode.pitch_min_deg > mode.pitch_max_deg
            || !mode.blend_time.is_finite()
            || mode.blend_time < 0.
        {
            return Err(invalid("invalid camera mode"));
        }
        let serial = self.serial()?;
        let c = self
            .active
            .as_mut()
            .and_then(|r| r.players.get_mut(&binding.player))
            .ok_or_else(|| invalid("controller unavailable"))?;
        if !c.abilities.iter().any(|spec| spec.ability_id == ability) {
            return Err(invalid("ungranted input ability"));
        }
        let claim = CameraClaim { binding, serial };
        c.focus = Some((claim, mode));
        c.blend_from = c.last_view.map(|v| (v, 0.));
        Ok(claim)
    }

    /// Mirrors ULyraHeroComponent::ClearAbilityCameraMode
    /// (Source/LyraGame/Character/LyraHeroComponent.cpp).
    pub fn release_camera(&mut self, claim: CameraClaim) -> bool {
        let Some(c) = self
            .active
            .as_mut()
            .and_then(|r| r.players.get_mut(&claim.binding.player))
        else {
            return false;
        };
        if !c.focus.as_ref().is_some_and(|(owner, _)| *owner == claim) {
            return false;
        }
        c.focus = None;
        c.blend_from = c.last_view.map(|v| (v, 0.));
        true
    }

    /// Supply digital presses and releases once per tick. A Held event without
    /// a matching press is ignored, including on newly mapped keys after a cut.
    /// The returned ability IDs are
    /// activation requests for the host's executor; this layer spends no resources.
    pub fn frame(
        &mut self,
        key: Binding,
        actions: &[(&str, InputTriggerPhase)],
        blocked: bool,
        dt: f32,
    ) -> Option<ControlFrame> {
        if self.binding(key.player) != Some(key) || !dt.is_finite() || dt < 0. {
            return None;
        }
        let round = self.active.as_mut()?;
        let c = round.players.get_mut(&key.player)?;
        let mut router = round.world.get_mut::<InputTagRouter>(c.entity)?;
        router.ability_input_blocked = blocked;
        let mut routed = Vec::new();
        // EnhancedInputSubsystemInterface.cpp::RebuildControlMappings
        // informs this release barrier. The host supplies digital events only.
        let seat = self.seats.get_mut(&key.player)?;
        for &(action, phase) in actions {
            if action.is_empty() {
                continue;
            }
            let owner = if phase == InputTriggerPhase::Released {
                seat.down.remove(action)
            } else if let Some(&owner) = seat.down.get(action) {
                Some(owner)
            } else if phase == InputTriggerPhase::Held {
                continue;
            } else {
                // Only registered inputs enter the held set, keeping it bounded.
                if !router
                    .iter_configs()
                    .any(|cfg| !cfg.resolve_action(action).is_empty())
                {
                    continue;
                }
                seat.down.insert(action.to_string(), key.generation);
                Some(key.generation)
            };
            if owner != Some(key.generation) {
                continue;
            }
            routed.extend(router.dispatch_input_action(action, phase));
        }
        let (mut activate, release) = router.drain_ability_activations(&c.abilities);
        activate.append(&mut c.spawn);
        let mut camera = round
            .world
            .get_mut::<CameraModeStack>(c.entity)?
            .evaluate(dt);
        let focus = c.focus.as_ref().map(|(_, mode)| mode);
        if let Some(mode) = focus {
            camera = mode.to_view();
        }
        if let Some((previous, elapsed)) = c.blend_from {
            let duration = focus
                .or(round.pawn.default_camera_mode.as_ref())
                .map_or_else(
                    || CameraModeSpec::default().blend_time,
                    |spec| spec.blend_time,
                );
            let elapsed = elapsed + dt;
            if elapsed < duration && duration.is_finite() {
                let u = elapsed / duration;
                camera.blend(&previous, 1. - u * u * (3. - 2. * u));
                c.blend_from = Some((previous, elapsed));
            } else {
                c.blend_from = None;
            }
        }
        c.last_view = Some(camera);
        Some(ControlFrame {
            team: seat.team,
            routed,
            activate,
            release,
            camera,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use InputTriggerPhase::{Pressed, Released};

    fn fixture() -> ExperienceSwitch {
        let mut registry = GameFeatureRegistry::new();
        registry.register_plugin(GameFeaturePlugin::new("Navigation", "1"));
        let mut field = GameFeaturePlugin::new("Survey", "1");
        field.dependencies.push("Navigation".into());
        let grant = GameFeatureAction::GrantAbilitySet {
            target_class: "Explorer".into(),
            ability_set: AbilitySetSpec {
                id: "Fieldcraft".into(),
                abilities: vec![AbilityGrantSpec {
                    ability_id: "Glow".into(),
                    level: 1,
                    input_tag: Some("Input.Marker".into()),
                    activation_policy: AbilityActivationPolicy::WhileInputActive,
                }],
                ..Default::default()
            },
        };
        field.actions = vec![
            grant.clone(),
            GameFeatureAction::BindInputTagConfig {
                target_class: "Explorer".into(),
                input_config: InputTagConfig::new("Markers").with_ability("mark", "Input.Marker"),
            },
            GameFeatureAction::RegisterCameraMode {
                target_class: Some("Explorer".into()),
                mode: CameraModeSpec::top_down_arena_default(),
                push_immediately: true,
            },
        ];
        registry.register_plugin(field);
        let mut lobby = ExperienceDefinition::new("pier", "Pier");
        lobby.default_pawn_data = Some(PawnData {
            id: "Guide".into(),
            pawn_class: "Explorer".into(),
            input_config: Some(InputTagConfig::new("Movement").with_native("step", "Input.Step")),
            ability_sets: vec![AbilitySetSpec {
                id: "Arrival".into(),
                abilities: vec![AbilityGrantSpec {
                    ability_id: "Compass".into(),
                    level: 1,
                    input_tag: None,
                    activation_policy: AbilityActivationPolicy::OnSpawn,
                }],
                ..Default::default()
            }],
            ..Default::default()
        });
        registry.register_experience(lobby.clone());
        lobby.id = "hills".into();
        lobby.game_features_to_enable.push("Survey".into());
        registry.register_experience(lobby.clone());
        lobby.id = "invalid".into();
        lobby.actions.push(grant);
        registry.register_experience(lobby);
        ExperienceSwitch::new(registry, NonZeroU8::new(2).unwrap())
    }

    fn load(s: &mut ExperienceSwitch, name: &str) -> u64 {
        let jobs = s.begin(name).unwrap();
        let id = jobs[0].generation;
        assert!(!s.commit(id).unwrap());
        for j in jobs.iter().rev() {
            let status = s.complete(j, true);
            assert_eq!(
                status,
                if j == &jobs[0] {
                    Progress::Ready
                } else {
                    Progress::Waiting
                }
            );
            assert_eq!(s.complete(j, false), Progress::Stale);
        }
        id
    }

    #[test]
    fn late_camera_callbacks_cannot_steal_a_new_view() {
        let mut s = fixture();
        s.join(0).unwrap();
        let id = load(&mut s, "hills");
        assert!(s.commit(id).unwrap());
        let key = s.binding(0).unwrap();
        let base = s.frame(key, &[("mark", Pressed)], false, 1.).unwrap();
        assert_eq!(base.camera.fov_deg, 50.);
        let mode = |fov_deg| CameraModeSpec {
            fov_deg,
            ..Default::default()
        };
        assert!(s.focus_camera(key, "unknown", mode(85.)).is_err());
        let first = s.focus_camera(key, "Glow", mode(90.)).unwrap();
        let mid = s.frame(key, &[], false, 0.2).unwrap().camera;
        assert_eq!(mid.fov_deg, 70.);
        let second = s.focus_camera(key, "Glow", mode(65.)).unwrap();
        assert!(!s.release_camera(first));
        assert_eq!(s.frame(key, &[], false, 0.).unwrap().camera, mid);
        assert_eq!(s.frame(key, &[], false, 1.).unwrap().camera.fov_deg, 65.);
        assert!(s.release_camera(second));
        assert!(!s.release_camera(second));
        assert_eq!(s.frame(key, &[], false, 1.).unwrap().camera, base.camera);
        let last = s.focus_camera(key, "Glow", mode(80.)).unwrap();
        let id = load(&mut s, "hills");
        assert!(s.commit(id).unwrap());
        assert!(!s.release_camera(last));
        assert!(s.focus_camera(key, "Glow", mode(70.)).is_err());
    }

    #[test]
    fn empty_lobby_validates_grants_and_new_mappings_require_a_press() {
        let mut s = fixture();
        let id = load(&mut s, "pier");
        assert!(s.commit(id).unwrap());
        let bad = load(&mut s, "invalid");
        assert!(s.commit(bad).is_err());
        assert_eq!(s.current().unwrap().experience_id, "pier");
        s.join(0).unwrap();
        let key = s.binding(0).unwrap();
        assert!(
            s.frame(key, &[("mark", Pressed)], false, 0.)
                .unwrap()
                .routed
                .is_empty()
        );
        let id = load(&mut s, "hills");
        assert!(s.commit(id).unwrap());
        let key = s.binding(0).unwrap();
        let first = s
            .frame(key, &[("mark", InputTriggerPhase::Held)], false, 0.)
            .unwrap();
        assert_eq!(first.activate, ["Compass"]);
        assert!(first.routed.is_empty());
        let next = s
            .frame(key, &[("mark", Released), ("mark", Pressed)], false, 0.)
            .unwrap();
        assert_eq!(next.activate, ["Glow"]);
        assert!(next.release.is_empty());
    }

    #[test]
    fn local_aliases_survive_rollback_and_camera_blends_from_the_last_presented_view() {
        let mut s = fixture();
        let aliases = InputTagConfig::new("Personal").with_native("paddle", "Input.Step");
        s.join_with_aliases(11, Some(aliases)).unwrap();
        s.join(12).unwrap();
        let id = load(&mut s, "hills");
        assert!(s.commit(id).unwrap());
        let key = s.binding(11).unwrap();
        let old = s.frame(key, &[("paddle", Pressed)], false, 1.).unwrap();
        assert_eq!(old.routed.len(), 1);
        let other = s
            .frame(s.binding(12).unwrap(), &[("paddle", Pressed)], false, 1.)
            .unwrap();
        assert!(other.routed.is_empty());
        let bad = load(&mut s, "invalid");
        assert!(s.commit(bad).is_err());
        assert_eq!(
            s.frame(key, &[("paddle", Pressed)], false, 0.)
                .unwrap()
                .routed,
            old.routed
        );
        s.frame(key, &[("paddle", Released)], false, 0.).unwrap();
        let next = load(&mut s, "pier");
        assert!(s.commit(next).unwrap());
        let key = s.binding(11).unwrap();
        let first = s.frame(key, &[("paddle", Pressed)], false, 0.).unwrap();
        assert_eq!(first.routed, old.routed);
        assert_eq!(first.camera, old.camera);
        let middle = s.frame(key, &[], false, 0.2).unwrap();
        assert!(middle.camera.fov_deg > 50. && middle.camera.fov_deg < 80.);
        assert_eq!(s.frame(key, &[], false, 0.3).unwrap().camera.fov_deg, 80.);
    }

    #[test]
    fn teardown_waits_for_all_observers_and_held_actions_need_release_after_cut() {
        let mut s = fixture();
        s.join(7).unwrap();
        let first = load(&mut s, "hills");
        assert!(s.commit(first).unwrap());
        let old = s.binding(7).unwrap();
        s.frame(old, &[("mark", Pressed)], false, 0.).unwrap();
        let a = s.defer_teardown().unwrap();
        let b = s.defer_teardown().unwrap();
        let next = load(&mut s, "hills");
        assert!(s.deactivate().is_err());
        assert!(!s.commit(next).unwrap());
        assert!(s.finish_teardown(b));
        assert!(!s.finish_teardown(b));
        assert!(!s.commit(next).unwrap());
        assert_eq!(s.frame(old, &[], false, 0.).unwrap().activate, ["Glow"]);
        assert!(s.finish_teardown(a));
        assert!(s.commit(next).unwrap());
        assert!(!s.finish_teardown(a));
        let new = s.binding(7).unwrap();
        let held = s
            .frame(new, &[("mark", InputTriggerPhase::Held)], false, 0.)
            .unwrap();
        assert_eq!(held.activate, ["Compass"]);
        assert!(held.routed.is_empty());
        assert!(
            s.frame(new, &[("mark", Released)], false, 0.)
                .unwrap()
                .release
                .is_empty()
        );
        assert_eq!(
            s.frame(new, &[("mark", Pressed)], false, 0.)
                .unwrap()
                .activate,
            ["Glow"]
        );
    }

    #[test]
    fn failed_superseded_and_invalid_rounds_preserve_live_bindings() {
        let mut s = fixture();
        s.join(4).unwrap();
        let generation = load(&mut s, "hills");
        assert!(s.commit(generation).unwrap());
        let key = s.binding(4).unwrap();
        let start = s.frame(key, &[("mark", Pressed)], false, 0.).unwrap();
        assert_eq!(start.activate, ["Glow", "Compass"]);
        let stale = s.begin("hills").unwrap();
        assert_eq!(stale[0].asset, Asset::Feature("Navigation".into()));
        let fresh = s.begin("hills").unwrap();
        assert_eq!(s.complete(&stale[0], true), Progress::Stale);
        assert_eq!(s.complete(&fresh[2], false), Progress::Failed);
        assert_eq!(s.complete(&fresh[0], true), Progress::Stale);
        assert!(!s.commit(stale[0].generation).unwrap());
        let bad = load(&mut s, "invalid");
        assert!(s.commit(bad).is_err());
        assert_eq!(s.current().unwrap().experience_id, "hills");
        assert_eq!(s.binding(4), Some(key));
        let held = s.frame(key, &[], false, 1.).unwrap();
        assert_eq!(held.activate, ["Glow"]);
        assert_eq!(held.camera.fov_deg, 50.);
        let released = s.frame(key, &[("mark", Released)], false, 0.).unwrap();
        assert_eq!(released.release, ["Glow"]);
    }

    #[test]
    fn feature_overlays_leave_together_and_late_players_get_new_handles() {
        let mut s = fixture();
        assert_eq!(s.join(9), Ok(0));
        let id = load(&mut s, "hills");
        assert_eq!(s.join(8), Ok(1));
        assert!(s.commit(id).unwrap());
        assert_eq!(s.join(10), Ok(0));
        assert_eq!(s.join(10), Ok(0));
        let former = s.binding(10).unwrap();
        let first = s.frame(former, &[("mark", Pressed)], false, 1.).unwrap();
        assert!(first.activate.iter().any(|a| a == "Glow"));
        assert!(s.leave(10));
        assert_eq!(s.join(10), Ok(0));
        let key = s.binding(10).unwrap();
        assert_ne!(key, former);
        assert!(s.frame(former, &[], false, 1.).is_none());
        assert_eq!(s.frame(key, &[], false, 0.).unwrap().activate, ["Compass"]);
        assert!(
            s.frame(key, &[("mark", Pressed)], true, 0.)
                .unwrap()
                .activate
                .is_empty()
        );
        assert!(s.frame(key, &[], false, 0.).unwrap().activate.is_empty());
        let new = load(&mut s, "pier");
        assert!(s.commit(new).unwrap());
        assert!(s.frame(key, &[], false, 1.).is_none());
        let key = s.binding(10).unwrap();
        let base = s
            .frame(key, &[("mark", Pressed), ("step", Pressed)], false, 1.)
            .unwrap();
        assert_eq!(base.team, 0);
        assert_eq!(base.camera.fov_deg, 80.);
        assert_eq!(base.routed.len(), 1);
        assert_eq!(base.routed[0].source_action, "step");
        assert_eq!(base.activate, ["Compass"]);
        let late = s.begin("hills").unwrap();
        s.deactivate().unwrap();
        assert_eq!(s.complete(&late[0], true), Progress::Stale);
        assert!(s.binding(10).is_none() && s.current().is_none());
        s.deactivate().unwrap();
        let next = load(&mut s, "pier");
        assert!(s.commit(next).unwrap());
        assert_eq!(
            s.frame(s.binding(8).unwrap(), &[], false, 0.).unwrap().team,
            1
        );
    }
}
