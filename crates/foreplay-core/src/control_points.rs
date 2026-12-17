// SPDX-License-Identifier: MPL-2.0
//! A cooperative control-point ruleset built on the existing ExperienceSwitch.
//!
//! Mirrors the roles of GetTeamScoreCP (B_ControlPointScoring.uasset),
//! UpdateTimeline (B_ControlPointVolume.uasset), ULyraHeroComponent::DetermineCameraMode
//! (LyraHeroComponent.cpp) and penetration probes (LyraCameraMode_ThirdPerson.cpp).
//! See docs/ports/lyra-starter-game/objectives.md for scope and independent choices.
//! The host supplies player input, physics queries and occupancy at 60 Hz.

use crate::experience::{
    AbilityActivationPolicy, AbilityGrantSpec, AbilitySetSpec, CameraModeSpec,
    ExperienceDefinition, GameFeaturePlugin, GameFeatureRegistry, InputTagConfig,
    InputTriggerPhase, PawnData,
};
use crate::experience_switch::{Binding, CameraClaim, ControlFrame, ExperienceSwitch};
use bevy_math::Vec3;
use std::num::NonZeroU8;

pub const EXPERIENCE: &str = "CooperativeRelay";
pub const HZ: u16 = 60;
const CONTROLS: [(&str, &str); 7] = [
    ("move", "Input.Move"),
    ("mouse", "Input.Look.Mouse"),
    ("stick", "Input.Look.Stick"),
    ("crouch", "Input.Crouch"),
    ("run", "Input.AutoRun"),
    ("jump", "Input.Jump"),
    ("dash", "Input.Dash"),
];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Probe {
    pub pitch_deg: f32,
    pub yaw_deg: f32,
    pub radius_m: f32,
    pub world_weight: f32,
    pub pawn_weight: f32,
    pub skip_frames: u16,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Rules {
    pub capture_ticks: u16,
    pub score_ticks: u16,
    pub award: u16,
    pub small_limit: u16,
    pub targets: [u16; 2],
    pub root_ticks: u16,
    pub ability_ticks: u16,
    pub cooldown_ticks: u16,
    pub dash_speed: f32,
    pub levels: [u8; 2],
    pub probes: Vec<Probe>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Profile(Rules);

impl Profile {
    pub fn new(r: Rules) -> Result<Self, &'static str> {
        if r.capture_ticks == 0 || r.score_ticks == 0 || r.award == 0 || r.targets.contains(&0) {
            return Err("invalid capture or score rules");
        }
        if r.root_ticks == 0
            || r.root_ticks > r.ability_ticks
            || r.cooldown_ticks < r.ability_ticks
            || r.levels.contains(&0)
            || !(0.01..=100.0).contains(&r.dash_speed)
        {
            return Err("invalid movement rules");
        }
        if !(1..=32).contains(&r.probes.len())
            || r.probes[0].skip_frames != 0
            || r.probes[0].pitch_deg != 0.
            || r.probes[0].yaw_deg != 0.
            || r.probes.iter().any(|p| {
                !(-90.0..=90.0).contains(&p.pitch_deg)
                    || !(-180.0..=180.0).contains(&p.yaw_deg)
                    || !(0.0..=5.0).contains(&p.radius_m)
                    || !(0.0..=1.0).contains(&p.world_weight)
                    || !(0.0..=1.0).contains(&p.pawn_weight)
            })
        {
            return Err("invalid camera probes");
        }
        Ok(Self(r))
    }
    pub fn rules(&self) -> &Rules {
        &self.0
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self, &'static str> {
        if data.len() < 35 || &data[..8] != b"FPOBJ001" || data[8] != 2 || data[9] != 127 {
            return Err("unsupported objective profile or controls");
        }
        if data.len() != 35 + 22 * usize::from(data[12]) {
            return Err("probe count or length");
        }
        let u = |p: &[u8], i| u16::from_le_bytes([p[i], p[i + 1]]);
        let f = |p: &[u8], i| f32::from_le_bytes([p[i], p[i + 1], p[i + 2], p[i + 3]]);
        let probes = data[35..]
            .chunks_exact(22)
            .map(|p| Probe {
                pitch_deg: f(p, 0),
                yaw_deg: f(p, 4),
                radius_m: f(p, 8),
                world_weight: f(p, 12),
                pawn_weight: f(p, 16),
                skip_frames: u(p, 20),
            })
            .collect();
        Self::new(Rules {
            capture_ticks: u(data, 13),
            score_ticks: u(data, 15),
            award: u(data, 17),
            small_limit: u(data, 19),
            targets: [u(data, 21), u(data, 23)],
            root_ticks: u(data, 25),
            ability_ticks: u(data, 27),
            cooldown_ticks: u(data, 29),
            dash_speed: f(data, 31),
            levels: [data[10], data[11]],
            probes,
        })
    }

    /// Activate through join / begin(EXPERIENCE) / complete / commit.
    pub fn experience(&self) -> ExperienceSwitch {
        let mut registry = GameFeatureRegistry::new();
        registry.register_plugin(GameFeaturePlugin::new("Relay", "1"));
        let mut mode = ExperienceDefinition::new(EXPERIENCE, "Relay");
        mode.game_features_to_enable.push("Relay".into());
        let mut input = InputTagConfig::new("Runner");
        let mut movement = AbilitySetSpec {
            id: "Movement".into(),
            ..Default::default()
        };
        for (i, (name, tag)) in CONTROLS.into_iter().enumerate() {
            if i < 5 {
                input = input.with_native(name, tag);
            } else {
                input = input.with_ability(name, tag);
                movement.abilities.push(AbilityGrantSpec {
                    ability_id: name.into(),
                    input_tag: Some(tag.into()),
                    level: self.0.levels[i - 5].into(),
                    activation_policy: AbilityActivationPolicy::OnInputTriggered,
                });
            }
        }
        mode.default_pawn_data = Some(PawnData {
            id: "Runner".into(),
            pawn_class: "Runner".into(),
            ability_sets: vec![movement],
            input_config: Some(input),
            default_camera_mode: Some(CameraModeSpec::third_person_default()),
            ..Default::default()
        });
        registry.register_experience(mode);
        ExperienceSwitch::new(registry, NonZeroU8::new(2).unwrap())
    }

    pub fn round(&self, n_points: usize, players: usize) -> Result<Round, &'static str> {
        if !(1..=1024).contains(&n_points) || players == 0 {
            return Err("round size");
        }
        Ok(Round {
            points: vec![Point::default(); n_points],
            scores: [0; 2],
            target: self.0.targets[usize::from(players > usize::from(self.0.small_limit))],
            until_score: self.0.score_ticks,
            rules: self.0.clone(),
            result: Outcome::Running,
        })
    }

    pub fn mobility(&self, binding: Binding) -> Mobility {
        Mobility {
            binding,
            claim: None,
            heading: Vec3::ZERO,
            remaining: 0,
            cooldown: 0,
            probes: vec![(0, 1.0); self.0.probes.len()],
            rules: self.0.clone(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Point {
    pub owner: Option<u8>,
    pub contender: Option<u8>,
    pub elapsed: u16,
    pub contested: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Running,
    Winner(u8),
    Draw,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Round {
    rules: Rules,
    points: Vec<Point>,
    scores: [u32; 2],
    target: u16,
    until_score: u16,
    result: Outcome,
}
impl Round {
    pub fn points(&self) -> &[Point] {
        &self.points
    }
    pub fn target(&self) -> u16 {
        self.target
    }
    pub fn scores(&self) -> [u32; 2] {
        self.scores
    }
    pub fn outcome(&self) -> Outcome {
        self.result
    }

    /// Occupancy per point and zero-based team. Team size does not accelerate
    /// capture. Contests pause capture and income. A vacant point retains its
    /// owner and discards unfinished progress. All points settle simultaneously.
    pub fn tick(&mut self, present: &[[bool; 2]]) -> Result<Outcome, &'static str> {
        if present.len() != self.points.len() {
            return Err("occupancy count");
        }
        if self.result != Outcome::Running {
            return Ok(self.result);
        }
        self.until_score -= 1;
        for (p, &[first, second]) in self.points.iter_mut().zip(present) {
            p.contested = first && second;
            if p.contested {
                continue;
            }
            let team = u8::from(second);
            if (!first && !second) || p.owner == Some(team) {
                p.contender = None;
                p.elapsed = 0;
            } else {
                if p.contender != Some(team) {
                    p.elapsed = 0;
                    p.contender = Some(team);
                }
                p.elapsed += 1;
                if p.elapsed == self.rules.capture_ticks {
                    p.owner = Some(team);
                    p.contender = None;
                    p.elapsed = 0;
                }
            }
            if self.until_score == 0
                && p.contender.is_none()
                && let Some(t) = p.owner
            {
                self.scores[t as usize] += u32::from(self.rules.award);
            }
        }
        if self.until_score == 0 {
            self.until_score = self.rules.score_ticks;
            let [a, b] = self.scores;
            if a.max(b) >= self.target.into() {
                self.result = if a == b {
                    Outcome::Draw
                } else {
                    Outcome::Winner(u8::from(b > a))
                };
            }
        }
        Ok(self.result)
    }
}

#[derive(Debug)]
pub struct Mobility {
    binding: Binding,
    rules: Rules,
    claim: Option<CameraClaim>,
    heading: Vec3,
    remaining: u16,
    cooldown: u16,
    probes: Vec<(u16, f32)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dash {
    Idle,
    Started,
    OnCooldown,
    MissingDirection,
}

#[derive(Debug)]
pub struct Motion {
    pub frame: ControlFrame,
    pub dash: Dash,
    /// Displacement requested in metres. Sweep through the host collision world.
    pub displacement: Vec3,
}

impl Mobility {
    pub fn cooldown(&self) -> u16 {
        self.cooldown
    }
    pub fn remaining(&self) -> u16 {
        self.remaining
    }

    /// Call before removing a runner while keeping the same binding alive.
    pub fn cancel(&mut self, game: &mut ExperienceSwitch) {
        if let Some(claim) = self.claim.take() {
            game.release_camera(claim);
        }
        self.remaining = 0;
    }

    /// Owns the single ExperienceSwitch::frame call for this binding each tick.
    /// The camera selected on acceptance affects the following frame.
    pub fn tick(
        &mut self,
        game: &mut ExperienceSwitch,
        actions: &[(&str, InputTriggerPhase)],
        blocked: bool,
        wish: Vec3,
    ) -> Result<Motion, &'static str> {
        if !wish.is_finite() {
            return Err("invalid movement");
        }
        if game.binding(self.binding.player) != Some(self.binding) {
            return Err("expired runner");
        }
        if self.remaining == 0 {
            self.cancel(game);
        }
        let frame = game
            .frame(self.binding, actions, blocked, 1. / f32::from(HZ))
            .ok_or("missing runner")?;
        let mut dash = Dash::Idle;
        if !blocked && frame.activate.iter().any(|a| a == "dash") {
            if self.cooldown > 0 {
                dash = Dash::OnCooldown;
            } else if let Some(dir) = Vec3::new(wish.x, 0., wish.z).try_normalize() {
                let mut camera = CameraModeSpec::third_person_default();
                camera.id = "Stride".into();
                camera.fov_deg += 8.;
                camera.blend_time = 0.08;
                self.claim = Some(
                    game.focus_camera(self.binding, "dash", camera)
                        .map_err(|_| "dash camera")?,
                );
                self.heading = dir;
                self.remaining = self.rules.ability_ticks;
                self.cooldown = self.rules.cooldown_ticks;
                dash = Dash::Started;
            } else {
                dash = Dash::MissingDirection;
            }
        }
        let travel = self.remaining > self.rules.ability_ticks - self.rules.root_ticks;
        self.remaining = self.remaining.saturating_sub(1);
        self.cooldown = self.cooldown.saturating_sub(1);
        Ok(Motion {
            frame,
            dash,
            displacement: if travel {
                self.heading * (self.rules.dash_speed / f32::from(HZ))
            } else {
                Vec3::ZERO
            },
        })
    }

    /// Pass observed clear fractions and whether the obstruction is a pawn.
    /// Center contact always constrains the arm, secondary probes anticipate
    /// obstacles via their class weights. Invalid distances fail closed.
    pub fn camera_fraction(&mut self, mut query: impl FnMut(Probe) -> Option<(f32, bool)>) -> f32 {
        let mut limit = 1f32;
        for (i, (&p, (skip, last))) in self.rules.probes.iter().zip(&mut self.probes).enumerate() {
            if *skip > 0 {
                *skip -= 1;
            } else if let Some((fraction, pawn)) = query(p) {
                let weight = if i == 0 {
                    1.
                } else if pawn {
                    p.pawn_weight
                } else {
                    p.world_weight
                };
                *last = if fraction.is_finite() {
                    1. - weight * (1. - fraction.clamp(0., 1.))
                } else {
                    0.
                };
            } else {
                *skip = p.skip_frames;
                *last = 1.;
            }
            limit = limit.min(*last);
        }
        limit
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::experience_switch::Progress;

    fn sample() -> Profile {
        Profile::new(Rules {
            capture_ticks: 2,
            score_ticks: 1,
            award: 1,
            small_limit: 4,
            targets: [4, 7],
            root_ticks: 2,
            ability_ticks: 4,
            cooldown_ticks: 6,
            dash_speed: 6.,
            levels: [1; 2],
            probes: vec![Probe {
                pitch_deg: 0.,
                yaw_deg: 0.,
                radius_m: 0.1,
                world_weight: 0.2,
                pawn_weight: 0.8,
                skip_frames: 0,
            }],
        })
        .unwrap()
    }

    #[test]
    fn contested_reversal_and_simultaneous_draw() {
        let mut r = sample().round(2, 2).unwrap();
        let a = [true, false];
        let b = [false, true];
        let both = [true; 2];
        let empty = [false; 2];
        r.tick(&[a, b]).unwrap();
        let before = r.clone();
        assert!(r.tick(&[b]).is_err());
        assert_eq!(before, r);
        r.tick(&[both, both]).unwrap();
        assert!(r.points()[0].contested);
        r.tick(&[a, b]).unwrap();
        assert_eq!(r.scores(), [1, 1]);
        r.tick(&[b, a]).unwrap();
        assert_eq!(r.scores(), [1, 1]);
        r.tick(&[b, a]).unwrap();
        assert_eq!(r.points()[0].owner, Some(1));
        r.tick(&[empty, empty]).unwrap();
        assert_eq!(r.tick(&[empty, empty]).unwrap(), Outcome::Draw);
        let end = r.clone();
        r.tick(&[b, b]).unwrap();
        assert_eq!(r, end);
    }

    fn ready(p: &Profile) -> (ExperienceSwitch, Mobility) {
        let mut game = p.experience();
        assert_eq!(game.join(10).unwrap(), 0);
        assert_eq!(game.join(22).unwrap(), 1);
        let failed = game.begin(EXPERIENCE).unwrap();
        assert_eq!(game.complete(&failed[0], false), Progress::Failed);
        assert!(game.binding(10).is_none());
        let jobs = game.begin(EXPERIENCE).unwrap();
        assert!(!game.commit(jobs[0].generation).unwrap());
        for j in jobs.iter().rev() {
            game.complete(j, true);
        }
        assert!(game.commit(jobs[0].generation).unwrap());
        let runner = p.mobility(game.binding(10).unwrap());
        (game, runner)
    }

    #[test]
    fn activation_cooldown_and_expiration() {
        let p = sample();
        let (mut game, mut runner) = ready(&p);
        let press = [("dash", InputTriggerPhase::Pressed)];
        let release = [("dash", InputTriggerPhase::Released)];
        assert_eq!(
            runner.tick(&mut game, &press, false, Vec3::Y).unwrap().dash,
            Dash::MissingDirection
        );
        runner.tick(&mut game, &release, false, Vec3::Z).unwrap();
        assert_eq!(
            runner.tick(&mut game, &press, false, Vec3::Z).unwrap().dash,
            Dash::Started
        );
        assert_eq!(
            runner
                .tick(&mut game, &release, false, Vec3::X)
                .unwrap()
                .displacement,
            Vec3::Z * 0.1
        );
        assert_eq!(
            runner.tick(&mut game, &press, false, Vec3::X).unwrap().dash,
            Dash::OnCooldown
        );
        runner.tick(&mut game, &release, false, Vec3::X).unwrap();
        for _ in 0..2 {
            runner.tick(&mut game, &[], false, Vec3::X).unwrap();
        }
        assert_eq!(
            runner.tick(&mut game, &press, false, Vec3::X).unwrap().dash,
            Dash::Started
        );
        assert!(game.leave(10));
        game.join(10).unwrap();
        assert_eq!(
            runner.tick(&mut game, &[], false, Vec3::X).unwrap_err(),
            "expired runner"
        );
    }

    #[test]
    fn numeric_validation_and_camera_contact() {
        let p = sample();
        let mut bad = p.rules().clone();
        bad.probes[0].yaw_deg = f32::NAN;
        assert!(Profile::new(bad).is_err());
        let (_, mut runner) = ready(&p);
        assert_eq!(runner.camera_fraction(|_| Some((0.25, false))), 0.25);
        assert_eq!(runner.camera_fraction(|_| Some((f32::NAN, false))), 0.);
    }

    #[test]
    #[ignore = "requires local scripts/ue_lyra_objectives.py --write fixture"]
    fn measured_round_with_live_experience_switch() {
        let raw = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../port_mounts/port-archives/lyra-starter-game/gameplay/objectives.bin"
        ))
        .unwrap();
        for n in 0..raw.len() {
            assert!(Profile::from_bytes(&raw[..n]).is_err());
        }
        let p = Profile::from_bytes(&raw).unwrap();
        let (mut game, mut runner) = ready(&p);
        let mut distance = 0.;
        let mut peak = 0f32;
        for i in 0..90 {
            let input = if i == 0 {
                &[
                    ("move", InputTriggerPhase::Pressed),
                    ("jump", InputTriggerPhase::Pressed),
                    ("dash", InputTriggerPhase::Pressed),
                ][..]
            } else {
                &[]
            };
            let step = runner.tick(&mut game, input, false, Vec3::NEG_Z).unwrap();
            if i == 0 {
                assert_eq!(step.dash, Dash::Started);
                assert!(step.frame.activate.iter().any(|a| a == "jump"));
                assert_eq!(step.frame.routed.len(), 3);
            }
            assert_eq!(step.displacement.length() > 0., i < 15);
            assert_eq!(runner.remaining(), 33u16.saturating_sub(i + 1));
            distance -= step.displacement.z;
            peak = peak.max(step.frame.camera.fov_deg);
        }
        assert!(peak > 80. && (distance - 4.625).abs() < 1e-5);
        assert_eq!(runner.cooldown(), 0);
        let mut calls = 0;
        runner.camera_fraction(|_| {
            calls += 1;
            None
        });
        assert_eq!(calls, 7);
        runner.camera_fraction(|_| {
            calls += 1;
            None
        });
        assert_eq!(calls, 8);
        let mut round = p.round(1, 6).unwrap();
        assert_eq!(round.target(), 125);
        assert_eq!(p.round(1, 7).unwrap().target(), 150);
        for _ in 1..300 {
            round.tick(&[[false, true]]).unwrap();
        }
        assert_eq!(round.points()[0].owner, None);
        round.tick(&[[false, true]]).unwrap();
        assert_eq!(round.points()[0].owner, Some(1));
        for _ in 0..124 * 60 {
            round.tick(&[[false; 2]]).unwrap();
        }
        assert_eq!(round.scores(), [0, 125]);
        assert_eq!(round.outcome(), Outcome::Winner(1));
    }
}
