// SPDX-License-Identifier: MPL-2.0
//! Lantern Relay. All physical play, input tape and capture timing live here.
use bevy_math::Vec3;
use foreplay_core::{
    control_points::{self as cp, EXPERIENCE, Mobility, Round},
    experience::InputTriggerPhase,
    experience_switch::ExperienceSwitch,
    ladder::{self, Climber, End, Ladder, Phase},
    moore_magic::{Condition, Hand, Rules, Spell, Spellbook},
};
use std::{collections::BTreeSet, path::Path};
use winit::keyboard::KeyCode::{self, *};

pub const WIND: [f32; 2] = [4.2, 7.45];
pub const WALL: f32 = 13.;
pub const HEIGHT: f32 = 4.;
pub const BEACON: f32 = 19.;
pub const RIVAL: u32 = 60 * 32;
const RAIL: Ladder = Ladder {
    id: 1,
    base: Vec3::new(WALL, 0., 0.),
    outward: Vec3::NEG_X,
    height: HEIGHT,
};

#[derive(Clone)]
pub struct Kit {
    pub movement: cp::Profile,
    pub ladder: ladder::Profile,
    magic: Spellbook,
    pub mounted: bool,
}

impl Kit {
    pub fn load(mounted: bool) -> Result<Self, String> {
        let (movement, ladder, mut magic) = if mounted {
            let root =
                Path::new(env!("CARGO_MANIFEST_DIR")).join("../../port_mounts/port-archives");
            let read = |folder: &str, name: &str| {
                std::fs::read(root.join(folder).join("gameplay").join(name))
                    .map_err(|e| format!("{folder}/gameplay/{name}: {e}"))
            };
            (
                cp::Profile::from_bytes(&read("lyra-starter-game", "objectives.bin")?)?,
                ladder::Profile::from_bytes(&read("voyager-fps", "ladder.bin")?)?,
                Spellbook::from_bytes(&read("moores-rpg", "magic.bin")?, 100)?,
            )
        } else {
            let movement = cp::Profile::new(cp::Rules {
                capture_ticks: 300,
                score_ticks: 60,
                award: 1,
                small_limit: 2,
                targets: [3, 5],
                root_ticks: 16,
                ability_ticks: 30,
                cooldown_ticks: 72,
                dash_speed: 16.,
                levels: [1; 2],
                probes: vec![cp::Probe {
                    pitch_deg: 0.,
                    yaw_deg: 0.,
                    radius_m: 0.1,
                    world_weight: 1.,
                    pawn_weight: 1.,
                    skip_frames: 0,
                }],
            })?;
            let ladder = ladder::Profile {
                rung: 0.375,
                standoff: 0.48,
                exit_rise: 1.,
                landing_depth: 0.8,
                align_speed: 3.,
                min_slide: 1.2,
                slide_speed: 4.,
                slide_accel: 10.,
                slide_offset: 0.2,
                rail_half_width: 0.33,
                grip_depth: 0.05,
                grip_outset: 0.03,
                hand_limit: 1.62,
                foot_height: [0.38, 0.15],
                heel_depth: 0.06,
                foot_outset: 0.04,
                hand_height: 1.2,
                yaw_limit: 60.,
                min_pitch: -40.,
                max_pitch: 35.,
                cycle: 38,
                mount: 76,
                crest: 52,
                approach: 20,
                step_off: 15,
                blend: 12,
                hold: 24,
                slide_blend: 10,
            };
            let magic = Spellbook::new(
                Rules {
                    level_xp: 80,
                    rank_levels: [10, 20, 30],
                    gain: [15; 7],
                    recovery: [[3; 5]; 7],
                },
                &[Spell {
                    id: 1,
                    school: 1,
                    starting: true,
                    dual: false,
                    hold_ticks: 96,
                    duration_seconds: 14,
                    cost: 25,
                    magnitude: 3,
                }],
                100,
            )?;
            (movement, ladder, magic)
        };
        let r = movement.rules();
        if (r.capture_ticks, r.score_ticks, r.award) != (300, 60, 1)
            || r.targets[0] < 3
            || r.dash_speed * f32::from(r.root_ticks) / 60. < 4.0
        {
            return Err(
                "relay requires five-second capture, one pulse per second and a four-metre dash"
                    .into(),
            );
        }
        let id = magic
            .known(false)
            .find(|s| s.hold_ticks > 0 && s.duration_seconds >= 12 && s.cost <= 50)
            .ok_or("missing ward")?
            .id;
        magic.equip(Hand::Left, id)?;
        Ok(Self {
            movement,
            ladder,
            magic,
            mounted,
        })
    }
}

/// Preserve a short press followed by a release between two simulation ticks.
#[derive(Default)]
pub struct Keys {
    held: BTreeSet<KeyCode>,
    taps: BTreeSet<KeyCode>,
}
impl Keys {
    pub fn edge(&mut self, key: KeyCode, down: bool) {
        if down {
            if self.held.insert(key) {
                self.taps.insert(key);
            }
        } else {
            self.held.remove(&key);
        }
    }
    fn active(&self, k: KeyCode) -> bool {
        self.held.contains(&k) || self.taps.contains(&k)
    }
    fn axis(&self, a: KeyCode, b: KeyCode) -> f32 {
        (i8::from(self.active(a)) - i8::from(self.active(b))) as f32
    }
    fn phase(&self, k: KeyCode) -> InputTriggerPhase {
        if self.taps.contains(&k) {
            InputTriggerPhase::Pressed
        } else if self.active(k) {
            InputTriggerPhase::Held
        } else {
            InputTriggerPhase::Released
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Running,
    Lit,
    Lost,
}

pub struct Game {
    pub kit: Kit,
    switch: ExperienceSwitch,
    pub runner: Mobility,
    pub round: Round,
    pub book: Spellbook,
    pub keys: Keys,
    pub climb: Option<Climber>,
    pub position: Vec3,
    pub facing: f32,
    pub step: f32,
    pub sprint: bool,
    pub time: u32,
    pub status: Status,
    pub warning: u32,
    pub top: bool,
}
impl Game {
    pub fn new(kit: &Kit) -> Result<Self, String> {
        let mut switch = kit.movement.experience();
        let err = |e: foreplay_core::experience::ExperienceError| e.to_string();
        switch.join(1).map_err(err)?;
        switch.join(2).map_err(err)?;
        let jobs = switch.begin(EXPERIENCE).map_err(err)?;
        for job in &jobs {
            switch.complete(job, true);
        }
        let generation = jobs.first().ok_or("missing relay jobs")?.generation;
        if !switch.commit(generation).map_err(err)? {
            return Err("relay not ready".into());
        }
        let runner = kit
            .movement
            .mobility(switch.binding(1).ok_or("missing seat")?);
        let round = kit.movement.round(2, 2)?;
        Ok(Self {
            kit: kit.clone(),
            switch,
            runner,
            round,
            book: kit.magic.clone(),
            keys: Keys::default(),
            climb: None,
            position: Vec3::X * 1.4,
            facing: 1.,
            step: 0.,
            sprint: false,
            time: 0,
            status: Status::Running,
            warning: 0,
            top: false,
        })
    }

    pub fn restart(&mut self) -> Result<(), String> {
        let mut next = Self::new(&self.kit)?;
        for key in [KeyA, KeyD, KeyW, KeyS] {
            if self.keys.held.contains(&key) {
                next.keys.edge(key, true);
            }
        }
        *self = next;
        Ok(())
    }
    pub fn interrupt(&mut self) {
        self.keys = Keys::default();
        self.book.cancel();
    }
    pub fn ward(&self) -> u32 {
        self.book.active().next().map_or(0, |(_, n)| n)
    }
    pub fn charge(&self) -> f32 {
        f32::from(self.book.charge(Hand::Left))
            / f32::from(self.book.equipped(Hand::Left).unwrap().hold_ticks)
    }
    pub fn near(&self) -> bool {
        self.top && (self.position.x - BEACON).abs() <= 1.45
    }
    fn attach_x(&self) -> f32 {
        WALL + if self.top {
            self.kit.ladder.landing_depth
        } else {
            -self.kit.ladder.standoff
        }
    }
    pub fn hint(&self) -> &'static str {
        if self.round.points()[0].owner.is_some() {
            "Beacon claimed    •    Sending light"
        } else if self.climb.is_some() {
            "W  Climb     S  Descend"
        } else if self.position.x < WIND[0] - 0.65 {
            "D  Approach the wind flags"
        } else if self.position.x < WIND[1] {
            if self.runner.cooldown() > 0 {
                "Dash recharging    •    Hold your ground"
            } else {
                "D + Shift  Dash through the gust"
            }
        } else if !self.top {
            if (self.position.x - self.attach_x()).abs() <= 1.5 {
                "E  Take the ladder"
            } else {
                "D  Reach the brass ladder"
            }
        } else if !self.near() {
            if self.position.x < BEACON {
                "D  Stand in the lantern circle"
            } else {
                "A  Return to the lantern circle"
            }
        } else if self.ward() > 0 {
            "Stay in the circle for five seconds"
        } else if self.charge() >= 1. {
            "Release Space to kindle the light"
        } else if self.warning > self.time {
            "Too soon    •    Hold Space until the ring fills"
        } else {
            "Hold Space to charge the lantern"
        }
    }

    pub fn tick(&mut self) -> Result<(), String> {
        if self.status != Status::Running {
            return Ok(());
        }
        let x = self.keys.axis(KeyD, KeyA);
        let axis = self.keys.axis(KeyW, KeyS);
        if self.keys.taps.contains(&KeyE)
            && self.climb.is_none()
            && (self.position.x - self.attach_x()).abs() <= 1.5
        {
            self.climb = Some(Climber::new(
                self.kit.ladder,
                RAIL,
                if self.top { End::Top } else { End::Bottom },
                self.position,
            )?);
            self.runner.cancel(&mut self.switch);
            self.book.cancel();
        }
        let movement = self.runner.tick(
            &mut self.switch,
            &[("dash", self.keys.phase(ShiftLeft))],
            self.climb.is_some(),
            Vec3::X * x,
        )?;
        self.sprint = movement.displacement.x != 0.;
        if let Some(c) = &mut self.climb {
            let pose = c
                .tick(Some(RAIL), axis, |a, b, landing| {
                    // Feet cannot cross into the headland below its stone lip.
                    (a.x.max(b.x) <= WALL || a.y.min(b.y) >= HEIGHT - 1e-4)
                        && match landing {
                            Some(End::Top) => b.x >= WALL,
                            Some(End::Bottom) => b.x < WALL,
                            None => true,
                        }
                })
                .map_err(|s| format!("ladder {s:?}"))?;
            self.position = pose.feet;
            self.facing = 1.;
            if let Phase::Done(end) = pose.phase {
                self.top = end == End::Top;
                self.climb = None;
            }
        } else {
            if x != 0. {
                self.facing = x;
            }
            let before = self.position.x;
            let mut next = before
                + if self.sprint {
                    movement.displacement.x
                } else {
                    x * 0.065
                };
            if !self.sprint && !self.top && next >= WIND[0] && next < WIND[1] {
                next = (next - 0.105).max(WIND[0] - 0.08);
            }
            self.position.x = if self.top {
                next.clamp(WALL + 0.32, 22.7)
            } else {
                next.clamp(0.4, self.attach_x())
            };
            self.step += (self.position.x - before).abs() * 5.;
        }
        let casting = self.keys.active(Space) && self.climb.is_none();
        if self.book.tick([casting, false], Condition::default())[0]
            == Some(foreplay_core::moore_magic::Event::Canceled)
        {
            self.warning = self.time + 72;
        }
        self.keys.taps.clear();
        self.time += 1;
        let present = self.near() && self.ward() > 0;
        let rules = self.kit.movement.rules();
        let rival =
            self.time > RIVAL - u32::from(rules.capture_ticks) - 2 * u32::from(rules.score_ticks);
        self.round.tick(&[[present, false], [false, rival]])?;
        if self.round.scores()[0] >= 3 {
            self.status = Status::Lit;
        } else if self.round.scores()[1] >= 3 {
            self.status = Status::Lost;
        }
        Ok(())
    }

    /// A feedback controller drives only the same physical keys as a player.
    pub fn pilot(&mut self) {
        let ladder = self.climb.is_some();
        let run = !ladder
            && if self.top {
                self.position.x < BEACON
            } else {
                self.position.x < self.attach_x() - 0.05
            };
        for (key, down) in [
            (KeyD, run),
            (
                ShiftLeft,
                run && !self.top && self.position.x >= WIND[0] - 0.25 && self.position.x < WIND[1],
            ),
            (KeyE, !ladder && !run && !self.top),
            (KeyW, ladder),
            (Space, self.near() && self.ward() == 0 && self.charge() < 1.),
        ] {
            self.keys.edge(key, down);
        }
    }
}

pub fn verify(
    kit: &Kit,
    mut capture: impl FnMut(&str, &Game) -> Result<(), String>,
) -> Result<(), String> {
    let mut g = Game::new(kit)?;
    let mut stages = 0;
    capture("start", &g)?;
    for _ in 0..RIVAL {
        g.pilot();
        g.tick()?;
        let tag = match stages {
            0 if g.sprint && g.position.x > 5.5 => "wind",
            1 if g.climb.is_some() && g.position.y > 1.6 => "climb",
            2 if g.charge() > 0.7 => "ward",
            3 if g.round.scores()[0] == 1 => "pulse",
            4 if g.status == Status::Lit => "lit",
            _ => continue,
        };
        capture(tag, &g)?;
        stages += 1;
        if stages == 5 {
            break;
        }
    }
    if stages != 5 || g.status != Status::Lit {
        return Err(format!("stalled at {} after {} ticks", g.hint(), g.time));
    }
    let mut failed = Game::new(kit)?;
    failed.keys.edge(KeyD, true);
    for _ in 0..RIVAL {
        failed.tick()?;
    }
    if failed.status != Status::Lost
        || failed.position.x >= WIND[1]
        || failed.round.scores() != [0, 3]
    {
        return Err("wind bypass".into());
    }
    for key in [KeyE, Space] {
        let mut missed = Game::new(kit)?;
        for _ in 0..RIVAL {
            missed.pilot();
            missed.keys.held.remove(&key);
            missed.keys.taps.remove(&key);
            missed.tick()?;
        }
        if missed.status != Status::Lost
            || missed.round.scores() != [0, 3]
            || (key == Space) != missed.near()
        {
            return Err(format!("unexpected shortcut without {key:?}"));
        }
    }
    println!(
        "{} • {} ticks • {} pulses • missed dash timed out",
        if kit.mounted { "Mounted" } else { "Original" },
        g.time,
        g.round.scores()[0]
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn relay() {
        verify(&Kit::load(false).unwrap(), |_, _| Ok(())).unwrap();
    }
    #[test]
    #[ignore = "requires three local profiles"]
    fn mounted() {
        verify(&Kit::load(true).unwrap(), |_, _| Ok(())).unwrap();
    }
    #[test]
    fn retry_preserves_walk_but_clears_actions() {
        let mut g = Game::new(&Kit::load(false).unwrap()).unwrap();
        for k in [KeyD, Space, ShiftLeft] {
            g.keys.edge(k, true);
        }
        g.restart().unwrap();
        let x = g.position.x;
        g.tick().unwrap();
        assert!(g.position.x > x && !g.sprint && g.charge() == 0.);
    }
    #[test]
    fn interruption() {
        let mut g = Game::new(&Kit::load(false).unwrap()).unwrap();
        g.keys.edge(Space, true);
        for _ in 0..100 {
            g.tick().unwrap();
        }
        g.interrupt();
        g.tick().unwrap();
        assert_eq!(g.ward(), 0);
        g.keys.edge(Space, true);
        g.keys.edge(Space, false);
        g.tick().unwrap();
        g.tick().unwrap();
        assert!(g.warning > 0);
        assert_eq!(g.book.power(), 100);
    }
}
