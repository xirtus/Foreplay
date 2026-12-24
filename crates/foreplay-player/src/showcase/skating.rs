// SPDX-License-Identifier: MPL-2.0
//! Tidepark. Ride the breakwater, bank a flip and a grind, then cross the line.
use super::api::*;
use crate::HydratedGameSession;
use bevy_math::{Quat, Vec3, vec3};
use foreplay_ir::IrValue;
use foreplay_physics::skate::{
    BoardMotionState, FIXED_STEP_HZ, SkateEvent, SkateInput, SkateWorld, Stick2, TrickKind,
};

pub(super) const PARK: &str = include_str!("../../../../templates/tidepark/tidepark.fscn");
const HZ: u64 = FIXED_STEP_HZ as u64;
const GRIND: u8 = 1;
const FLIP: u8 = 2;
const BOTH: u8 = GRIND | FLIP;

// SkateWorld travels along +Z. The showcase camera faces -Z.
fn display(p: Vec3) -> Vec3 {
    vec3(p.x, p.y, -p.z)
}

// SkateWorld integrates clearance over its local contact plane. Resolve that
// frame onto the pier for both the board and its anchored grind splines.
fn deck_to_world(p: Vec3) -> Vec3 {
    display(p) + Vec3::Y * super::terrain::offset(super::Game::Skating, p.x, -p.z)
}

pub struct Skating {
    world: SkateWorld,
    deck: Vec3,
    size: Vec3,
    finish: f32,
    goal: u32,
    deadline: u64,
    push_ready: u64,
    held: [bool; 2],
    pending: u8,
    banked: u8,
    landings: u32,
    bails: u32,
    recovered: u32,
    lost: u32,
    message: String,
    until: u64,
    failure: Option<&'static str>,
    completed: bool,
}

impl Skating {
    pub const TICKS: u64 = 840;
    pub const CONTROLS: &'static str =
        "W push  A/D carve  S slide  Space ollie  F kickflip  Shift grab";

    pub fn new() -> Result<Self, String> {
        let session = HydratedGameSession::from_fscn_str(PARK).map_err(|e| e.to_string())?;
        let prop = |node: &str, key: &str| {
            session
                .scene
                .nodes
                .values()
                .find(|n| n.name == node)
                .and_then(|n| n.properties.get(key))
        };
        let vector = |node: &str, key: &str| match prop(node, key) {
            Some(IrValue::Vec3(p)) if p.iter().all(|v| v.is_finite()) => Ok(Vec3::from(*p)),
            _ => Err(format!("Tidepark needs a finite {node}.{key}")),
        };
        let rule = |key: &str| match prop("Tidepark", key) {
            Some(IrValue::I64(n)) if (1..=u32::MAX as i64).contains(n) => Ok(*n as u32),
            _ => Err(format!("Tidepark needs a positive {key}")),
        };
        let world = session
            .skate_world
            .ok_or("Missing Tidepark SkateController")?;
        if world.rails.is_empty() {
            return Err("Tidepark needs a grind spline".into());
        }
        Ok(Self {
            world,
            deck: vector("Breakwater", "position")?,
            size: vector("Breakwater", "size")?,
            finish: vector("Finish", "position")?.z,
            goal: rule("target_score")?,
            deadline: HZ * u64::from(rule("time_limit_s")?),
            push_ready: 0,
            held: [false; 2],
            pending: 0,
            banked: 0,
            landings: 0,
            bails: 0,
            recovered: 0,
            lost: 0,
            message: String::new(),
            until: 0,
            failure: None,
            completed: false,
        })
    }

    fn observe(&mut self, event: SkateEvent) {
        self.message = match event {
            SkateEvent::TrickTriggered { trick, .. } => {
                if trick == TrickKind::Kickflip {
                    self.pending |= FLIP;
                }
                trick.name().into()
            }
            SkateEvent::GrindLocked { kind, .. } => {
                self.pending |= GRIND;
                format!("{}  F to flip out", kind.name())
            }
            SkateEvent::GrindPoppedOut { .. } => "Rail exit".into(),
            SkateEvent::Landed {
                clean: true,
                combo_points,
                ..
            } => {
                self.landings += 1;
                format!("Landed +{combo_points} pending")
            }
            SkateEvent::ComboBanked { combo_points, .. } => {
                self.banked |= self.pending;
                self.pending = 0;
                format!("Banked +{combo_points}")
            }
            SkateEvent::Wipeout {
                lost_combo_points, ..
            } => {
                self.pending = 0;
                self.lost += lost_combo_points;
                self.bails += 1;
                format!("Bail -{lost_combo_points}")
            }
            SkateEvent::Recovered => {
                self.recovered += 1;
                "Back up! W to push".into()
            }
            SkateEvent::RevertTriggered { .. } => "Revert".into(),
            _ => return,
        };
        self.until = self.world.tick + HZ;
    }

    fn course(&self, items: &mut Vec<Item>) {
        let mut block = |p, size, color| items.push(Item::new(Shape::Box, display(p), size, color));
        block(self.deck, self.size, 0x718399);
        block(self.deck - Vec3::Y * 1.6, vec3(170., 0.3, 185.), 0x137b93);
        let edge = self.size.x * 0.5;
        for side in [-1., 1.] {
            let x = self.deck.x + side * (edge - 0.18);
            block(
                vec3(x, 0.008, self.deck.z),
                vec3(0.25, 0.016, self.size.z),
                0xffce65,
            );
            for i in 0..11 {
                let z = i as f32 * 5.;
                let post = x + side * 0.65;
                block(vec3(post, -0.25, z), vec3(0.36, 3.6, 0.36), 0x29384b);
                block(vec3(post, 1.56, z), vec3(0.43, 0.32, 0.43), 0xff8262);
                // Glints on the sea and the silhouettes of distant breakwaters.
                let offshore = post + side * (4. + ((i * 7) % 11) as f32);
                block(vec3(offshore, -1.68, z), vec3(2., 0.02, 0.12), 0x5bc6c9);
                block(
                    vec3(offshore + side * 22., -1., z),
                    vec3(5., 2. + (i % 4) as f32, 5.),
                    0x496b80,
                );
            }
        }
        // Paired chevrons mark takeoff, before the first rail.
        for i in 0..3 {
            let z = self.world.rails[0].start.z - 5.5 + i as f32;
            for side in [-1., 1.] {
                block(vec3(side * 0.52, 0.01, z), vec3(0.7, 0.02, 0.28), 0x6dffde);
                block(
                    vec3(side * 0.22, 0.01, z + 0.18),
                    vec3(0.38, 0.02, 0.28),
                    0x6dffde,
                );
            }
        }
        for i in 0..16 {
            let x = self.deck.x + self.size.x * ((i as f32 + 0.5) / 16. - 0.5);
            for j in 0..2 {
                let color = if (i + j) % 2 == 0 { 0x233149 } else { 0xfff6d4 };
                block(
                    vec3(x, 0.012, self.finish + j as f32 * 0.45),
                    vec3(self.size.x / 16., 0.024, 0.45),
                    color,
                );
            }
        }
        for side in [-1., 1.] {
            block(
                vec3(self.deck.x + edge * side, 2., self.finish),
                vec3(0.2, 4., 0.2),
                0x253654,
            );
        }
        block(
            vec3(self.deck.x, 4., self.finish),
            vec3(self.size.x, 0.4, 0.32),
            0xff8262,
        );
        for rail in &self.world.rails {
            let color = if rail.id == 1 { 0xff914d } else { 0x82f6dc };
            let direction = deck_to_world(rail.end) - deck_to_world(rail.start);
            items.push(
                Item::new(
                    Shape::Box,
                    0.5 * (deck_to_world(rail.start) + deck_to_world(rail.end)),
                    vec3(2. * rail.radius, 2. * rail.radius, direction.length()),
                    color,
                )
                .rotated(Quat::from_rotation_arc(Vec3::NEG_Z, direction.normalize())),
            );
            for t in [0., 0.33, 0.66, 1.] {
                let p = deck_to_world(rail.start).lerp(deck_to_world(rail.end), t);
                let floor = super::terrain::offset(super::Game::Skating, p.x, p.z);
                items.push(Item::new(
                    Shape::Box,
                    vec3(p.x, (p.y + floor) * 0.5, p.z),
                    vec3(0.1, p.y - floor, 0.1),
                    0x263c54,
                ));
            }
        }
    }

    fn rider(&self, items: &mut Vec<Item>) {
        let b = &self.world.board;
        let p = deck_to_world(b.position);
        let yaw = Quat::from_rotation_y(-b.yaw_rad);
        let tilt = if b.motion == BoardMotionState::Grounded {
            Quat::from_rotation_arc(
                Vec3::Y,
                super::terrain::normal(super::Game::Skating, p.x, p.z),
            )
        } else {
            Quat::IDENTITY
        };
        let deck =
            tilt * yaw * Quat::from_rotation_x(b.pitch_rad) * Quat::from_rotation_z(-b.roll_rad);
        let mut part = |offset, size, color| {
            items.push(Item::new(Shape::Box, p + deck * offset, size, color).rotated(deck))
        };
        part(Vec3::ZERO, vec3(0.32, 0.06, 0.92), 0x192136);
        part(vec3(0., -0.034, 0.), vec3(0.32, 0.014, 0.89), 0xff5738);
        for z in [-0.3, 0.3] {
            for x in [-0.12, 0.12] {
                part(vec3(x, -0.055, z), vec3(0.05, 0.08, 0.08), 0xffd268);
            }
        }
        let down = b.motion == BoardMotionState::WipedOut;
        let air = b.motion == BoardMotionState::Airborne;
        let height = if air { 1.27 } else { 1.63 };
        let lift = if air { 0.22 } else { 0.035 };
        let (center, rotation) = if down {
            (
                p + yaw * vec3(0.45, 0.15, 0.),
                yaw * Quat::from_rotation_z(1.5),
            )
        } else {
            (p + Vec3::Y * (height * 0.5 + lift), yaw)
        };
        items.push(
            Item::new(Shape::Skater, center, vec3(0.58, height, 0.46), 0xff6452).rotated(rotation),
        );
    }
}

impl Trial for Skating {
    fn finished(&self) -> bool {
        self.completed || self.failure.is_some()
    }

    fn step(&mut self, input: LabInput) {
        if self.finished() {
            return;
        }
        let old_z = self.world.board.position.z;
        let trick = if input.secondary && !self.held[1] {
            Some(TrickKind::Kickflip)
        } else if input.primary && !self.held[0] {
            Some(TrickKind::Ollie)
        } else {
            None
        };
        self.held = [input.primary, input.secondary];
        if let Some(trick) = trick {
            for event in self.world.trigger_arcade_trick(trick) {
                self.observe(event);
            }
        }
        // W holds a cadence of discrete push strokes, not 120 impulses/s.
        let push = input.forward > 0.1
            && self.world.tick >= self.push_ready
            && self.world.board.motion == BoardMotionState::Grounded;
        if push {
            self.push_ready = self.world.tick + HZ / 5;
        }
        let controls = SkateInput {
            left_stick: Stick2::new(input.right.clamp(-1., 1.), 0.),
            push,
            powerslide: input.forward < -0.1,
            grab: input.modifier,
            ..Default::default()
        };
        let b = &mut self.world.board;
        let p = display(b.position);
        if b.motion == BoardMotionState::Grounded {
            let n = super::terrain::normal(super::Game::Skating, p.x, p.z);
            let downhill = (n * n.y - Vec3::Y) * self.world.tuning.gravity.abs();
            b.velocity += display(downhill.with_y(0.)) / HZ as f32;
        } else if b.motion == BoardMotionState::Airborne {
            // Keep the world-space arc independent of changing floor height.
            let q = p + display(b.velocity) / HZ as f32;
            b.position.y += super::terrain::offset(super::Game::Skating, p.x, p.z)
                - super::terrain::offset(super::Game::Skating, q.x, q.z);
        }
        for event in self.world.step_fixed(controls) {
            self.observe(event);
        }
        let p = self.world.board.position;
        let off = (p - self.deck).abs();
        // SkateWorld locks rails on descent. Crossing a rail's front post
        // without clearing it ends the attempt instead of clipping through it.
        let hit = self.world.rails.iter().any(|rail| {
            old_z < rail.start.z
                && p.z >= rail.start.z
                && (p.x - rail.start.x).abs() < rail.radius + 0.16
                && p.y < rail.start.y + rail.radius
        });
        self.failure = if hit {
            Some("Rail hit! Jump at the mint arrows")
        } else if off.x > self.size.x * 0.5 || off.z > self.size.z * 0.5 {
            Some("Off the pier")
        } else if self.world.tick >= self.deadline {
            Some("Time up")
        } else if p.z >= self.finish
            && self.world.board.motion == BoardMotionState::Grounded
            && self.world.combo_count == 0
        {
            if self.banked == BOTH && self.world.total_score >= self.goal {
                self.completed = true;
                None
            } else {
                Some("Line missed! Bank the grind and flip")
            }
        } else {
            None
        };
    }

    fn script(&self, tick: u64) -> LabInput {
        // Flip off the rail, then grab a second flip too early. Recovery
        // preserves the first combo. No input reads or patches board state.
        LabInput {
            forward: 1.,
            primary: tick == 90,
            secondary: matches!(tick, 210 | 420),
            modifier: (435..505).contains(&tick),
            ..Default::default()
        }
    }

    fn view(&self) -> LabView {
        let b = &self.world.board;
        let mut items = Vec::with_capacity(192);
        self.course(&mut items);
        self.rider(&mut items);
        let tick = self.world.tick;
        let tip = if self.completed {
            "Line complete"
        } else if let Some(reason) = self.failure {
            reason
        } else if b.motion == BoardMotionState::WipedOut || tick < self.until {
            &self.message
        } else if b.position.z < self.world.rails[0].start.z {
            "Ollie at the mint arrows"
        } else if matches!(b.motion, BoardMotionState::Grinding { .. }) {
            "F to flip out"
        } else if self.banked == BOTH && self.world.total_score >= self.goal {
            "Cross the line"
        } else if self.banked & GRIND != 0 {
            "F to kickflip on flat ground"
        } else {
            "Find a mint rail"
        };
        let meter = match b.motion {
            BoardMotionState::Grinding { balance, .. } => ("BALANCE", 1. - balance.abs()),
            _ => ("SPEED", b.speed_xz() / self.world.tuning.max_speed),
        };
        let heading = display(b.forward());
        LabView {
            focus: deck_to_world(b.position) + Vec3::Y * 0.80 + heading * 0.9,
            forward: heading,
            distance: 6.2,
            items,
            objective: format!(
                "Bank a grind and flip, score {} and finish at {} m",
                self.goal, self.finish
            ),
            status: format!(
                "{} pts{}  {:.0} m  {} s  {}",
                self.world.total_score,
                if self.world.combo_points == 0 {
                    String::new()
                } else {
                    format!(" +{} pending", self.world.combo_points)
                },
                b.position.z,
                self.deadline.saturating_sub(tick).div_ceil(HZ),
                tip
            ),
            bars: [
                (
                    "SCORE",
                    (self.world.total_score as f32 / self.goal as f32).min(1.),
                ),
                (meter.0, meter.1.clamp(0., 1.)),
            ],
            completed: self.completed,
            failed: self.failure.is_some(),
        }
    }

    fn state_hash(&self) -> u64 {
        let mut hash = self.world.snapshot().state_hash();
        for value in [
            self.push_ready,
            self.held[0] as u64,
            self.held[1] as u64,
            self.pending as u64,
            self.banked as u64,
            self.landings as u64,
            self.bails as u64,
            self.recovered as u64,
            self.lost as u64,
            self.completed as u64,
            self.failure.is_some() as u64,
        ] {
            hash = (hash ^ value).wrapping_mul(0x100000001b3);
        }
        hash
    }

    fn verify(&self) -> Result<String, String> {
        if !self.completed
            || self.banked != BOTH
            || self.landings == 0
            || self.world.total_score < self.goal
        {
            return Err(self.view().status);
        }
        Ok(format!(
            "Tidepark grind + flip, {} pts, landings {}, bails {}, lost {}, recoveries {}, {:.1} m",
            self.world.total_score,
            self.landings,
            self.bails,
            self.lost,
            self.recovered,
            self.world.board.position.z
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_banks_line_before_an_early_grab_bail_and_recovers() {
        let mut a = Skating::new().unwrap();
        let mut b = Skating::new().unwrap();
        let mut grinding = false;
        let mut sliding = false;
        for tick in 0..Skating::TICKS {
            let input = a.script(tick);
            a.step(input);
            b.step(input);
            assert_eq!(a.state_hash(), b.state_hash(), "tick {tick}");
            grinding |= matches!(
                a.world.board.motion,
                BoardMotionState::Grinding { rail_id: 1, .. }
            );
            sliding |= a.world.board.motion == BoardMotionState::WipedOut;
            if tick % 30 == 0 {
                let v = a.view();
                assert!(
                    v.items
                        .iter()
                        .all(|i| i.position.is_finite() && i.rotation.is_finite())
                );
                assert!(v.items.iter().any(|i| i.shape == Shape::Skater));
                assert!(v.bars.iter().all(|(_, v)| (0.0..=1.).contains(v)));
                assert!(v.status.len() <= 75 && v.objective.len() <= 60);
            }
        }
        assert!(grinding && sliding);
        assert_eq!((a.bails, a.recovered, a.lost), (1, 1, 250));
        assert_eq!(a.world.total_score, 1710);
        assert!(a.world.board.position.z >= a.finish);
        println!("{}", a.verify().unwrap());
    }

    #[test]
    fn release_grab_to_land_an_extra_flip() {
        let mut a = Skating::new().unwrap();
        for tick in 0..Skating::TICKS {
            a.step(LabInput {
                modifier: false,
                ..a.script(tick)
            });
        }
        assert!(a.verify().is_ok());
        assert_eq!((a.bails, a.landings, a.world.total_score), (0, 2, 1960));
    }

    #[test]
    fn no_jump_hits_post_and_frozen_trial_cannot_score() {
        let mut a = Skating::new().unwrap();
        for _ in 0..240 {
            a.step(LabInput {
                forward: 1.,
                ..Default::default()
            });
        }
        assert!(a.failure.unwrap().contains("Rail"));
        let h = a.state_hash();
        for tick in 0..Skating::TICKS {
            a.step(a.script(tick));
        }
        assert_eq!(a.state_hash(), h);
        assert!(a.verify().is_err());
    }

    #[test]
    fn holding_ollie_does_not_repeat_or_grant_a_flip() {
        let mut a = Skating::new().unwrap();
        for tick in 0..Skating::TICKS {
            a.step(LabInput {
                forward: 1.,
                primary: tick >= 90,
                ..Default::default()
            });
        }
        assert_eq!(a.landings, 1);
        assert_eq!(a.banked, GRIND);
        assert!(a.failure.unwrap().contains("Line missed"));
    }

    #[test]
    fn the_clock_and_pier_edges_end_attempts() {
        let mut idle = Skating::new().unwrap();
        for _ in 0..idle.deadline {
            idle.step(LabInput::default());
        }
        assert_eq!(idle.failure, Some("Time up"));
        for sign in [-1., 1.] {
            let mut a = Skating::new().unwrap();
            for tick in 0..240 {
                a.step(LabInput {
                    forward: 1.,
                    right: if tick < 60 { sign } else { 0. },
                    ..Default::default()
                });
            }
            assert_eq!(a.failure, Some("Off the pier"));
            assert!(a.world.board.position.x * sign > 6.);
        }
    }

    #[test]
    fn sandbox_district_also_hydrates_live_splines_and_pushes() {
        let mut world = HydratedGameSession::from_fscn_str(include_str!(
            "../../../../templates/skate-sandbox/havana_1960s.fscn"
        ))
        .unwrap()
        .skate_world
        .unwrap();
        assert_eq!(world.rails.len(), 2);
        for _ in 0..120 {
            world.step_fixed(SkateInput {
                push: true,
                left_stick: Stick2::new(0.35, 0.),
                ..Default::default()
            });
        }
        assert!(world.board.position.x > 1. && world.board.position.z > 5.);
    }
}
