// SPDX-License-Identifier: MPL-2.0
//! What Andreas does on the bike from moment to moment: when he pedals, how
//! deep he stands, where he looks and how his weight moves. His body follows
//! from Instinct (`foreplay_motion`). The bike's own path stays as it is.

use std::f32::consts::{PI, TAU};

use bevy_math::{Mat3, Quat, Vec3};
use foreplay_motion::balance::{Balance, Ridden, Sway};

const G: f32 = 9.81;
/// Metres travelled in one turn of the cranks, and the most turns a second.
const GEAR: f32 = 4.2;
const FASTEST: f32 = 1.55;

/// The bike as the rider feels it.
#[derive(Clone, Copy, Debug)]
pub(super) struct Felt {
    pub velocity: Vec3,
    pub forward: Vec3,
    pub lean: f32,
    /// Lean the present steering will lead to.
    pub wanted: f32,
    pub steer: f32,
    /// Leg power asked for, 0..1.
    pub pedal: f32,
    /// How far both wheels are pushed up from rest, in shares of their travel.
    pub bump: f32,
    /// Knees bent to load a jump, 0..1.
    pub pump: f32,
    pub flying: bool,
}

/// One moment of the rider, for drawing.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct RiderFrame {
    pub sway: Sway,
    /// Tip of the bike under his arms, right positive (rad).
    pub rock: f32,
    /// Turn of the cranks from the left foot in front.
    pub crank: f32,
    pub effort: f32,
    pub crouch: f32,
    pub look: f32,
}

#[derive(Clone, Debug, Default)]
pub(super) struct RiderBody {
    balance: Balance,
    crank: f32,
    effort: f32,
    crouch: f32,
    look: f32,
}

/// How a bike stands that runs `forward` and leans right by `lean`: +Z ahead,
/// +Y up, +X left.
fn stance(forward: Vec3, lean: f32) -> Quat {
    let roll = Quat::from_axis_angle(forward, lean);
    let left = roll * Vec3::Y.cross(forward).normalize_or(Vec3::X);
    Quat::from_mat3(&Mat3::from_cols(left, forward.cross(left), forward))
}

impl RiderBody {
    pub fn step(&mut self, felt: &Felt, dt: f32) {
        let ease = |rate: f32| 1. - (-rate * dt).exp();
        let speed = felt.velocity.length();
        // Leant right over, a pedal would hit the ground.
        let pushing = if felt.flying || felt.pedal < 0.04 || felt.lean.abs() > 0.42 {
            0.
        } else {
            (0.35 + felt.pedal).min(1.)
        };
        self.effort += (pushing - self.effort) * ease(if pushing > self.effort { 6. } else { 4. });
        if pushing > 0. {
            let turns = (speed / GEAR).clamp(0.35, FASTEST);
            self.crank += turns * TAU * dt * (0.3 + 0.7 * self.effort);
        } else {
            // Coasting: feet level, or the outside one down in a hard bend.
            let goal = if felt.lean.abs() > 0.30 && !felt.flying {
                let down = 0.5 * PI * felt.lean.signum();
                down + ((self.crank - down) / TAU).round() * TAU
            } else {
                (self.crank / PI).round() * PI
            };
            let most = 4.5 * dt;
            self.crank += (goal - self.crank).clamp(-most, most);
        }
        self.crank = self.crank.rem_euclid(TAU);
        let fast = ((speed - 2.) / 8.).clamp(0., 1.);
        let bent = 0.18 + 0.22 * fast + 0.30 * felt.bump.clamp(-0.4, 1.) + 0.10 * felt.lean.abs()
            - 0.16 * self.effort;
        let bent = bent.clamp(0.05, 0.62).max(0.8 * felt.pump);
        self.crouch += (bent - self.crouch) * ease(11.);
        let look = (0.45 * felt.wanted + 0.6 * felt.steer).clamp(-0.6, 0.6);
        self.look += (look - self.look) * ease(6.);
        self.balance.step(
            &Ridden {
                velocity: felt.velocity,
                turn: stance(felt.forward, felt.lean),
                lean: felt.lean,
                wanted: felt.wanted,
                crank: self.crank,
                effort: self.effort,
                standing: 1.,
                loose: 1.,
                flying: felt.flying,
                held: 0.,
            },
            dt,
        );
    }

    pub fn frame(&self) -> RiderFrame {
        RiderFrame {
            sway: self.balance.sway(),
            rock: self.balance.rock(),
            crank: self.crank,
            effort: self.effort,
            crouch: self.crouch,
            look: self.look,
        }
    }
}

/// Lean that belongs to a bend of this steering at this speed.
pub(super) fn lean_for(steer: f32, speed: f32, wheelbase: f32) -> f32 {
    (speed * speed * steer.tan() / (wheelbase * G))
        .atan()
        .clamp(-0.75, 0.75)
}

/// Leg power behind a filmed movement: what gravity does not explain.
pub(super) fn filmed_pedal(before: Vec3, now: Vec3, forward: Vec3, dt: f32) -> f32 {
    let gain = (now.length() - before.length()) / dt;
    let need = gain + G * forward.y + 0.5;
    ((need - 0.3) / 1.6).clamp(0., 1.)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rolling(lean: f32, pedal: f32) -> Felt {
        Felt {
            velocity: Vec3::Z * 6.,
            forward: Vec3::Z,
            lean,
            wanted: lean,
            steer: 0.,
            pedal,
            bump: 0.,
            pump: 0.,
            flying: false,
        }
    }

    /// He pedals forwards, rocks the bike, and coasts through a hard bend on
    /// the outside foot.
    #[test]
    fn feet_do_what_a_rider_does() {
        let mut body = RiderBody::default();
        let mut most = 0f32;
        for _ in 0..480 {
            body.step(&rolling(0., 1.), 1. / 120.);
            most = most.max(body.frame().rock.abs());
        }
        assert!((0.05..0.2).contains(&most), "rock {most}");
        for lean in [0.5, -0.5] {
            for _ in 0..240 {
                body.step(&rolling(lean, 0.), 1. / 120.);
            }
            let frame = body.frame();
            assert!(frame.crank.sin() * lean.signum() > 0.99, "outside foot");
            assert!(frame.rock.abs() < 0.01);
        }
    }

    #[test]
    fn stands_as_the_bike_does() {
        let turn = stance(Vec3::Z, 0.4);
        assert!((turn * Vec3::Z - Vec3::Z).length() < 1e-5);
        // Right of +Z is -X.
        assert!((turn * Vec3::Y).x < -0.3);
    }
}
