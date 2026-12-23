//! Swimming, diving and the surfboard hand-off.
//!
//! Mirrors the swim branch of `Expedition::simulate`
//! (foreplay-physics/src/expedition.rs: swim when the water is >= 1.25 m deep
//! and over the chest, oxygen budget, sprint-swim) and `SwimController::step`
//! (foreplay-physics/src/parkour_climb.rs: surface / dive modes, buoyancy,
//! linear + quadratic water drag). The body floats with the head out on the
//! live wave surface and drifts with the water's flow (waves, river current).

use super::{Avatar, AvatarEvent, AvatarInput, Pressed};
use crate::math::{approach_exp, wrap_pi, xz};
use crate::surf::{SurfBoard, SurfEvent, SurfInput, SurfState};
use crate::{AvatarMode, WorldQuery};
use bevy_math::{Vec2, Vec3};

/// Feet below the surface when floating (head and shoulders out).
const FLOAT_DEPTH: f32 = 1.42;
const WADE_OUT_DEPTH: f32 = 1.15;

impl Avatar {
    pub(crate) fn step_swim(
        &mut self,
        inp: &AvatarInput,
        pr: Pressed,
        world: &dyn WorldQuery,
        t: f32,
        dt: f32,
    ) {
        let tu = self.tuning;
        let probe = self.pos + Vec3::Y * 0.9;
        let Some(ws) = world
            .water_at(probe, t)
            .or_else(|| world.water_at(self.pos + Vec3::Y * 1.6, t))
        else {
            // the water is gone (ran up a beach, tunnel air pocket)
            self.grounded = false;
            self.set_mode(AvatarMode::Air);
            return;
        };
        let floor = world.ground_below(self.pos + Vec3::Y * 0.05);
        let depth = ws.height - floor;
        let float_y = ws.height - FLOAT_DEPTH;

        // wade out where it gets shallow
        if depth < WADE_OUT_DEPTH && self.pos.y <= floor + 0.3 {
            self.pos.y = floor;
            self.vel.y = 0.0;
            self.grounded = true;
            self.set_mode(AvatarMode::Walk);
            return;
        }

        // paddle out on the board (sea only: waves or open water)
        if pr.surf && self.mode == AvatarMode::Swim && depth > 1.6 {
            let b = self.board.take().map_or_else(
                || SurfBoard::new(self.pos, self.yaw, world, t),
                |mut b| {
                    b.pos = Vec3::new(self.pos.x, ws.height, self.pos.z);
                    b.yaw = self.yaw;
                    b.remount();
                    b
                },
            );
            self.pos = b.rider_feet();
            self.board = Some(b);
            self.vel = Vec3::ZERO;
            self.emit(AvatarEvent::PaddleOut);
            self.set_mode(AvatarMode::Paddle);
            return;
        }

        let sprint = inp.sprint && self.stamina > 0.05 && inp.mv.length_squared() > 0.04;
        if sprint {
            self.stamina_over_time(-0.12, dt);
        } else {
            self.stamina_over_time(0.2, dt);
        }

        if self.mode == AvatarMode::Swim {
            self.breath = (self.breath + 8.0 * dt).min(tu.breath_max);
            if pr.crouch && depth > 2.2 {
                self.emit(AvatarEvent::Dived);
                self.vel.y = -1.6;
                self.set_mode(AvatarMode::Dive);
            }
        } else {
            self.breath -= dt;
            if self.breath <= 0.0 {
                if self.breath > -dt * 1.5 {
                    self.emit(AvatarEvent::OutOfBreath);
                }
                self.health -= 12.0 * dt;
            }
            // surface when rising past the float line
            if self.pos.y >= float_y - 0.05 && self.vel.y >= -0.1 && !inp.crouch {
                self.emit(AvatarEvent::Surfaced);
                self.set_mode(AvatarMode::Swim);
            }
        }

        // horizontal: relax to the stroke velocity plus the water's own flow
        let speed = if self.mode == AvatarMode::Dive {
            tu.dive_speed * if sprint { 1.4 } else { 1.0 }
        } else if sprint {
            tu.swim_sprint
        } else {
            tu.swim
        };
        let target = inp.mv * speed + ws.flow;
        let hv = xz(self.vel);
        let k = 1.0 - (-2.6 * dt).exp();
        let hv = hv + (target - hv) * k;
        self.vel.x = hv.x;
        self.vel.z = hv.y;
        if let Some(d) = inp.mv.try_normalize() {
            self.turn_towards(d, 4.0, dt);
        }

        // vertical: buoyancy spring on the surface, or 3D diving
        if self.mode == AvatarMode::Swim {
            let ay = 28.0 * (float_y - self.pos.y) - 7.5 * self.vel.y;
            self.vel.y += ay * dt;
        } else {
            let want = if inp.jump {
                1.4
            } else if inp.crouch {
                -1.4
            } else {
                0.25 // slightly positive buoyancy: drift up
            };
            self.vel.y = approach_exp(self.vel.y, want, 2.0, dt);
        }
        let _ = self.move_xz(world, hv * dt, 0.6);
        self.pos.y += self.vel.y * dt;
        let floor = world.ground_below(self.pos + Vec3::Y * 0.6);
        if self.pos.y < floor {
            self.pos.y = floor;
            self.vel.y = self.vel.y.max(0.0);
        }
        // climb out onto a pier / pool edge: jump at a ledge just above the water
        if self.mode == AvatarMode::Swim
            && pr.jump
            && let Some(dir) = inp.mv.try_normalize()
        {
            // Onto something level, or it slides straight back in.
            let near = xz(self.pos) + dir * (tu.radius + 0.5);
            let p = [0.0, 0.35, 0.7]
                .map(|on| near + dir * on)
                .into_iter()
                .find(|p| world.normal(p.x, p.y).y > 0.8)
                .unwrap_or(near);
            let top = world.ground_below(Vec3::new(p.x, ws.height + 1.3, p.y));
            if top > ws.height - 0.3
                && top < ws.height + 1.3
                && !world.blocked(Vec3::new(p.x, top + 0.1, p.y), tu.radius * 0.8)
            {
                self.turn_towards(dir, 100.0, 1.0);
                self.start_mantle(world, Vec3::new(p.x, top, p.y), 0.6, 1.0);
                self.set_mode(AvatarMode::Walk);
                self.emit(AvatarEvent::LedgeMantle);
            }
        }
        self.grounded = false;
        self.lean = Vec2::new(
            0.0,
            if self.mode == AvatarMode::Dive {
                (-self.vel.y * 0.4).clamp(-0.8, 0.8)
            } else {
                0.0
            },
        );
    }

    pub(crate) fn step_board(
        &mut self,
        inp: &AvatarInput,
        pr: Pressed,
        world: &dyn WorldQuery,
        t: f32,
        _dt: f32,
    ) {
        let Some(mut b) = self.board.take() else {
            self.set_mode(AvatarMode::Swim);
            return;
        };
        // stick points where the rider wants to go
        let (steer, paddle) = match inp.mv.try_normalize() {
            Some(d) => {
                let err = wrap_pi(d.x.atan2(d.y) - b.yaw);
                (
                    (-err * 1.8).clamp(-1.0, 1.0),
                    inp.mv.length() * err.cos().max(0.0),
                )
            }
            None => (0.0, 0.0),
        };
        // step off the board in calm water
        if pr.surf && b.state == SurfState::Paddle && !b.caught() {
            self.pos = b.pos - Vec3::Y * FLOAT_DEPTH;
            self.vel = b.vel;
            self.board = Some(b);
            self.set_mode(AvatarMode::Swim);
            return;
        }
        let si = SurfInput {
            steer,
            paddle,
            pop: pr.surf || pr.jump,
            pump: pr.pump || (inp.sprint && !self.prev.sprint),
            tuck: inp.crouch,
        };
        let ev = b.step_120hz(&si, world, t);
        match ev {
            Some(SurfEvent::PopUp) => self.emit(AvatarEvent::PopUp),
            Some(SurfEvent::Wipeout) => self.emit(AvatarEvent::Wipeout),
            Some(SurfEvent::CleanLanding { .. }) => self.emit(AvatarEvent::CleanLanding),
            _ => {}
        }
        self.pos = b.rider_feet();
        self.vel = b.vel;
        self.yaw = b.yaw;
        self.lean = Vec2::new(b.roll, b.pitch);
        match b.state {
            SurfState::Paddle => self.set_mode(AvatarMode::Paddle),
            SurfState::PopUp | SurfState::Ride | SurfState::Air => self.set_mode(AvatarMode::Surf),
            SurfState::Wipeout => self.set_mode(AvatarMode::Wipeout),
            SurfState::Beached => {
                // run up the beach: step off and walk (board under the arm)
                self.pos.y = world.ground_below(self.pos + Vec3::Y * 0.5);
                self.vel = Vec3::new(b.vel.x, 0.0, b.vel.z) * 0.4;
                self.grounded = true;
                self.board = None;
                self.set_mode(AvatarMode::Walk);
                return;
            }
        }
        self.board = Some(b);
    }

    /// Tumbling in the whitewater, then back to swimming with the board on the leash.
    pub(crate) fn step_board_wipeout(
        &mut self,
        inp: &AvatarInput,
        world: &dyn WorldQuery,
        t: f32,
        dt: f32,
    ) {
        if let Some(b) = &mut self.board {
            let _ = b.step_120hz(&SurfInput::default(), world, t);
        }
        let ws = world.water_at(self.pos + Vec3::Y * 0.9, t);
        let (flow, surf) = ws.map_or((Vec2::ZERO, self.pos.y + FLOAT_DEPTH), |w| {
            (w.flow, w.height)
        });
        // held under for a moment, dragged by the whitewater
        let under = surf - FLOAT_DEPTH - 0.9;
        self.vel.y = approach_exp(self.vel.y, (under - self.pos.y) * 2.0, 3.0, dt);
        let hv = xz(self.vel);
        let hv = hv + (flow * 0.8 - hv) * (1.0 - (-2.0 * dt).exp());
        self.vel.x = hv.x;
        self.vel.z = hv.y;
        let _ = self.move_xz(world, hv * dt, 0.6);
        self.pos.y += self.vel.y * dt;
        let floor = world.ground_below(self.pos + Vec3::Y * 0.5);
        self.pos.y = self.pos.y.max(floor);
        self.breath -= dt;
        if self.mode_time > 1.8 || (inp.jump && self.mode_time > 0.8) {
            if let Some(b) = &mut self.board {
                b.pos = Vec3::new(self.pos.x, surf, self.pos.z);
                b.state = SurfState::Wipeout;
            }
            self.set_mode(AvatarMode::Swim);
            self.emit(AvatarEvent::Surfaced);
        }
    }
}
