// SPDX-License-Identifier: MPL-2.0
//! Somebody with a body of their own puts the ball they rolled on top of another: they step up to it,
//! lift it before the belly, carry it over and set it there.
use super::folk::Actor;
use super::mason::{Way, flat, there};
use super::roller::Roller;
use bevy_math::{Quat, Vec2, Vec3};
use foreplay_motion::snowball::Order;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Step {
    Fetch,
    Lift,
    Bring,
    Set,
}
#[derive(Debug)]
pub struct Stacker {
    step: Step,
    /// seconds in this step
    t: f32,
    /// where the middle of the ball goes
    pub goal: Vec3,
    /// where they stand for that, and which way they look
    from: Option<(Vec2, f32)>,
    /// how the ball lies in the hands
    held: Option<Quat>,
}
/// What became of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Now {
    Busy,
    /// it lies on top
    Done,
    /// it is out of their hands before that
    Lost,
}
impl Stacker {
    pub fn new(goal: Vec3) -> Stacker {
        Stacker { step: Step::Fetch, t: 0.0, goal, from: None, held: None }
    }
    /// Before they take their step: what they are told, and which way they go.
    pub fn leads(&mut self, ball: &Roller, you: &mut Actor) -> Way {
        let size = you.me.build().size;
        let at = flat(you.me.legs.place().0);
        // The nearest place from where the arms reach: over a ball at the feet, or before the pile.
        let (what, ahead) = match self.step {
            Step::Fetch | Step::Lift => (flat(ball.p), 0.26 + ball.r),
            Step::Bring | Step::Set => (flat(self.goal), 0.62 * size),
        };
        let to = *self.from.get_or_insert_with(|| {
            let d = (what - at).normalize_or(Vec2::Y);
            (what - d * ahead, d.x.atan2(d.y))
        });
        match self.step {
            // Bent over it with the hands on it: down round it from there, in one go.
            Step::Fetch if self.t == 0.0 && you.me.pushes().is_some() && (to.0 - at).length() < 0.25 => {
                you.me.order(Order::Lift);
                self.begin(Step::Lift);
            }
            Step::Fetch if self.t == 0.0 => you.me.order(Order::Rise),
            Step::Fetch if you.me.free() && there(you, to) => {
                you.me.order(Order::Lift);
                self.begin(Step::Lift);
            }
            Step::Bring if there(you, to) => {
                you.me.order(Order::Set(self.goal));
                self.begin(Step::Set);
            }
            _ => {}
        }
        let d = to.0 - at;
        let l = d.length();
        let go = if l < 0.05 { Vec2::ZERO } else { d / l * (2.2 * l).min(0.75 * size) };
        Way { go, face: to.1, stoops: 0.0 }
    }
    /// After it: the ball goes with their hands.
    pub fn follows(&mut self, ball: &mut Roller, you: &Actor, dt: f32) -> Now {
        self.t += dt;
        if let Some(l) = you.now.load {
            let lies = *self.held.get_or_insert(l.turn.inverse() * ball.q);
            (ball.p, ball.q) = (l.at, (l.turn * lies).normalize());
        }
        match (self.step, you.now.load) {
            (Step::Lift, Some(_)) if you.me.free() => {
                self.from = None;
                self.begin(Step::Bring);
            }
            (Step::Set, None) if self.t > 0.5 => {
                ball.p = self.goal;
                return Now::Done;
            }
            (Step::Bring, None) => return Now::Lost,
            (Step::Lift, None) if self.t > 6.0 => return Now::Lost,
            _ => {}
        }
        Now::Busy
    }
    fn begin(&mut self, step: Step) {
        (self.step, self.t) = (step, 0.0);
    }
}
