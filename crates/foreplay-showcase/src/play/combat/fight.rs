//! Hand to hand: which blow to throw, where it has to land, and when.
//!
//! The rules (frame data, chains, stamina) stay in [`super::melee`]; the
//! movement is made on the spot by `foreplay_motion::combat` for the enemy who
//! is really there, and the body travels exactly as far as its feet step. The
//! hero plays the same [`Cue`] back (`play::hero::fight`).

use super::melee::{weapon_data, MoveId};
use super::weapons::DT;
use bevy_math::{Quat, Vec3};
use foreplay_motion::combat::{reach, Arms, Blow, Move, Stand, Target};
use std::sync::Arc;

/// Seconds the guard stays up after the last blow.
const READY: f32 = 3.0;

/// What the body does now.
#[derive(Clone, Debug)]
pub struct Cue {
    pub play: Arc<Move>,
    /// Seconds into it.
    pub time: f32,
    /// Where and which way it began.
    pub pos: Vec3,
    pub yaw: f32,
    /// Counts up with every new move.
    pub serial: u32,
    /// Seconds of standing ready (breathing).
    pub alive: f32,
    /// Only the guard: the legs may walk under it.
    pub guard: bool,
}

/// Feet of the body as drawn: the balls in the world and which way they point.
pub type Feet = [(Vec3, f32); 2];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Doing {
    /// Timed by the melee rules.
    Attack,
    Dodge,
    /// On its own clock.
    Hurt,
    Guard,
    Ready,
}

#[derive(Debug)]
pub struct Fighter {
    /// Set by the game every frame from the hero.
    pub feet: Option<Feet>,
    /// Size of the body against the 1.75 m the moves are written for.
    pub scale: f32,
    /// Ticks of wind-up, landing and recovery, when they are not the player's.
    pub pace: Option<[f32; 3]>,
    pub cue: Option<Cue>,
    doing: Doing,
    left_leads: bool,
    ready: f32,
    serial: u32,
}

impl Default for Fighter {
    fn default() -> Self {
        Self { feet: None, scale: 1.0, pace: None, cue: None, doing: Doing::Ready, left_leads: true, ready: 0.0, serial: 0 }
    }
}

/// The blow for a step of a chain. `n` counts moves, for variety; `far` is the
/// way to the target in body sizes, `left` where the last cut went.
fn choose(arms: Arms, id: MoveId, n: u32, far: Option<f32>, left: Option<bool>) -> (Blow, f32) {
    let pick = |v: &[(Blow, f32)]| v[(n.wrapping_mul(2_654_435_761) >> 16) as usize % v.len()];
    let cut = |angle: f32| Blow::Cut { angle };
    if arms != Arms::Fists {
        return match id {
            MoveId::Light1 if arms == Arms::Spear => pick(&[(Blow::Thrust, 1.25), (cut(-30.0), 1.3)]),
            MoveId::Light1 if arms == Arms::Dagger => pick(&[(cut(-35.0), 1.25), (Blow::Thrust, 1.2)]),
            MoveId::Light1 if arms == Arms::Hatchet => pick(&[(cut(-70.0), 1.35), (cut(-55.0), 1.35)]),
            MoveId::Light1 => pick(&[(cut(-45.0), 1.35), (cut(-30.0), 1.3), (cut(-65.0), 1.4)]),
            MoveId::Light2 if arms == Arms::Spear => pick(&[(Blow::Thrust, 1.2), (cut(-150.0), 1.3)]),
            MoveId::Light2 => pick(&[(cut(-150.0), 1.3), (cut(180.0), 1.25), (cut(-130.0), 1.35)]),
            MoveId::Light3 if arms == Arms::Hatchet => pick(&[(cut(-90.0), 1.35), (cut(-45.0), 1.25)]),
            MoveId::Light3 => pick(&[(Blow::Thrust, 1.2), (cut(0.0), 1.2), (cut(35.0), 1.2)]),
            // Someone further away is jumped at.
            MoveId::Heavy1 if arms.is_two_handed() && far.is_some_and(|d| d > reach(Blow::Leap, arms) - 0.15) => (Blow::Leap, 1.3),
            MoveId::Heavy1 if arms == Arms::Spear => pick(&[(Blow::Thrust, 1.25), (cut(-80.0), 1.35)]),
            MoveId::Heavy1 => pick(&[(cut(-90.0), 1.45), (cut(-75.0), 1.4)]),
            // Round again the way the blade is going already.
            MoveId::Heavy2 => (Blow::Spin { left: left.unwrap_or(n % 2 == 0) }, 1.2),
            MoveId::Riposte => (Blow::Thrust, 1.2),
        };
    }
    let close = far.is_some_and(|d| d < 0.7);
    match id {
        MoveId::Light1 => (Blow::Straight { lead: true }, 1.55),
        MoveId::Light2 => pick(&[(Blow::Straight { lead: false }, 1.55), (Blow::Straight { lead: false }, 1.2)]),
        MoveId::Light3 if close => pick(&[(Blow::Uppercut { lead: true }, 1.45), (Blow::Uppercut { lead: false }, 1.45), (Blow::Knee, 1.0)]),
        MoveId::Light3 => pick(&[(Blow::Hook { lead: true }, 1.55), (Blow::Hook { lead: true }, 1.15), (Blow::Overhand, 1.55)]),
        MoveId::Heavy1 if close => (Blow::Knee, 1.0),
        MoveId::Heavy1 => pick(&[(Blow::RoundKick, 1.2), (Blow::FrontKick, 1.1), (Blow::RoundKick, 0.55)]),
        MoveId::Heavy2 => pick(&[(Blow::RoundKick, 1.5), (Blow::SideKick, 1.1)]),
        MoveId::Riposte => (Blow::Uppercut { lead: false }, 1.5),
    }
}

/// An angle the short way round.
fn turned(a: f32) -> f32 {
    (a + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI
}

impl Fighter {
    fn begin(&mut self, doing: Doing, play: Move, pos: Vec3, yaw: f32) {
        self.serial = self.serial.wrapping_add(1);
        let alive = self.cue.as_ref().map_or(0.0, |c| c.alive);
        self.left_leads = play.ends_left;
        self.doing = doing;
        self.cue = Some(Cue { play: Arc::new(play), time: 0.0, pos, yaw, serial: self.serial, alive, guard: false });
    }

    /// The feet as the move's space sees them.
    fn stands(&self, pos: Vec3, yaw: f32) -> Option<[Stand; 2]> {
        let inv = Quat::from_rotation_y(-yaw);
        self.feet.map(|f| {
            f.map(|(p, y)| {
                let d = inv * (p - pos) / self.scale;
                let turn = turned(y - yaw);
                Stand { ball: Vec3::new(d.x, 0.025, d.z).clamp_length_max(0.7), yaw: turn.to_degrees().clamp(-80.0, 80.0) }
            })
        })
    }

    /// Throw `id` at `target` (its middle and half its width), or at the air
    /// ahead.
    pub fn attack(&mut self, arms: Arms, id: MoveId, pos: Vec3, yaw: f32, target: Option<(Vec3, f32)>) {
        let local = target.map(|(p, r)| {
            let d = Quat::from_rotation_y(-yaw) * (p - pos) / self.scale;
            Vec3::new(d.x, d.y, d.z - r / self.scale)
        });
        let (blow, high) = choose(arms, id, self.serial, local.map(|d| d.z), self.flow(arms).and_then(|c| c.play.goes_left()));
        let far = reach(blow, arms);
        // Without anyone there: a step and a blow at shoulder height or so.
        let mut to = Target::at(far + if arms == Arms::Fists { 0.12 } else { 0.35 }, high);
        if let Some(d) = local {
            to.ahead = d.z.clamp(far - 0.2, far + if arms == Arms::Fists { 0.28 } else { 0.55 });
            to.left = d.x.clamp(-0.15, 0.15);
            // Aim higher or lower at someone who is, as far as the blow goes.
            to.height = (high + (d.y - 1.1).clamp(-0.3, 0.3)).clamp(high - 0.25, high + 0.12);
        }
        let feet = self.stands(pos, yaw);
        // The next cut of a chain comes out of the last one, not the guard.
        let play = match self.flow(arms) {
            Some(c) => Move::after(&c.play, c.time, blow, to, turned(yaw - c.yaw).to_degrees(), feet),
            None => Move::new(blow, arms, to, self.left_leads, feet),
        };
        self.begin(Doing::Attack, play, pos, yaw);
    }

    /// The cut that is still on its way through, if the next can follow it.
    fn flow(&self, arms: Arms) -> Option<&Cue> {
        let c = self.cue.as_ref()?;
        (self.doing == Doing::Attack && arms != Arms::Fists && c.play.arms == arms && c.time >= c.play.through - 1e-3 && c.time < c.play.end).then_some(c)
    }

    pub fn dodge(&mut self, arms: Arms, pos: Vec3, yaw: f32, dir: Vec3, dist: f32) {
        let d = Quat::from_rotation_y(-yaw) * dir * dist / self.scale;
        let play = Move::new(Blow::Dodge { left: d.x, ahead: d.z }, arms, Target::at(0.0, 1.3), self.left_leads, self.stands(pos, yaw));
        self.begin(Doing::Dodge, play, pos, yaw);
    }

    /// Pushed `by` behind a block: a step on its own clock.
    pub fn dodge_back(&mut self, arms: Arms, pos: Vec3, yaw: f32, by: Vec3) {
        self.dodge(arms, pos, yaw, by.normalize_or_zero(), by.length());
        self.doing = Doing::Hurt;
        self.ready = READY;
    }

    /// Struck by something going `dir`, at world height `at`, 0..1 strong.
    pub fn hurt(&mut self, arms: Arms, pos: Vec3, yaw: f32, dir: Vec3, at: f32, power: f32) {
        let d = Quat::from_rotation_y(-yaw) * dir;
        let blow = Blow::Hurt { left: d.x, ahead: d.z, power: power.clamp(0.0, 1.0) };
        let play = Move::new(blow, arms, Target::at(0.0, ((at - pos.y) / self.scale).clamp(0.9, 1.6)), self.left_leads, self.stands(pos, yaw));
        self.begin(Doing::Hurt, play, pos, yaw);
        self.ready = READY;
    }

    /// A fighter whose blows take `pace` ticks to wind up, land and recover.
    pub fn paced(pace: [f32; 3]) -> Self {
        Self { pace: Some(pace), ..Self::default() }
    }

    /// Someone is close: the guard stays up.
    pub fn keep_ready(&mut self) {
        self.ready = READY;
    }

    /// Is a move under way that owns the legs?
    pub fn acting(&self) -> bool {
        self.cue.as_ref().is_some_and(|c| !c.guard)
    }

    /// One tick. `arms`: `None` = no hand to hand now. `swing`: the attack and
    /// its 120 Hz tick; `dodge`: how far through it is. Returns how far the
    /// body goes this tick and which way it must face.
    #[allow(clippy::too_many_arguments)]
    pub fn step(&mut self, arms: Option<Arms>, swing: Option<(MoveId, u32)>, dodge: Option<f32>, guarding: bool, frozen: bool, pos: Vec3, yaw: f32, speed: f32) -> (Vec3, Option<f32>) {
        let Some(arms) = arms else {
            self.cue = None;
            self.ready = 0.0;
            return (Vec3::ZERO, None);
        };
        self.ready = if swing.is_some() || dodge.is_some() || guarding { READY } else { (self.ready - DT).max(0.0) };
        // ---- what now?
        let over = match (self.doing, &self.cue) {
            (_, None) => true,
            (Doing::Attack, Some(c)) => swing.is_none() || c.play.arms != arms,
            (Doing::Dodge, _) => dodge.is_none(),
            (Doing::Hurt | Doing::Ready, Some(c)) => c.time >= c.play.end,
            (Doing::Guard, Some(c)) => !guarding && c.time >= c.play.end,
        };
        if guarding && (over || self.doing == Doing::Ready) {
            let play = Move::new(Blow::Block, arms, Target::at(0.0, 1.45), self.left_leads, self.stands(pos, yaw));
            self.begin(Doing::Guard, play, pos, yaw);
        } else if over {
            if self.ready <= 0.0 {
                self.cue = None;
                return (Vec3::ZERO, None);
            }
            // Stand ready; step round when the body has turned or drifted off
            // its feet.
            let off = self.cue.as_ref().map_or(f32::INFINITY, |c| {
                let turn = turned(c.yaw - yaw);
                let at = c.pos + Quat::from_rotation_y(c.yaw) * c.play.place(c.time) * self.scale;
                (at - pos).with_y(0.0).length() / 0.12 + turn.abs() / 0.4
            });
            if off > 1.0 || self.cue.as_ref().is_some_and(|c| c.play.arms != arms) || (self.doing == Doing::Guard && speed < 0.3) {
                let plan = foreplay_motion::combat::stance(arms, self.left_leads);
                let play = Move::ready(arms, self.left_leads, self.stands(pos, yaw).unwrap_or(plan));
                self.begin(Doing::Ready, play, pos, yaw);
            }
        }
        let doing = self.doing;
        let scale = self.scale;
        let Some(c) = &mut self.cue else { return (Vec3::ZERO, None) };
        // ---- the clock
        let was = c.time;
        c.alive += DT;
        c.time = match (doing, swing, dodge) {
            _ if frozen => was,
            (Doing::Attack, Some((id, tick)), _) => {
                let [up, on, back] = self.pace.unwrap_or_else(|| {
                    let s = weapon_data(arms, id).spec;
                    [s.startup_frames, s.active_frames, s.recovery_frames].map(|f| f as f32 * 2.0)
                });
                let t = tick as f32 + 1.0;
                c.play.beat(t / up, (t - up) / on, (t - up - on) / back)
            }
            (Doing::Dodge, _, Some(k)) => k * c.play.end,
            (Doing::Guard, ..) if guarding => (was + DT).min(0.5 * (c.play.hit + c.play.through)),
            _ => was + DT,
        };
        c.guard = matches!(doing, Doing::Ready | Doing::Guard) || c.time >= c.play.end;
        if c.guard && speed > 0.3 {
            // Walking under the guard: it goes along.
            (c.pos, c.yaw) = (pos, yaw);
            return (Vec3::ZERO, None);
        }
        // ---- the body goes where the feet take it
        let turn = Quat::from_rotation_y(c.yaw);
        let go = turn * (c.play.place(c.time) - c.play.place(was)) * scale;
        // Something in the way: the move is shifted, not the body.
        let off = (pos - (c.pos + turn * c.play.place(was) * scale)).with_y(0.0);
        c.pos += off * (6.0 * DT);
        c.pos.y = pos.y;
        (go, (!c.guard).then_some(c.yaw))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_chain_reaches_someone_two_metres_away_and_the_body_follows_its_feet() {
        for arms in Arms::ALL {
            let mut f = Fighter::default();
            let foe = Vec3::new(0.2, 1.2, match arms { Arms::Fists => 1.45, Arms::Dagger => 1.55, Arms::Spear => 2.2, _ => 2.0 });
            let mut pos = Vec3::ZERO;
            for id in [MoveId::Light1, MoveId::Light2, MoveId::Light3, MoveId::Heavy2] {
                let yaw = (foe.x - pos.x).atan2(foe.z - pos.z);
                f.attack(arms, id, pos, yaw, Some((foe, 0.2)));
                let s = weapon_data(arms, id).spec;
                let mut tick = 0;
                while tick < (s.startup_frames + s.active_frames + s.recovery_frames) as u32 * 2 {
                    let (go, face) = f.step(Some(arms), Some((id, tick)), None, false, false, pos, yaw, 0.0);
                    pos += go;
                    assert!(face == Some(yaw) || f.cue.as_ref().is_some_and(|c| c.time >= c.play.end));
                    tick += 1;
                }
                let c = f.cue.as_ref().unwrap();
                assert!((c.time - c.play.end).abs() < 1e-3, "{id:?} ends with its recovery");
                let at = c.pos + Quat::from_rotation_y(c.yaw) * c.play.place(c.time);
                assert!((at - pos).with_y(0.0).length() < 0.02);
            }
            let gap = (foe - pos).with_y(0.0).length();
            assert!(gap > 0.35 && gap < 1.9, "{arms:?} stands {gap} m from them");
        }
    }

    #[test]
    fn the_guard_goes_down_after_a_while() {
        let mut f = Fighter::default();
        f.dodge(Arms::Blade, Vec3::ZERO, 0.0, Vec3::X, 1.8);
        for k in 0..60 {
            f.step(Some(Arms::Blade), None, Some(k as f32 / 60.0), false, false, Vec3::ZERO, 0.0, 0.0);
        }
        f.step(Some(Arms::Blade), None, None, false, false, Vec3::ZERO, 0.0, 0.0);
        assert!(f.cue.as_ref().is_some_and(|c| c.guard));
        for _ in 0..(READY / DT) as usize + 2 {
            f.step(Some(Arms::Blade), None, None, false, false, Vec3::ZERO, 0.0, 0.0);
        }
        assert!(f.cue.is_none());
    }
}
