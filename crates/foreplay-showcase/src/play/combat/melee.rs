//! Third-person melee: light / heavy combo chains with frame data, input
//! buffering and cancel windows, dodge with invulnerability frames, guard and
//! perfect-deflect parry, hit-stop and stagger.
//!
//! Frame data is authored as `foreplay_abilities::fighter3d::MoveFrameSpec`
//! (60 Hz frames, doubled to the 120 Hz simulation); guard/deflect/posture use
//! `foreplay_abilities::duel::{DuelState, PostureState}` owned by the combat
//! layer, hit-stop comes from `duel::SharpnessAndHitlag`.

use bevy_math::{Vec2, Vec3};
use foreplay_abilities::fighter3d::{AttackHeight, MoveFrameSpec};
use foreplay_motion::combat::Arms;

/// A melee move of the player's blade.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoveId {
    Light1,
    Light2,
    Light3,
    Heavy1,
    Heavy2,
    /// Riposte on a posture-broken enemy.
    Riposte,
}

impl MoveId {
    pub fn is_heavy(self) -> bool {
        matches!(self, MoveId::Heavy1 | MoveId::Heavy2)
    }
    /// `AnimState::action_id`: 1 light, 2 heavy (riposte plays heavy).
    pub fn anim_id(self) -> u8 {
        if self.is_heavy() || self == MoveId::Riposte { 2 } else { 1 }
    }
}

/// Per-move data on top of the fighter frame spec.
#[derive(Clone, Debug)]
pub struct MoveData {
    pub spec: MoveFrameSpec,
    /// Half-angle of the swing arc in front of the hero (degrees).
    pub arc_deg: f32,
    /// Forward lunge over startup + active (metres).
    pub lunge_m: f32,
    pub stamina: f64,
    pub posture_damage: f64,
    pub poise_damage: f64,
    /// Monster-hunter style motion value (hit-stop + damage scale).
    pub motion_value: f64,
    /// Fraction of recovery after which the next buffered move may start.
    pub cancel_frac: f32,
}

fn mv(id: &str, startup: u16, active: u16, recovery: u16, damage: f64, reach: f32, hitstop: u16) -> MoveFrameSpec {
    MoveFrameSpec {
        id: id.into(),
        input_notation: id.into(),
        height: AttackHeight::Mid,
        startup_frames: startup,
        active_frames: active,
        recovery_frames: recovery,
        damage,
        reach_m: reach,
        hitstop_frames: hitstop,
        pushback_distance: 0.45,
        ..MoveFrameSpec::default()
    }
}

pub fn move_data(id: MoveId) -> MoveData {
    match id {
        MoveId::Light1 => MoveData { spec: mv("light_1", 13, 6, 17, 22.0, 2.3, 3), arc_deg: 65.0, lunge_m: 0.55, stamina: 11.0, posture_damage: 14.0, poise_damage: 14.0, motion_value: 0.7, cancel_frac: 0.35 },
        MoveId::Light2 => MoveData { spec: mv("light_2", 13, 6, 18, 25.0, 2.35, 3), arc_deg: 70.0, lunge_m: 0.6, stamina: 11.0, posture_damage: 16.0, poise_damage: 16.0, motion_value: 0.75, cancel_frac: 0.35 },
        MoveId::Light3 => MoveData { spec: mv("light_3", 15, 6, 24, 36.0, 2.6, 5), arc_deg: 110.0, lunge_m: 0.9, stamina: 15.0, posture_damage: 26.0, poise_damage: 30.0, motion_value: 1.0, cancel_frac: 0.6 },
        MoveId::Heavy1 => MoveData { spec: mv("heavy_1", 22, 7, 28, 55.0, 2.7, 6), arc_deg: 80.0, lunge_m: 1.1, stamina: 24.0, posture_damage: 40.0, poise_damage: 55.0, motion_value: 1.4, cancel_frac: 0.5 },
        MoveId::Heavy2 => MoveData { spec: mv("heavy_2", 22, 8, 32, 70.0, 2.9, 8), arc_deg: 150.0, lunge_m: 1.3, stamina: 28.0, posture_damage: 55.0, poise_damage: 70.0, motion_value: 1.7, cancel_frac: 0.7 },
        MoveId::Riposte => MoveData { spec: mv("riposte", 14, 5, 28, 120.0, 2.4, 10), arc_deg: 50.0, lunge_m: 0.8, stamina: 0.0, posture_damage: 0.0, poise_damage: 90.0, motion_value: 2.0, cancel_frac: 1.0 },
    }
}

/// [`move_data`] (a one-handed blade) for what is in the hands: fists are
/// quick, short and light, a great sword slow, long and heavy.
pub fn weapon_data(arms: Arms, id: MoveId) -> MoveData {
    let mut d = move_data(id);
    let (time, reach, hurt) = match arms {
        Arms::Fists => (0.8, -0.65, 0.5),
        Arms::Blade => (1.0, 0.0, 1.0),
        Arms::Great => (1.4, 0.35, 1.6),
        Arms::Dual => (0.88, -0.08, 0.92),
        Arms::Staff => (1.08, 0.16, 0.95),
        Arms::Spear => (1.16, 0.38, 1.15),
        Arms::Dagger => (0.72, -0.38, 0.72),
        Arms::Hatchet => (1.05, -0.22, 1.25),
    };
    // Once round, or up in the air, takes its time.
    let windup = match (arms, id) {
        (Arms::Great, MoveId::Heavy1) => 1.25,
        (Arms::Great, MoveId::Heavy2) => 1.45,
        (Arms::Spear, MoveId::Heavy1) => 1.15,
        (Arms::Spear | Arms::Staff | Arms::Hatchet, MoveId::Heavy2) => 1.3,
        (Arms::Blade | Arms::Dual, MoveId::Heavy2) => 1.25,
        _ => 1.0,
    };
    let s = &mut d.spec;
    for f in [&mut s.startup_frames, &mut s.recovery_frames] {
        *f = (*f as f32 * time).round() as u16;
    }
    s.startup_frames = (s.startup_frames as f32 * windup).round() as u16;
    s.reach_m += reach;
    s.damage *= hurt;
    d.stamina *= 0.5 + 0.5 * hurt;
    d.posture_damage *= hurt;
    d.poise_damage *= hurt;
    d
}

/// What strikes a hard thing: its width (m), the work in it (J) and the mass behind it (kg). A
/// punch has some 40 J, a hard kick or a swung bat 100 to 150, a two-handed swing twice that.
pub fn weight_of(arms: Arms, heavy: bool) -> (f32, f32, f32) {
    match (arms, heavy) {
        (Arms::Fists, false) => (0.05, 40.0, 3.0),
        (Arms::Fists, true) => (0.09, 110.0, 10.0),
        (Arms::Blade, false) => (0.04, 60.0, 1.5),
        (Arms::Blade, true) => (0.05, 140.0, 2.0),
        (Arms::Great, false) => (0.06, 160.0, 3.0),
        (Arms::Great, true) => (0.07, 320.0, 4.0),
        (Arms::Dual, false) => (0.04, 55.0, 1.3),
        (Arms::Dual, true) => (0.05, 130.0, 1.9),
        (Arms::Staff, false) => (0.05, 95.0, 2.2),
        (Arms::Staff, true) => (0.06, 190.0, 2.8),
        (Arms::Spear, false) => (0.04, 110.0, 2.4),
        (Arms::Spear, true) => (0.05, 220.0, 3.0),
        (Arms::Dagger, false) => (0.025, 32.0, 0.7),
        (Arms::Dagger, true) => (0.03, 70.0, 1.0),
        (Arms::Hatchet, false) => (0.055, 105.0, 2.1),
        (Arms::Hatchet, true) => (0.065, 210.0, 2.7),
    }
}

/// 120 Hz ticks of one move phase (frame specs are 60 Hz).
fn t120(frames: u16) -> u32 {
    frames as u32 * 2
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Press {
    Light,
    Heavy,
    Dodge,
}

#[derive(Clone, Debug, PartialEq)]
pub enum MeleeState {
    Idle,
    Attack { id: MoveId, tick: u32 },
    Dodge { tick: u32, dir: Vec3, dist: f32 },
    /// Hit-stun / guard-break: no input until it runs out.
    Stagger { left: u32, total: u32 },
}

/// The active hit window of a swing this tick (resolved by the combat layer).
#[derive(Clone, Copy, Debug)]
pub struct SwingQuery {
    pub id: MoveId,
    pub reach: f32,
    pub arc_deg: f32,
    /// Index of this swing (so each enemy is hit once per swing).
    pub serial: u32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct MeleeTick {
    pub swing: Option<SwingQuery>,
    /// Displacement to apply to the hero this tick (lunges, dodges).
    pub root_motion: Vec3,
    /// (action_id, progress) for `AnimState`.
    pub anim: Option<(u8, f32)>,
    pub invulnerable: bool,
    /// A move started this tick (stamina already paid).
    pub started: Option<MoveId>,
    pub dodged: bool,
}

pub const DODGE_TICKS: u32 = 56;
/// How far a dodge goes: one long step for each foot, metres.
pub const DODGE_M: f32 = 1.9;
pub const DODGE_IFRAMES: (u32, u32) = (3, 30);
pub const DODGE_STAMINA: f64 = 20.0;
/// After a chain's recovery ends, how long a press still continues it.
pub const CHAIN_GRACE: u32 = 30;
/// A press is remembered this long while it cannot be executed yet.
pub const BUFFER_TICKS: u32 = 24;

#[derive(Clone, Debug)]
pub struct MeleeRig {
    pub state: MeleeState,
    /// The move that comes next in each chain, and how long that stays valid.
    pub last_move: Option<MoveId>,
    pub chain_left: u32,
    buffer: Option<(Press, u32)>,
    pub hit_stop: u32,
    pub serial: u32,
    /// What is in the hands.
    pub arms: Arms,
}

impl Default for MeleeRig {
    fn default() -> Self {
        Self { state: MeleeState::Idle, last_move: None, chain_left: 0, buffer: None, hit_stop: 0, serial: 0, arms: Arms::Blade }
    }
}

/// Smooth dodge displacement profile: fast out, soft landing.
fn dodge_curve(u: f32) -> f32 {
    let u = u.clamp(0.0, 1.0);
    1.0 - (1.0 - u).powf(2.4)
}

impl MeleeRig {
    pub fn busy(&self) -> bool {
        !matches!(self.state, MeleeState::Idle)
    }

    pub fn attacking(&self) -> Option<(MoveId, u32)> {
        match self.state {
            MeleeState::Attack { id, tick } => Some((id, tick)),
            _ => None,
        }
    }

    /// Freeze the swing for `ticks` (hit-stop on contact).
    pub fn apply_hit_stop(&mut self, ticks: u32) {
        self.hit_stop = self.hit_stop.max(ticks);
    }

    /// Interrupt everything with a stagger of `ticks`.
    pub fn stagger(&mut self, ticks: u32) {
        if ticks > 0 {
            self.state = MeleeState::Stagger { left: ticks, total: ticks };
            self.buffer = None;
            self.chain_left = 0;
            self.last_move = None;
        }
    }

    fn next_in_chain(&self, press: Press) -> MoveId {
        let chain = self.chain_left > 0 || matches!(self.state, MeleeState::Attack { .. });
        match (press, if chain { self.last_move } else { None }) {
            (Press::Light, Some(MoveId::Light1)) => MoveId::Light2,
            (Press::Light, Some(MoveId::Light2)) => MoveId::Light3,
            (Press::Light, _) => MoveId::Light1,
            // heavy after any light or the first heavy continues to the big finisher
            (Press::Heavy, Some(MoveId::Heavy1 | MoveId::Light2 | MoveId::Light3)) => MoveId::Heavy2,
            (Press::Heavy, _) => MoveId::Heavy1,
            (Press::Dodge, _) => MoveId::Light1,
        }
    }

    /// Can a new action start now (idle, or past the current move's cancel point)?
    fn can_act(&self, press: Press) -> bool {
        match &self.state {
            MeleeState::Idle => true,
            MeleeState::Attack { id, tick } => {
                let d = weapon_data(self.arms, *id);
                let s = &d.spec;
                let rec_start = t120(s.startup_frames + s.active_frames);
                let cancel = rec_start + (t120(s.recovery_frames) as f32 * d.cancel_frac) as u32;
                match press {
                    // dodge cancels any recovery
                    Press::Dodge => *tick >= rec_start,
                    _ => *tick >= cancel,
                }
            }
            MeleeState::Dodge { tick, .. } => *tick >= DODGE_TICKS - 8,
            MeleeState::Stagger { .. } => false,
        }
    }

    /// One 120 Hz step. `facing` is the hero's unit forward (xz), `move_dir`
    /// the world stick direction (zero when idle). `riposte_ready` turns the
    /// next light press into a riposte. `spend` pays stamina (false = denied).
    #[allow(clippy::too_many_arguments)]
    pub fn tick(&mut self, press: Option<Press>, facing: Vec3, move_dir: Vec3, riposte_ready: bool, spend: &mut dyn FnMut(f64) -> bool) -> MeleeTick {
        let mut out = MeleeTick::default();
        if let Some(p) = press {
            self.buffer = Some((p, BUFFER_TICKS));
        }
        if self.hit_stop > 0 {
            self.hit_stop -= 1;
            if let MeleeState::Attack { id, tick } = self.state {
                out.anim = Some((id.anim_id(), self.progress(id, tick)));
            }
            return out;
        }
        // start a buffered action if allowed
        if let Some((p, _)) = self.buffer
            && self.can_act(p)
        {
            self.buffer = None;
            match p {
                Press::Dodge => {
                    if spend(DODGE_STAMINA) {
                        let dir = if move_dir.length_squared() > 0.04 { move_dir.normalize() } else { -facing };
                        self.state = MeleeState::Dodge { tick: 0, dir, dist: DODGE_M };
                        out.dodged = true;
                    }
                }
                _ => {
                    let id = if riposte_ready && p == Press::Light { MoveId::Riposte } else { self.next_in_chain(p) };
                    if spend(weapon_data(self.arms, id).stamina) {
                        self.state = MeleeState::Attack { id, tick: 0 };
                        self.last_move = Some(id);
                        self.serial = self.serial.wrapping_add(1);
                        out.started = Some(id);
                    }
                }
            }
        }
        if let Some((_, left)) = &mut self.buffer {
            *left = left.saturating_sub(1);
            if *left == 0 {
                self.buffer = None;
            }
        }
        match &mut self.state {
            MeleeState::Idle => {
                self.chain_left = self.chain_left.saturating_sub(1);
                if self.chain_left == 0 {
                    self.last_move = None;
                }
            }
            MeleeState::Attack { id, tick } => {
                let (id, t) = (*id, *tick);
                let d = weapon_data(self.arms, id);
                let s = &d.spec;
                let (su, ac, rc) = (t120(s.startup_frames), t120(s.active_frames), t120(s.recovery_frames));
                // lunge distributed over startup + active with an ease-out
                let lunge_ticks = (su + ac) as f32;
                if (t as f32) < lunge_ticks {
                    let a = dodge_curve(t as f32 / lunge_ticks);
                    let b = dodge_curve((t + 1) as f32 / lunge_ticks);
                    out.root_motion = facing * d.lunge_m * (b - a);
                }
                if t >= su && t < su + ac {
                    out.swing = Some(SwingQuery { id, reach: s.reach_m, arc_deg: d.arc_deg, serial: self.serial });
                }
                out.anim = Some((id.anim_id(), self.progress(id, t)));
                if t + 1 >= su + ac + rc {
                    self.state = MeleeState::Idle;
                    self.chain_left = CHAIN_GRACE;
                } else {
                    self.state = MeleeState::Attack { id, tick: t + 1 };
                }
            }
            MeleeState::Dodge { tick, dir, dist } => {
                let t = *tick;
                let a = dodge_curve(t as f32 / DODGE_TICKS as f32);
                let b = dodge_curve((t + 1) as f32 / DODGE_TICKS as f32);
                out.root_motion = *dir * *dist * (b - a);
                out.invulnerable = t >= DODGE_IFRAMES.0 && t < DODGE_IFRAMES.1;
                out.anim = Some((3, (t as f32 + 1.0) / DODGE_TICKS as f32));
                if t + 1 >= DODGE_TICKS {
                    self.state = MeleeState::Idle;
                    // a dodge keeps the chain alive (dodge-attack)
                    self.chain_left = CHAIN_GRACE;
                } else {
                    *tick = t + 1;
                }
            }
            MeleeState::Stagger { left, .. } => {
                *left -= 1;
                if *left == 0 {
                    self.state = MeleeState::Idle;
                }
            }
        }
        out
    }

    fn progress(&self, id: MoveId, tick: u32) -> f32 {
        let s = weapon_data(self.arms, id).spec;
        (tick as f32 / t120(s.startup_frames + s.active_frames + s.recovery_frames) as f32).clamp(0.0, 1.0)
    }
}

/// Is `p` inside the swing arc of a hero at `origin` facing `facing`?
pub fn in_arc(origin: Vec3, facing: Vec3, p: Vec3, reach: f32, arc_deg: f32, radius: f32) -> bool {
    let d = Vec2::new(p.x - origin.x, p.z - origin.z);
    let dist = d.length();
    if dist > reach + radius || (p.y - origin.y).abs() > 2.2 {
        return false;
    }
    if dist < radius + 0.3 {
        return true;
    }
    let f = Vec2::new(facing.x, facing.z).normalize_or(Vec2::Y);
    let ang = (d / dist).dot(f).clamp(-1.0, 1.0).acos().to_degrees();
    // the target's radius widens the arc a little at close range
    ang <= arc_deg + (radius / dist).atan().to_degrees()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(rig: &mut MeleeRig, press: Option<Press>, n: u32) -> Vec<MeleeTick> {
        let mut out = Vec::new();
        let mut first = press;
        for _ in 0..n {
            out.push(rig.tick(first.take(), Vec3::Z, Vec3::ZERO, false, &mut |_| true));
        }
        out
    }

    fn total(id: MoveId) -> u32 {
        let s = move_data(id).spec;
        t120(s.startup_frames + s.active_frames + s.recovery_frames)
    }

    #[test]
    fn light_chain_follows_buffered_presses_at_cancel_point() {
        let mut rig = MeleeRig::default();
        let t = run(&mut rig, Some(Press::Light), 4);
        assert_eq!(t[0].started, Some(MoveId::Light1));
        // press again during startup: it is buffered, not executed early
        let t = run(&mut rig, Some(Press::Light), 10);
        assert!(t.iter().all(|x| x.started.is_none()));
        assert!(matches!(rig.state, MeleeState::Attack { id: MoveId::Light1, .. }));
        // ... the buffer expires after BUFFER_TICKS, so press again in recovery
        let s = move_data(MoveId::Light1).spec;
        let until_cancel = t120(s.startup_frames + s.active_frames) + (t120(s.recovery_frames) as f32 * 0.35) as u32 - 14;
        run(&mut rig, None, until_cancel - 4);
        let t = run(&mut rig, Some(Press::Light), 12);
        let started: Vec<_> = t.iter().filter_map(|x| x.started).collect();
        assert_eq!(started, vec![MoveId::Light2]);
        // third press continues to the finisher
        run(&mut rig, None, total(MoveId::Light2) - 20);
        let t = run(&mut rig, Some(Press::Light), 20);
        assert_eq!(t.iter().filter_map(|x| x.started).collect::<Vec<_>>(), vec![MoveId::Light3]);
    }

    #[test]
    fn late_press_resets_the_chain() {
        let mut rig = MeleeRig::default();
        run(&mut rig, Some(Press::Light), total(MoveId::Light1) + CHAIN_GRACE + 5);
        assert_eq!(rig.state, MeleeState::Idle);
        let t = run(&mut rig, Some(Press::Light), 2);
        assert_eq!(t[0].started, Some(MoveId::Light1));
    }

    #[test]
    fn press_within_grace_after_recovery_still_chains() {
        let mut rig = MeleeRig::default();
        run(&mut rig, Some(Press::Light), total(MoveId::Light1) + CHAIN_GRACE / 2);
        let t = run(&mut rig, Some(Press::Light), 2);
        assert_eq!(t[0].started, Some(MoveId::Light2));
    }

    #[test]
    fn active_window_matches_frame_data_and_hit_stop_freezes_it() {
        let mut rig = MeleeRig::default();
        let ticks = run(&mut rig, Some(Press::Heavy), total(MoveId::Heavy1));
        let s = move_data(MoveId::Heavy1).spec;
        let active: Vec<usize> = ticks.iter().enumerate().filter(|(_, t)| t.swing.is_some()).map(|(i, _)| i).collect();
        assert_eq!(active.len() as u32, t120(s.active_frames));
        assert_eq!(active[0] as u32, t120(s.startup_frames));
        // hit-stop lengthens the move by exactly the stop
        let mut rig = MeleeRig::default();
        let mut n = 0;
        let mut first = Some(Press::Heavy);
        let mut stopped = false;
        loop {
            let t = rig.tick(first.take(), Vec3::Z, Vec3::ZERO, false, &mut |_| true);
            n += 1;
            if t.swing.is_some() && !stopped {
                stopped = true;
                rig.apply_hit_stop(9);
            }
            if !rig.busy() {
                break;
            }
        }
        assert_eq!(n, total(MoveId::Heavy1) + 9);
    }

    #[test]
    fn dodge_moves_and_has_iframes_and_cancels_recovery() {
        let mut rig = MeleeRig::default();
        let s = move_data(MoveId::Light1).spec;
        run(&mut rig, Some(Press::Light), t120(s.startup_frames + s.active_frames) + 1);
        let t: Vec<_> = (0..DODGE_TICKS + 2).map(|i| rig.tick(if i == 0 { Some(Press::Dodge) } else { None }, Vec3::Z, Vec3::X, false, &mut |_| true)).collect();
        assert!(t[0].dodged, "dodge cancels attack recovery");
        let dist: f32 = t.iter().map(|x| x.root_motion.x).sum();
        assert!((dist - DODGE_M).abs() < 0.05, "dodge distance {dist}");
        let iframes = t.iter().filter(|x| x.invulnerable).count() as u32;
        assert_eq!(iframes, DODGE_IFRAMES.1 - DODGE_IFRAMES.0);
    }

    #[test]
    fn no_stamina_no_attack() {
        let mut rig = MeleeRig::default();
        let t = rig.tick(Some(Press::Heavy), Vec3::Z, Vec3::ZERO, false, &mut |_| false);
        assert!(t.started.is_none());
        assert!(!rig.busy());
    }

    #[test]
    fn arc_test() {
        assert!(in_arc(Vec3::ZERO, Vec3::Z, Vec3::new(0.0, 0.0, 2.0), 2.3, 60.0, 0.3));
        assert!(!in_arc(Vec3::ZERO, Vec3::Z, Vec3::new(0.0, 0.0, -2.0), 2.3, 60.0, 0.3));
        assert!(!in_arc(Vec3::ZERO, Vec3::Z, Vec3::new(0.0, 0.0, 4.0), 2.3, 60.0, 0.3));
    }
}
