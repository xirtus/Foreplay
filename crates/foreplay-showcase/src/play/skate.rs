//! Skateboarding on the island: `foreplay_physics::skate_v2::SkateRigV2`
//! (board pose, flick-it stick buffer, grinds with balance, manuals,
//! powerslide, revert, curved transitions, bails) driven at 120 Hz over the
//! island's [`WorldQuery`] and the plaza [`SkateSpot`].
//!
//! The rig samples one flat `ground_y` plus its curved transitions; this
//! session feeds it the island ground under the board every tick (terrain,
//! bridge decks, boardwalk, ledge tops), launches the board when the ground
//! falls away (kicker lips, deck and ledge edges), stops it at walls and
//! ledge faces, scrubs speed on grass / sand / dirt, and owns the bail tumble
//! and get-up. Keyboard and mouse drive the rig's two sticks:
//!
//! - W push, S foot-brake, A/D carve (lean) and grind balance.
//! - Space: crouch-load the tail; release to pop. The direction held on
//!   release picks the flick: none ollie, A kickflip, D heelflip, S pop
//!   shove-it, S+A / S+D tre flip. With W held from the start of the load it
//!   is a nollie (nose load).
//! - Right mouse held: the mouse is the trick stick (pull down to load, flick
//!   up / sideways / scoop, exactly the flick-it gestures).
//! - Shift powerslide, Ctrl manual (Ctrl+W nose manual), Q revert.
//! - Landing on a rail, ledge, bench or parapet edge grinds it.

use super::world::SkateSpot;
use bevy_math::{Quat, Vec2, Vec3};
use foreplay_gameplay::{AnimState, AvatarMode, BoardAnim, Surface, WorldQuery};
use foreplay_physics::skate_v2::{FootStance, SkateEnvironment, SkateInput, SkateRigV2, SkateState, SkateTrick, DECK_RIDE_HEIGHT, FIXED_DT_120HZ};

const DT: f32 = FIXED_DT_120HZ;
/// Largest ground rise the wheels roll up in one tick (curbs, slopes) (m).
const STEP_UP: f32 = 0.16;
/// Ground falling away by more than this in a tick launches the board (m).
const DROP_OFF: f32 = 0.10;
/// Seconds lying after a bail before getting back on the board.
const BAIL_SECS: f32 = 1.9;

/// Skate controls for one tick (already mapped from keys and mouse).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SkateControls {
    /// x = carve right (D), y = push (W, +) / brake (S, -).
    pub mv: Vec2,
    /// Space held: crouch-load for a pop.
    pub pop: bool,
    pub powerslide: bool,
    pub manual: bool,
    pub revert: bool,
    /// Right mouse held: `look` deltas drive the trick stick.
    pub mouse_stick: bool,
    /// Mouse look delta this tick (rad): x right, y up.
    pub look: Vec2,
}

/// One-shot things that happened this tick.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SkateEvent {
    Popped(SkateTrick),
    Landed(SkateTrick),
    GrindStart(SkateTrick),
    Bailed,
    GotUp,
    /// Rolled into water: the board is gone, swim.
    Splash,
}

/// Small id for the animation (`BoardAnim::trick_id`).
pub fn trick_id(t: SkateTrick) -> u8 {
    match t {
        SkateTrick::Ollie => 1,
        SkateTrick::Nollie => 2,
        SkateTrick::Kickflip => 3,
        SkateTrick::Heelflip => 4,
        SkateTrick::PopShuvit => 5,
        SkateTrick::Treflip => 6,
        SkateTrick::Manual => 7,
        SkateTrick::NoseManual => 8,
        SkateTrick::FiftyFiftyGrind => 9,
        SkateTrick::Boardslide => 10,
        SkateTrick::Revert => 11,
        SkateTrick::AcidDrop => 12,
        SkateTrick::SpineTransfer => 13,
        SkateTrick::Wallride => 14,
        SkateTrick::VarialKickflip => 15,
        SkateTrick::Air => 16,
        SkateTrick::FiveO => 17,
        SkateTrick::Nosegrind => 18,
    }
}

/// HUD name of a trick.
pub fn trick_name(t: SkateTrick) -> &'static str {
    match t {
        SkateTrick::Ollie => "OLLIE",
        SkateTrick::Nollie => "NOLLIE",
        SkateTrick::Kickflip => "KICKFLIP",
        SkateTrick::Heelflip => "HEELFLIP",
        SkateTrick::PopShuvit => "POP SHOVE-IT",
        SkateTrick::Treflip => "TRE FLIP",
        SkateTrick::Manual => "MANUAL",
        SkateTrick::NoseManual => "NOSE MANUAL",
        SkateTrick::FiftyFiftyGrind => "50-50 GRIND",
        SkateTrick::Boardslide => "BOARDSLIDE",
        SkateTrick::Revert => "REVERT",
        SkateTrick::AcidDrop => "ACID DROP",
        SkateTrick::SpineTransfer => "SPINE TRANSFER",
        SkateTrick::Wallride => "WALLRIDE",
        SkateTrick::VarialKickflip => "VARIAL KICKFLIP",
        SkateTrick::Air => "AIR",
        SkateTrick::FiveO => "5-0 GRIND",
        SkateTrick::Nosegrind => "NOSEGRIND",
    }
}

fn base_points(t: SkateTrick) -> f32 {
    match t {
        SkateTrick::Ollie | SkateTrick::Nollie => 100.0,
        SkateTrick::Kickflip | SkateTrick::Heelflip => 250.0,
        SkateTrick::PopShuvit => 200.0,
        SkateTrick::Treflip => 500.0,
        SkateTrick::Manual | SkateTrick::NoseManual => 50.0,
        SkateTrick::FiftyFiftyGrind | SkateTrick::Boardslide => 150.0,
        SkateTrick::Revert => 100.0,
        _ => 200.0,
    }
}

/// A running trick line: tricks with seconds held (grinds, manuals), the
/// score and whether it was landed or lost.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Combo {
    pub parts: Vec<(SkateTrick, f32)>,
    /// Extra powerslide seconds (scored, shown as POWERSLIDE).
    pub slide: f32,
    pub finished: bool,
    pub bailed: bool,
}

impl Combo {
    pub fn points(&self) -> u32 {
        let base: f32 = self
            .parts
            .iter()
            .map(|(t, s)| {
                base_points(*t)
                    + match t {
                        SkateTrick::FiftyFiftyGrind | SkateTrick::Boardslide => 100.0 * s,
                        SkateTrick::Manual | SkateTrick::NoseManual => 75.0 * s,
                        _ => 0.0,
                    }
            })
            .sum::<f32>()
            + 60.0 * self.slide;
        (base * self.parts.len().max(1) as f32).round() as u32
    }

    /// "KICKFLIP to 50-50 GRIND 2.4 s".
    pub fn line(&self) -> String {
        let mut s = String::new();
        for (i, (t, secs)) in self.parts.iter().enumerate() {
            if i > 0 {
                s.push_str(" to ");
            }
            s.push_str(trick_name(*t));
            if matches!(t, SkateTrick::FiftyFiftyGrind | SkateTrick::Boardslide | SkateTrick::Manual | SkateTrick::NoseManual) && *secs >= 0.1 {
                s.push_str(&format!(" {secs:.1} s"));
            }
        }
        if self.slide >= 0.3 {
            if !s.is_empty() {
                s.push_str(" + ");
            }
            s.push_str(&format!("POWERSLIDE {:.1} s", self.slide));
        }
        s
    }

    fn push(&mut self, t: SkateTrick) {
        if self.parts.last().map(|p| p.0) == Some(t) && matches!(t, SkateTrick::Manual | SkateTrick::NoseManual) {
            return;
        }
        self.parts.push((t, 0.0));
    }
}

/// Bail tumble: the rider's feet point slides and tumbles to a stop.
#[derive(Clone, Copy, Debug)]
struct Bail {
    t: f32,
    pos: Vec3,
    vel: Vec3,
    yaw: f32,
}

/// The skateboarding session while the board is out.
#[derive(Clone, Debug)]
pub struct SkateSession {
    pub rig: SkateRigV2,
    env: SkateEnvironment,
    /// Current trick line and the last finished one (with its show time).
    pub combo: Combo,
    pub last_combo: Option<(Combo, f32)>,
    /// Seconds rolling plainly since the last trick (ends a line).
    idle: f32,
    // ---- synthetic trick stick
    pop_prev: bool,
    nose_load: bool,
    flick: [Vec2; 4],
    flick_len: usize,
    flick_i: usize,
    mouse: Vec2,
    revert_prev: bool,
    bail: Option<Bail>,
    push_phase: f32,
    pushing: bool,
    slide_amt: f32,
    /// Game time (s).
    pub time: f32,
    pub events: Vec<SkateEvent>,
    /// Total grind seconds of the current grind (tests, HUD).
    pub grind_secs: f32,
    /// Peak board height above the take-off point of the last pop (m).
    pub last_air_height: f32,
    takeoff_y: f32,
}

impl SkateSession {
    /// Drop the board at `feet` heading `yaw` (animation convention: 0 = +Z,
    /// positive towards +X) rolling at `vel` (horizontal part kept).
    pub fn new(feet: Vec3, yaw: f32, vel: Vec3, spot: &SkateSpot) -> Self {
        let mut rig = SkateRigV2::new(feet, FootStance::Regular);
        rig.reset_from_bail(feet, yaw);
        // street pop: ~0.6 m for a quick snap, ~1.3 m fully loaded (the
        // rig's defaults, 0.9-2.4 m, are tuned for its vert-ramp gauntlet)
        rig.config.min_pop_velocity = 3.4;
        rig.config.max_pop_velocity = 5.1;
        let fwd = Vec3::new(yaw.sin(), 0.0, yaw.cos());
        rig.rider_vel = fwd * Vec3::new(vel.x, 0.0, vel.z).dot(fwd).max(0.0);
        let env = SkateEnvironment { ground_y: feet.y, rails: spot.rails.clone(), transitions: spot.kickers.clone(), walls: Vec::new(), field: None };
        Self {
            rig,
            env,
            combo: Combo::default(),
            last_combo: None,
            idle: 0.0,
            pop_prev: false,
            nose_load: false,
            flick: [Vec2::ZERO; 4],
            flick_len: 0,
            flick_i: 0,
            mouse: Vec2::ZERO,
            revert_prev: false,
            bail: None,
            push_phase: -1.0,
            pushing: false,
            slide_amt: 0.0,
            time: 0.0,
            events: Vec::new(),
            grind_secs: 0.0,
            last_air_height: 0.0,
            takeoff_y: feet.y,
        }
    }

    /// Rider feet (m, world): the deck top, or the tumbling body in a bail.
    pub fn feet(&self) -> Vec3 {
        match self.bail {
            Some(b) => b.pos,
            None => self.rig.board.position + Vec3::Y * (0.5 * 0.024),
        }
    }

    pub fn is_bailed(&self) -> bool {
        self.bail.is_some()
    }

    pub fn speed(&self) -> f32 {
        Vec2::new(self.rig.rider_vel.x, self.rig.rider_vel.z).length()
    }

    /// Is the rig on the ground (rolling / manual)?
    pub fn grounded(&self) -> bool {
        matches!(self.rig.state, SkateState::Rolling | SkateState::Pumping | SkateState::Manual | SkateState::NoseManual)
    }

    /// Ground under `p` the board can roll on: island surfaces plus spot tops.
    fn ground(world: &dyn WorldQuery, spot: &SkateSpot, p: Vec3, step: f32) -> f32 {
        let g = world.ground_below(Vec3::new(p.x, p.y + step, p.z));
        match spot.top_at(p, step) {
            Some(t) => g.max(t),
            None => g,
        }
    }

    /// The right stick for this tick from Space / A / D / S / W, Ctrl and the mouse.
    fn trick_stick(&mut self, c: &SkateControls) -> Vec2 {
        let sign = self.rig.stance.lateral_sign();
        // mouse flick: deltas integrate into a stick that springs back
        if c.mouse_stick {
            self.mouse += c.look * 22.0;
            self.mouse = self.mouse.clamp_length_max(1.0);
        }
        self.mouse *= (-10.0 * DT).exp();
        if self.mouse.length() < 0.02 {
            self.mouse = Vec2::ZERO;
        }
        // keyboard release sequence in flight
        if self.flick_i < self.flick_len {
            let s = self.flick[self.flick_i];
            self.flick_i += 1;
            self.pop_prev = c.pop;
            return s;
        }
        let pressed = c.pop && !self.pop_prev;
        let released = !c.pop && self.pop_prev;
        self.pop_prev = c.pop;
        if pressed {
            self.nose_load = c.mv.y > 0.5 && !c.manual;
        }
        if c.pop {
            return if self.nose_load { Vec2::new(0.0, 1.0) } else { Vec2::new(0.0, -1.0) };
        }
        if released {
            let side = if c.mv.x < -0.3 { -1.0 } else if c.mv.x > 0.3 { 1.0 } else { 0.0 };
            // kickflip: stance-relative stick x <= -0.32 (left for regular)
            let fx = side * 0.8 * sign;
            let seq: &[Vec2] = if self.nose_load {
                &[Vec2::new(0.0, -1.0)]
            } else if c.mv.y < -0.5 {
                // scoop sweep through the tail, then up (with a side: tre flip)
                &[Vec2::new(-0.8, -0.9), Vec2::new(0.8, -0.9), Vec2::new(fx * 0.9, 1.0)]
            } else {
                &[Vec2::new(fx, 1.0)]
            };
            self.flick_len = seq.len() + 1;
            self.flick[..seq.len()].copy_from_slice(seq);
            self.flick[seq.len()] = Vec2::ZERO;
            self.flick_i = 1;
            return self.flick[0];
        }
        if c.mouse_stick && self.mouse != Vec2::ZERO {
            return self.mouse;
        }
        if c.manual {
            return Vec2::new(0.0, if c.mv.y > 0.5 { 0.36 } else { -0.36 });
        }
        Vec2::ZERO
    }

    /// Advance one 1/120 s tick at game time `t`.
    pub fn step(&mut self, c: &SkateControls, world: &dyn WorldQuery, spot: &SkateSpot, t: f32) {
        self.events.clear();
        self.time = t;
        if let Some(mut b) = self.bail {
            // tumble: slide with friction, settle on the ground, then get up
            b.t += DT;
            b.vel.y -= 9.81 * DT;
            let next = b.pos + b.vel * DT;
            let g = Self::ground(world, spot, next, 0.4);
            let blocked = world.blocked(Vec3::new(next.x, next.y.max(g), next.z), 0.3);
            if !blocked {
                b.pos.x = next.x;
                b.pos.z = next.z;
            } else {
                b.vel.x *= -0.2;
                b.vel.z *= -0.2;
            }
            b.pos.y = next.y;
            if b.pos.y <= g {
                b.pos.y = g;
                b.vel.y = b.vel.y.max(0.0) * 0.0;
                let k = (-3.2 * DT).exp();
                b.vel.x *= k;
                b.vel.z *= k;
            }
            self.bail = Some(b);
            // the ejected board keeps tumbling in the rig
            self.env.ground_y = Self::ground(world, spot, self.rig.board.position, 0.3);
            let _ = self.rig.step_120hz(&SkateInput::default(), &self.env);
            if b.t >= BAIL_SECS {
                self.bail = None;
                self.rig.reset_from_bail(b.pos, b.yaw);
                self.events.push(SkateEvent::GotUp);
            }
            return;
        }

        let stick = self.trick_stick(c);
        let grinding = self.rig.state == SkateState::Grinding;
        let lean = if grinding {
            // keyboard balance with a light assist (the rail drift is the rig's)
            c.mv.x * 0.45 - self.rig.balance_meter * 0.5
        } else {
            c.mv.x
        };
        let loading = c.pop || self.rig.flick_buffer.is_loading();
        let input = SkateInput {
            left_stick: Vec2::new(lean, c.mv.y),
            right_stick: stick,
            push: c.mv.y > 0.3 && !(c.manual && c.mv.y > 0.5),
            pump: false,
            powerslide: c.powerslide,
            revert: c.revert && !self.revert_prev,
            catch_board: false,
            spine_transfer: false,
            ..SkateInput::default()
        };
        self.revert_prev = c.revert;

        let prev_state = self.rig.state;
        let was_grounded = self.grounded();
        let prev_board = self.rig.board.position;
        // ground ahead of the board this tick
        let ahead = prev_board + self.rig.rider_vel * DT;
        let feet_ahead = Vec3::new(ahead.x, prev_board.y - DECK_RIDE_HEIGHT, ahead.z);
        let step = if was_grounded { STEP_UP } else { 0.05 };
        let g_now = Self::ground(world, spot, prev_board - Vec3::Y * DECK_RIDE_HEIGHT, step);
        let g_ahead = Self::ground(world, spot, feet_ahead, step);
        // only flat ground goes in ground_y: the kicker is a transition the rig samples itself
        let flat_ahead = {
            let g = world.ground_below(Vec3::new(feet_ahead.x, feet_ahead.y + step, feet_ahead.z));
            spot.ledges.iter().filter(|l| l.contains(Vec2::new(feet_ahead.x, feet_ahead.z)) && l.top <= feet_ahead.y + step).fold(g, |a, l| a.max(l.top))
        };
        self.env.ground_y = flat_ahead;

        // walls, ledge faces, the kicker's back: stop or bail
        let feet_level = Vec3::new(ahead.x, prev_board.y - DECK_RIDE_HEIGHT + 0.05, ahead.z);
        let wall = world.blocked(feet_level, 0.28) || spot.blocks(feet_level, if was_grounded { STEP_UP } else { 0.05 });
        if wall && !grinding {
            let spd = self.speed();
            if spd > 6.5 && was_grounded {
                self.start_bail(world);
                return;
            }
            // bounce back off the obstacle
            self.rig.rider_vel.x *= -0.15;
            self.rig.rider_vel.z *= -0.15;
        }

        let ev = self.rig.step_120hz(&input, &self.env);

        // ---- post-step fixes against the island ground
        let now_grounded = self.grounded();
        if was_grounded && now_grounded {
            let rise = self.rig.board.position.y - prev_board.y;
            if rise < -DROP_OFF && g_ahead < g_now - DROP_OFF {
                // the ground fell away (deck edge, ledge end, kicker lip): fly
                self.rig.board.position.y = prev_board.y + self.rig.rider_vel.y.max(0.0) * DT;
                self.rig.state = SkateState::Airborne;
                self.rig.air_time_s = 0.0;
                self.rig.air_peak_y = self.rig.board.position.y;
                self.rig.board.front_wheels_grounded = false;
                self.rig.board.back_wheels_grounded = false;
                self.rig.rider_pos = self.rig.board.position + Vec3::Y * 0.9;
                self.takeoff_y = prev_board.y;
            }
        }
        if !self.rig.rider_pos.is_finite() || !self.rig.rider_vel.is_finite() {
            self.rig.reset_from_bail(prev_board - Vec3::Y * DECK_RIDE_HEIGHT, self.rig.rider_yaw);
        }

        // surface: paved / timber is fast, grass / sand / dirt scrub hard
        if self.grounded() {
            let b = self.rig.board.position;
            let on_spot = spot.top_at(b, 0.05).is_some();
            let k = if on_spot {
                0.0
            } else {
                match world.surface(b.x, b.z) {
                    Surface::Asphalt => 0.0,
                    Surface::Cobble => 0.08,
                    Surface::Rock => 0.6,
                    Surface::Dirt => 1.6,
                    Surface::Grass => 3.2,
                    Surface::Sand => 4.5,
                    Surface::Shallows => 6.0,
                }
            };
            // boardwalk and bridge decks report their own surface; terrain under them is irrelevant
            let deck = b.y - DECK_RIDE_HEIGHT > world.height(b.x, b.z) + 0.3;
            let k = if deck { 0.05 } else { k };
            if c.mv.y < -0.3 && !loading && !c.manual {
                // foot brake
                let v = self.rig.rider_vel;
                let s = v.length();
                let ns = (s - 4.5 * DT).max(0.0);
                self.rig.rider_vel = if s > 1e-4 { v * (ns / s) } else { Vec3::ZERO };
            }
            self.rig.rider_vel *= (-k * DT).exp();
        }

        // water: the board sinks, the rider swims
        let f = self.feet();
        if let Some(w) = world.water_at(f + Vec3::Y * 0.2, t) {
            if w.height > f.y + 0.35 {
                self.events.push(SkateEvent::Splash);
                return;
            }
        }

        // ---- events -> trick line
        if let Some(tr) = ev.triggered_trick {
            match tr {
                SkateTrick::FiftyFiftyGrind | SkateTrick::Boardslide => {
                    self.grind_secs = 0.0;
                    self.combo.push(tr);
                    self.events.push(SkateEvent::GrindStart(tr));
                }
                SkateTrick::Manual | SkateTrick::NoseManual => self.combo.push(tr),
                SkateTrick::Revert => self.combo.push(tr),
                _ => {
                    self.combo.push(tr);
                    self.takeoff_y = prev_board.y;
                    self.last_air_height = 0.0;
                    self.events.push(SkateEvent::Popped(tr));
                }
            }
            self.idle = 0.0;
        }
        if let Some(tr) = ev.landed_trick {
            self.events.push(SkateEvent::Landed(tr));
        }
        if self.rig.state == SkateState::Airborne {
            self.last_air_height = self.last_air_height.max(self.rig.board.position.y - self.takeoff_y);
        }
        match self.rig.state {
            SkateState::Grinding => {
                self.grind_secs += DT;
                if let Some(p) = self.combo.parts.last_mut() {
                    p.1 += DT;
                }
                self.idle = 0.0;
            }
            SkateState::Manual | SkateState::NoseManual => {
                if let Some(p) = self.combo.parts.last_mut() {
                    p.1 += DT;
                }
                self.idle = 0.0;
            }
            _ => {}
        }
        let sliding = self.grounded() && c.powerslide && self.rig.slip.is_sliding && self.speed() > 1.0;
        self.slide_amt += ((if sliding { 1.0 } else { 0.0 }) - self.slide_amt) * (1.0 - (-10.0 * DT).exp());
        if sliding && !self.combo.parts.is_empty() {
            self.combo.slide += DT;
            self.idle = 0.0;
        }
        if ev.bail_handoff.is_some() {
            self.begin_bail_from_rig();
            return;
        }
        if matches!(self.rig.state, SkateState::Rolling | SkateState::Pumping) && !self.combo.parts.is_empty() && prev_state != SkateState::Airborne || self.rig.state == SkateState::Rolling && self.combo.parts.is_empty() {
            self.idle += DT;
        }
        if self.idle > 0.75 && !self.combo.parts.is_empty() && self.grounded() && !matches!(self.rig.state, SkateState::Manual | SkateState::NoseManual) {
            let mut done = std::mem::take(&mut self.combo);
            done.finished = true;
            self.last_combo = Some((done, t + 3.0));
        }

        // push cycle (animation): runs while pushing on the ground
        self.pushing = input.push && now_grounded && self.speed() < self.rig.config.max_roll_speed && !loading;
        if self.pushing {
            self.push_phase = if self.push_phase < 0.0 { 0.0 } else { (self.push_phase + DT / 0.85).fract() };
        } else if self.push_phase >= 0.0 {
            // finish the stroke, then ride
            let n = self.push_phase + DT / 0.6;
            self.push_phase = if n >= 1.0 { -1.0 } else { n };
        }
    }

    fn begin_bail_from_rig(&mut self) {
        let h = self.rig.last_bail;
        let vel = match h {
            Some(h) => h.linear_impulse / foreplay_physics::active_ragdoll_locomotion::ActiveRagdollRig::total_mass_kg(),
            None => self.rig.rider_vel,
        };
        self.enter_bail(vel);
    }

    fn start_bail(&mut self, _world: &dyn WorldQuery) {
        // hit a wall at speed: the rider flies on, the board stops
        let v = self.rig.rider_vel;
        self.rig.state = SkateState::Bailed;
        self.rig.board.linear_velocity = -v * 0.2 + Vec3::Y * 1.5;
        self.rig.board.flip_vel = 6.0;
        self.rig.board.shuv_vel = 3.0;
        self.rig.board.board_caught = false;
        self.enter_bail(Vec3::new(v.x * 0.35, 2.0, v.z * 0.35));
    }

    fn enter_bail(&mut self, vel: Vec3) {
        let pos = self.rig.board.position - Vec3::Y * DECK_RIDE_HEIGHT;
        self.bail = Some(Bail { t: 0.0, pos, vel, yaw: self.rig.rider_yaw });
        let mut lost = std::mem::take(&mut self.combo);
        if !lost.parts.is_empty() {
            lost.bailed = true;
            self.last_combo = Some((lost, self.time + 2.5));
        }
        self.push_phase = -1.0;
        self.events.push(SkateEvent::Bailed);
    }

    /// The avatar mode to show.
    pub fn mode(&self) -> AvatarMode {
        if self.rig.state == SkateState::Grinding && self.bail.is_none() { AvatarMode::Grind } else { AvatarMode::Skate }
    }

    /// Animation state for the hero (`AvatarMode::Skate` / `Grind`).
    pub fn anim(&self, aim_pitch: f32) -> AnimState {
        let r = &self.rig;
        let (pos, yaw, vel, bail) = match self.bail {
            Some(b) => (b.pos, b.yaw, b.vel, b.t),
            None => (self.feet(), r.rider_yaw, r.rider_vel, -1.0),
        };
        let trick = r.active_trick.map(trick_id).unwrap_or(0);
        let mut rot = r.board.orientation;
        if self.slide_amt > 0.01 && self.bail.is_none() {
            // powerslide: the deck swings across the travel direction
            let up = rot * Vec3::Y;
            rot = Quat::from_axis_angle(up, self.slide_amt * 1.25) * rot;
        }
        AnimState {
            mode: self.mode(),
            pos,
            yaw,
            velocity: vel,
            speed: Vec2::new(vel.x, vel.z).length(),
            grounded: self.grounded() || r.state == SkateState::Grinding,
            lean: Vec2::new(if r.state == SkateState::Grinding { r.balance_meter } else { 0.0 }, r.board.pitch_angle),
            mode_time: 0.0,
            gait_phase: self.push_phase.max(0.0),
            aim_pitch,
            action: -1.0,
            action_id: 0,
            board: Some(BoardAnim {
                pos: r.board.position,
                rot,
                crouch: r.crouch_depth,
                push: self.push_phase,
                trick_id: trick,
                caught: r.board.board_caught,
                balance: r.balance_meter,
                pitch: r.board.pitch_angle,
                slide: self.slide_amt,
                bail,
            }),
        }
    }

    /// The trick line to show: the running one, else the last finished one
    /// for a few seconds. (text, points, landed / bailed / running)
    pub fn hud_line(&self) -> Option<(String, u32, i8)> {
        if !self.combo.parts.is_empty() {
            return Some((self.combo.line(), self.combo.points(), 0));
        }
        match &self.last_combo {
            Some((c, until)) if self.time < *until => Some((c.line(), c.points(), if c.bailed { -1 } else { 1 })),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests;
