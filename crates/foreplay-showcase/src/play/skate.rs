//! Skateboarding on the island: `foreplay_physics::skate_v2::SkateRigV2`
//! (board pose, flick-it stick buffer, grinds with balance, manuals,
//! powerslide, revert, curved transitions, bails) driven at 120 Hz over the
//! island's [`WorldQuery`] and the plaza [`SkateSpot`].
//!
//! Everything the board meets is one height function ([`SkateField`]): the
//! island's floors, bridge decks and boardwalk, the plaza spot's ledges and
//! kicker, and the banks, bowls and gap of the skate park. On top of it this
//! session stops the board at walls, scrubs speed on grass / sand / dirt, and
//! owns the bail: over something low the skater steps off and runs it out, then
//! goes on on foot; the rest is a tumble and a get-up. The rider's body is
//! [`foreplay_skate::rider::Rider`], which answers the rig joint by joint.
//! Keyboard and mouse drive the rig's two sticks:
//!
//! - W push, S foot-brake, A/D carve (lean) and grind balance.
//! - Space: crouch-load the tail; release to pop. The direction held on
//!   release picks the flick: none ollie, A kickflip, D heelflip, S pop
//!   shove-it, S+A / S+D tre flip. With W held from the start of the load it
//!   is a nollie (nose load).
//! - Right mouse held: the mouse is the trick stick (pull down to load, flick
//!   up / sideways / scoop, exactly the flick-it gestures).
//! - Shift powerslide, Ctrl manual (Ctrl+W nose manual), Q revert.
//! - In curves W pumps; steep walls throw the board into the air by themselves,
//!   Ctrl held carries on over the lip onto the deck.
//! - In the air: A/D spin, Space held grabs (alone indy, +W nose, +S tail), E
//!   with the front hand (alone melon, +W mute, +S stalefish), Shift across
//!   for a boardslide.
//! - Landing on a rail, ledge, bench or parapet edge grinds it.

use super::world::SkateSpot;
use bevy_math::{Vec2, Vec3};
use foreplay_gameplay::{AnimState, AvatarMode, BoardAnim, Surface, WorldQuery};
use foreplay_physics::skate_v2::{BailReason, FootStance, SkateConfig, SkateEnvironment, SkateField, SkateGrab, SkateInput, SkateRigV2, SkateState, SkateTrick, DECK_RIDE_HEIGHT, FIXED_DT_120HZ};
use foreplay_skate::rider::Rider;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

const DT: f32 = FIXED_DT_120HZ;
/// Largest ground rise the wheels roll up in one tick (curbs, slopes) (m).
const STEP_UP: f32 = 0.16;
/// Seconds lying after a bail before getting back on the board.
const BAIL_SECS: f32 = 1.9;
/// What a leg swings over (m): anything higher throws the skater.
const STEP_OVER: f32 = 0.62;

/// The highest floor at or below a point, `y` in metres ([`WorldQuery::ground_below`]
/// of a world that outlives the session).
pub type Floors = Arc<dyn Fn(Vec3) -> f32 + Send + Sync>;

#[derive(Clone)]
struct Ground(Floors);

impl std::fmt::Debug for Ground {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Ground")
    }
}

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
    /// E held: grab with the front hand.
    pub grab: bool,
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
    /// Ran out a bail and stands beside the board: walk on from here.
    OnFoot,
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

/// Bail: the rider's feet point slides and tumbles to a stop, or `on_foot`
/// goes where the legs run.
#[derive(Clone, Copy, Debug)]
struct Bail {
    t: f32,
    pos: Vec3,
    vel: Vec3,
    yaw: f32,
    on_foot: bool,
    /// From under the hips to `pos`, fading.
    off: Vec3,
}

/// The skateboarding session while the board is out.
#[derive(Clone, Debug)]
pub struct SkateSession {
    pub rig: SkateRigV2,
    env: SkateEnvironment,
    /// Height (m, as bits) up to which floors count: the board's, a step higher
    /// while it rolls, so that a bridge overhead is not the ground.
    reach: Arc<AtomicU32>,
    /// The body now and a tick ago.
    rider: [Rider; 2],
    scale: f32,
    /// What the skater runs on without the board.
    floor: Ground,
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
    /// Space went down in the air: it is a grab until it is let go.
    air_grab: bool,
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
    pub fn new(feet: Vec3, yaw: f32, vel: Vec3, spot: &Arc<SkateSpot>, floors: Floors) -> Self {
        let mut rig = SkateRigV2::new(feet, FootStance::Regular);
        rig.reset_from_bail(feet, yaw);
        // real street pops, 0.5 m quick and 0.9 m fully loaded, and light trucks
        rig.config = SkateConfig {
            rolling_drag: 0.045,
            min_pop_velocity: 3.0,
            max_pop_velocity: 4.3,
            rail_snap_radius: 0.36,
            push_accel: 10.0,
            pump_gain: 1.0,
            step_up: STEP_UP,
            ..SkateConfig::default()
        };
        let fwd = Vec3::new(yaw.sin(), 0.0, yaw.cos());
        rig.rider_vel = fwd * Vec3::new(vel.x, 0.0, vel.z).dot(fwd).max(0.0);
        let reach = Arc::new(AtomicU32::new((feet.y + STEP_UP).to_bits()));
        let floor: Floors = {
            let (floors, spot) = (floors.clone(), spot.clone());
            Arc::new(move |p| {
                let g = floors(p);
                spot.top_at(p, 0.0).map_or(g, |t| g.max(t))
            })
        };
        let field = {
            let (reach, floor) = (reach.clone(), floor.clone());
            SkateField::new(move |x, z| {
                floor(Vec3::new(x, f32::from_bits(reach.load(Ordering::Relaxed)), z))
            })
        };
        let env = SkateEnvironment { ground_y: feet.y, rails: spot.rails.clone(), transitions: Vec::new(), walls: Vec::new(), field: Some(field) };
        let rider = Self::body(&rig, 1.0, &floor);
        Self {
            rig,
            env,
            reach,
            rider: [rider.clone(), rider],
            scale: 1.0,
            floor: Ground(floor),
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
            air_grab: false,
            time: 0.0,
            events: Vec::new(),
            grind_secs: 0.0,
            last_air_height: 0.0,
            takeoff_y: feet.y,
        }
    }

    /// The body for someone whose legs are `scale` times the motion skeleton's.
    pub fn fit(&mut self, scale: f32) {
        if (scale - self.scale).abs() > 1e-4 {
            self.scale = scale;
            self.stand();
        }
    }

    fn body(rig: &SkateRigV2, scale: f32, floor: &Floors) -> Rider {
        let floor = floor.clone();
        Rider::new(rig, scale, false).on_floor(move |p| floor(p))
    }

    fn stand(&mut self) {
        let rider = Self::body(&self.rig, self.scale, &self.floor.0);
        self.rider = [rider.clone(), rider];
    }

    /// The body to draw, `alpha` of the way from the last tick to this one;
    /// `None` while it tumbles.
    pub fn rider(&self, alpha: f32) -> Option<Rider> {
        self.bail.is_none_or(|b| b.on_foot).then(|| self.rider[0].between(&self.rider[1], alpha))
    }

    /// Rider feet (m, world): the deck top, or the tumbling body in a bail.
    pub fn feet(&self) -> Vec3 {
        match self.bail {
            Some(b) => b.pos,
            None => self.rig.board.position + Vec3::Y * (0.5 * 0.024),
        }
    }

    /// Way the rider faces along (rad, 0 = +Z, positive towards +X).
    pub fn yaw(&self) -> f32 {
        self.bail.map_or(self.rig.rider_yaw, |b| b.yaw)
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
        if let Some(b) = self.bail.filter(|b| b.on_foot) {
            self.run_it_out(b, world);
            return;
        }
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
            self.reach.store((self.rig.board.position.y + 0.3).to_bits(), Ordering::Relaxed);
            let _ = self.rig.step_120hz(&SkateInput::default(), &self.env);
            if b.t >= BAIL_SECS {
                self.bail = None;
                self.rig.reset_from_bail(b.pos, b.yaw);
                self.stand();
                self.events.push(SkateEvent::GotUp);
            }
            return;
        }

        let airborne = self.rig.state == SkateState::Airborne;
        // Space pressed in the air is a hand on the board, not the next pop
        self.air_grab = c.pop && (self.air_grab || airborne && !self.pop_prev);
        let c = &SkateControls { pop: c.pop && !self.air_grab, ..*c };
        let grab = match (airborne, self.air_grab, c.grab) {
            (true, true, _) => Some(if c.mv.y > 0.5 { SkateGrab::Nose } else if c.mv.y < -0.5 { SkateGrab::Tail } else { SkateGrab::Indy }),
            (true, false, true) => Some(if c.mv.y > 0.5 { SkateGrab::Mute } else if c.mv.y < -0.5 { SkateGrab::Stalefish } else { SkateGrab::Melon }),
            _ => None,
        };
        let stick = self.trick_stick(c);
        let grinding = self.rig.state == SkateState::Grinding;
        let lean = if grinding {
            // keyboard balance with a light assist (the rail drift is the rig's)
            c.mv.x * 0.45 - self.rig.balance_meter * 0.5
        } else {
            c.mv.x
        };
        let loading = c.pop || self.rig.flick_buffer.is_loading();
        let level = self.rig.up.y > 0.985;
        let input = SkateInput {
            left_stick: Vec2::new(lean, c.mv.y),
            right_stick: stick,
            // legs push on the flat and pump in the curves
            push: c.mv.y > 0.3 && !c.manual && !c.pop && level,
            pump: c.mv.y > 0.3 && !level,
            powerslide: c.powerslide,
            revert: c.revert && !self.revert_prev,
            catch_board: false,
            spine_transfer: false,
            grab,
            transfer: c.manual,
            ..SkateInput::default()
        };
        self.revert_prev = c.revert;

        let prev_state = self.rig.state;
        let before = self.rig.rider_vel;
        let was_grounded = self.grounded();
        let prev_board = self.rig.board.position;
        let ahead = prev_board + self.rig.rider_vel * DT;
        let step = if was_grounded { STEP_UP } else { 0.05 };
        self.reach.store((prev_board.y - DECK_RIDE_HEIGHT + step).to_bits(), Ordering::Relaxed);

        // walls, ledge faces, the kicker's back: stop or bail
        let feet_level = Vec3::new(ahead.x, prev_board.y - DECK_RIDE_HEIGHT + 0.05, ahead.z);
        let wall = world.blocked(feet_level, 0.28) || spot.blocks(feet_level, if was_grounded { STEP_UP } else { 0.05 });
        if wall && !grinding {
            let spd = self.speed();
            // over something low the legs run on from a jog already
            if was_grounded && (spd > 6.5 || spd > 3.0 && self.steps_over(world, spot, before)) {
                self.start_bail(world, spot);
                return;
            }
            // bounce back off the obstacle
            self.rig.rider_vel.x *= -0.15;
            self.rig.rider_vel.z *= -0.15;
        }

        let ev = self.rig.step_120hz(&input, &self.env);

        if was_grounded && self.rig.state == SkateState::Airborne {
            self.takeoff_y = prev_board.y;
            self.last_air_height = 0.0;
        }
        if !self.rig.rider_pos.is_finite() || !self.rig.rider_vel.is_finite() {
            self.rig.reset_from_bail(prev_board - Vec3::Y * DECK_RIDE_HEIGHT, self.rig.rider_yaw);
            self.stand();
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
        if sliding && !self.combo.parts.is_empty() {
            self.combo.slide += DT;
            self.idle = 0.0;
        }
        if ev.bail_handoff.is_some() {
            self.begin_bail_from_rig(world, spot, before);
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

        let [was, now] = &mut self.rider;
        was.clone_from(now);
        now.follow(&self.rig, &input, DT);
    }

    /// Can legs carry on along `vel` over what stopped the board?
    fn steps_over(&self, world: &dyn WorldQuery, spot: &SkateSpot, vel: Vec3) -> bool {
        let way = vel.with_y(0.0).normalize_or_zero();
        let feet = self.rig.board.position - Vec3::Y * DECK_RIDE_HEIGHT;
        way != Vec3::ZERO
            && (1..=5).all(|i| {
                let p = feet + way * (0.3 * i as f32) + Vec3::Y * STEP_OVER;
                !world.blocked(p, 0.25) && !spot.blocks(p, 0.0)
            })
    }

    /// On foot after a bail, until both feet stand.
    fn run_it_out(&mut self, mut b: Bail, world: &dyn WorldQuery) {
        b.t += DT;
        self.reach.store((self.rig.board.position.y + 0.3).to_bits(), Ordering::Relaxed);
        let input = SkateInput::default();
        let _ = self.rig.step_120hz(&input, &self.env);
        let [was, now] = &mut self.rider;
        was.clone_from(now);
        now.follow(&self.rig, &input, DT);
        let Some(run) = now.runout() else {
            self.bail = Some(Bail { on_foot: false, ..b });
            return;
        };
        let (hips, vel) = (run.hips(), run.velocity());
        let ahead = hips + vel.with_y(0.0).normalize_or_zero() * 0.2;
        // the hips weren't over the board's middle: the followed point glides there
        b.off = if b.t <= DT { (b.pos - hips).with_y(0.0) } else { b.off * (-6.0 * DT).exp() };
        b.pos = (hips + b.off).with_y((self.floor.0)(hips));
        b.vel = vel.with_y(0.0);
        b.yaw = run.facing();
        let done = run.stands() || b.t > 4.0;
        if vel.with_y(0.0) != Vec3::ZERO && world.blocked(ahead, 0.25) {
            now.halt();
        }
        self.bail = Some(b);
        if done {
            self.events.push(SkateEvent::OnFoot);
        }
    }

    /// `before`: how the rider moved until this tick.
    fn begin_bail_from_rig(&mut self, world: &dyn WorldQuery, spot: &SkateSpot, before: Vec3) {
        let h = self.rig.last_bail;
        let on_foot = h.is_some_and(|h| h.reason == BailReason::WallImpact) && self.steps_over(world, spot, before);
        let vel = match h {
            Some(h) => h.linear_impulse / foreplay_physics::active_ragdoll_locomotion::ActiveRagdollRig::total_mass_kg(),
            None => self.rig.rider_vel,
        };
        self.enter_bail(if on_foot { before } else { vel }, on_foot);
    }

    fn start_bail(&mut self, world: &dyn WorldQuery, spot: &SkateSpot) {
        // hit a wall at speed: the rider flies on, the board stops
        let v = self.rig.rider_vel;
        let on_foot = self.steps_over(world, spot, v);
        self.rig.state = SkateState::Bailed;
        self.rig.board.linear_velocity = -v * 0.2 + Vec3::Y * if on_foot { 0.9 } else { 1.5 };
        self.rig.board.flip_vel = if on_foot { 0.8 } else { 6.0 };
        self.rig.board.shuv_vel = if on_foot { 1.1 } else { 3.0 };
        self.rig.board.board_caught = false;
        self.enter_bail(if on_foot { v } else { Vec3::new(v.x * 0.35, 2.0, v.z * 0.35) }, on_foot);
    }

    fn enter_bail(&mut self, vel: Vec3, on_foot: bool) {
        let pos = self.rig.board.position - Vec3::Y * DECK_RIDE_HEIGHT;
        self.bail = Some(Bail { t: 0.0, pos, vel, yaw: self.rig.rider_yaw, on_foot, off: Vec3::ZERO });
        let mut lost = std::mem::take(&mut self.combo);
        if !lost.parts.is_empty() {
            lost.bailed = true;
            self.last_combo = Some((lost, self.time + 2.5));
        }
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
        let rot = r.board.orientation;
        let slide = (r.slide_yaw.abs() / std::f32::consts::FRAC_PI_2).min(1.0);
        let push = if r.push_phase > 0.0 { r.push_phase } else { -1.0 };
        AnimState {
            mode: self.mode(),
            pos,
            yaw,
            velocity: vel,
            speed: Vec2::new(vel.x, vel.z).length(),
            grounded: self.grounded() || r.state == SkateState::Grinding,
            lean: Vec2::new(if r.state == SkateState::Grinding { r.balance_meter } else { 0.0 }, r.board.pitch_angle),
            mode_time: 0.0,
            gait_phase: push.max(0.0),
            aim_pitch,
            action: -1.0,
            action_id: 0,
            board: Some(BoardAnim {
                pos: r.board.position,
                rot,
                crouch: r.crouch_depth,
                push,
                trick_id: trick,
                caught: r.board.board_caught,
                balance: r.balance_meter,
                pitch: r.board.pitch_angle,
                slide,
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
