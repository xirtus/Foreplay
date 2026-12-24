//! Third-person hero locomotion over any [`WorldQuery`].
//!
//! One rig, many modes, all at 120 Hz (move sources and gaps: docs/LOCOMOTION_GAPS.md):
//! - `ground.rs`: walk / sprint / crouch, sprint-slide, jump + coyote time +
//!   double jump, vault, wall climb with stamina, mantle and ledge boost,
//!   landing impacts. Mirrors `Expedition::simulate` / `Expedition::integrate`
//!   (foreplay-physics/src/expedition.rs) and `FernbankLocomotionExt`
//!   (foreplay-player/src/fernbank_locomotion.rs).
//! - `moves.rs`: Hyper dodge roll and falling ledge catch (into the ledge hang), Voyager
//!   wall run, landing roll and coil tuck, crouch headroom.
//! - `flight.rs`: wingsuit (lift/drag polar, banked coordinated turns, flare,
//!   land vs crash) and ram-air parachute. Mirrors `AerodynamicPolar`,
//!   `WingsuitAerialController::step_wingsuit` / `step_parachute`
//!   (foreplay-fps/src/wingsuit_aerial.rs).
//! - `water.rs`: surface swim with buoyancy riding the waves, dive with breath,
//!   river currents, wading out, and the surfboard hand-off to [`SurfBoard`].
//!   Mirrors the swim branch of `Expedition::simulate` and `SwimController`
//!   (foreplay-physics/src/parkour_climb.rs).
//!
//! Coordinates: feet position in metres, Y up, yaw 0 = +Z, positive towards +X.

mod flight;
mod ground;
mod jetpack;
mod moves;
mod water;

use crate::math::{Digest, flat, wrap_pi, yaw_fwd2};
use crate::surf::SurfBoard;
use crate::{AnimState, AvatarMode, SIM_DT, WorldQuery};
use bevy_math::{Vec2, Vec3};

pub use flight::Polar;
pub use jetpack::{Jetpack, JetpackTuning};

/// Player intent for one 120 Hz tick. Buttons are *held* states; the rig
/// detects presses itself, so callers just forward the current keys.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AvatarInput {
    /// Desired move direction in world xz (already rotated by the camera), length <= 1.
    pub mv: Vec2,
    pub jump: bool,
    pub sprint: bool,
    /// Crouch / slide / dive / let go of a wall.
    pub crouch: bool,
    /// Open the wingsuit in the air; pressed again in the wingsuit pulls the parachute.
    pub wingsuit: bool,
    /// Paddle out on the surfboard (in the sea) / pop up / step off.
    pub surf: bool,
    /// Pump the board (surf) — alternate presses in rhythm for speed.
    pub pump: bool,
    /// Light / cut the jetpack (works on foot and in the air).
    pub jetpack: bool,
    /// Dodge roll on the ground (Hyper X); vaults a low ledge ahead instead.
    pub dodge: bool,
    /// Camera pitch (rad) forwarded to the animation as the aim pitch.
    pub aim_pitch: f32,
}

/// One-shot things that happened this tick (audio, VFX, camera shake, HUD).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AvatarEvent {
    Jumped,
    DoubleJumped,
    Landed {
        speed: f32,
    },
    HardLanding {
        speed: f32,
    },
    Crashed {
        speed: f32,
    },
    SlideStart,
    Vaulted,
    ClimbStart,
    LedgeMantle,
    /// Caught a ledge by the hands.
    LedgeGrab,
    WallBoost,
    WingsuitOpen,
    ParachuteOpen,
    Flare,
    Splash {
        speed: f32,
    },
    Dived,
    Surfaced,
    OutOfBreath,
    PaddleOut,
    PopUp,
    Wipeout,
    CleanLanding,
    JetpackOn,
    JetpackOff,
    JetpackEmpty,
    DodgeRoll,
    /// Crouch tapped just before a big impact, or touched down from a glide /
    /// canopy: rolled it off, no damage.
    LandingRoll {
        speed: f32,
    },
    LedgeCatch,
    WallRunStart,
    WallKick,
}

/// Feel numbers (defaults tuned for a 1.82 m hero).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AvatarTuning {
    pub radius: f32,
    pub height: f32,
    pub walk: f32,
    pub sprint: f32,
    pub crouch: f32,
    pub accel: f32,
    pub air_accel: f32,
    /// Game gravity for on-foot jumps (Expedition uses 19 m/s² for snappy arcs).
    pub gravity: f32,
    pub jump_speed: f32,
    pub double_jump_speed: f32,
    pub step: f32,
    pub max_slope_deg: f32,
    pub swim: f32,
    pub swim_sprint: f32,
    pub dive_speed: f32,
    pub breath_max: f32,
    pub climb_speed: f32,
}

impl Default for AvatarTuning {
    fn default() -> Self {
        Self {
            radius: 0.33,
            height: 1.82,
            walk: 4.2,
            sprint: 7.4,
            crouch: 2.0,
            accel: 30.0,
            air_accel: 7.0,
            gravity: 19.0,
            jump_speed: 6.35,
            double_jump_speed: 7.4,
            step: 0.45,
            max_slope_deg: 48.0,
            swim: 1.5,
            swim_sprint: 2.5,
            dive_speed: 1.8,
            breath_max: 40.0,
            climb_speed: 2.2,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Mantle {
    pub from: Vec3,
    pub to: Vec3,
    pub t: f32,
    pub dur: f32,
    /// Horizontal speed to keep after the move (vault) / ledge boost.
    pub exit_speed: f32,
    /// Where the hands go: the obstacle's top edge nearest the start.
    pub edge: Vec3,
    /// A vault (low, at speed: hands plant and the legs swing over) rather
    /// than a mantle (pull up onto the top).
    pub vault: bool,
}

/// Hanging from a ledge by the hands.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Hang {
    /// Height of the ledge top (the hands).
    pub edge_y: f32,
    /// Outward wall normal (xz).
    pub wall_n: Vec2,
}

/// What a traversal move is doing, for hand / foot placement on edges.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Traversal {
    None,
    /// Vaulting or mantling: start feet, landing feet, the edge the hands
    /// plant on, progress 0..1, vault or mantle.
    Mantle {
        from: Vec3,
        to: Vec3,
        edge: Vec3,
        progress: f32,
        vault: bool,
    },
    /// Hanging from a ledge: the edge point straight ahead of the chest and
    /// the outward wall normal.
    Hang {
        edge: Vec3,
        wall_n: Vec2,
    },
    /// Free climbing a wall (hands and feet on the face).
    Climb {
        wall_n: Vec2,
    },
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Wing {
    pub deploy: f32,
    pub aoa: f32,
    pub roll: f32,
    pub pitch: f32,
    pub glide_ratio: f32,
    pub canopy: f32,
    pub flare: f32,
}

impl AvatarTuning {
    /// Hyper's character-movement numbers (UE `CharMoveComp` defaults of the
    /// Hyper source, converted cm -> m): jog 5.0 / sprint 7.0 / crouch 2.25 m/s,
    /// 15 m/s² acceleration, `GravityScale` 1.75 (17.2 m/s²), 7.0 m/s jump,
    /// `AirControl` 0.35 of the ground acceleration, 0.6 m step.
    /// Our default (`Default`) keeps the snappier Expedition/Fernbank feel.
    #[must_use]
    pub fn hyper() -> Self {
        Self {
            radius: 0.35,
            walk: 5.0,
            sprint: 7.0,
            crouch: 2.25,
            accel: 15.0,
            air_accel: 15.0 * 0.35,
            gravity: 9.81 * 1.75,
            jump_speed: 7.0,
            step: 0.6,
            swim: 3.0,
            swim_sprint: 4.5,
            ..Self::default()
        }
    }
}

/// The hero's body simulation.
#[derive(Clone, Debug)]
pub struct Avatar {
    pub pos: Vec3,
    pub vel: Vec3,
    pub yaw: f32,
    pub mode: AvatarMode,
    pub mode_time: f32,
    pub tuning: AvatarTuning,
    pub health: f32,
    /// 0..1 sprint / climb stamina.
    pub stamina: f32,
    /// Stamina regen and sprint drain come from outside (Oxide survival
    /// vitals, `oxide_body.rs`); the rig then only spends its action costs
    /// (jump, slide, climb, wall boost, hang).
    pub stamina_external: bool,
    /// Seconds of air left underwater.
    pub breath: f32,
    pub grounded: bool,
    /// The board while paddling / surfing (kept on the leash after a wipeout).
    pub board: Option<SurfBoard>,
    /// Backpack thruster (fuel, throttle, tuning).
    pub jetpack: Jetpack,
    pub(crate) prev: AvatarInput,
    pub(crate) air_jumps: u8,
    pub(crate) coyote: f32,
    pub(crate) jump_buffer: f32,
    pub(crate) double_tap: f32,
    pub(crate) slide_dir: Vec2,
    pub(crate) slide_cooldown: f32,
    pub(crate) recover: f32,
    /// Landing roll in progress: (elapsed, duration) seconds.
    pub(crate) roll: Option<(f32, f32)>,
    pub(crate) wall_n: Vec2,
    pub(crate) mantle: Option<Mantle>,
    pub(crate) hang: Option<Hang>,
    pub(crate) wing: Wing,
    pub(crate) gait: f32,
    pub(crate) lean: Vec2,
    pub(crate) last_accel: Vec2,
    pub(crate) aim_pitch: f32,
    pub(crate) time: f32,
    pub(crate) events: Vec<AvatarEvent>,
    pub(crate) peak_y: f32,
    pub(crate) roll_dir: Vec2,
    pub(crate) roll_speed: f32,
    pub(crate) roll_time: f32,
    pub(crate) roll_steer: f32,
    /// Seconds left in which a crouch tap turns the next landing into a roll.
    pub(crate) roll_buffer: f32,
    pub(crate) wall_cooldown: f32,
    pub(crate) last_wall_n: Vec2,
    /// Legs tucked in the air (coil jump).
    pub(crate) tuck: bool,
}

impl Avatar {
    /// New avatar standing at `pos` (feet), facing `yaw`.
    #[must_use]
    pub fn new(pos: Vec3, yaw: f32) -> Self {
        let tuning = AvatarTuning::default();
        Self {
            pos,
            vel: Vec3::ZERO,
            yaw,
            mode: AvatarMode::Walk,
            mode_time: 0.0,
            tuning,
            health: 100.0,
            stamina: 1.0,
            stamina_external: false,
            breath: tuning.breath_max,
            grounded: true,
            board: None,
            jetpack: Jetpack::default(),
            prev: AvatarInput::default(),
            air_jumps: 1,
            coyote: 0.0,
            jump_buffer: 0.0,
            double_tap: 0.0,
            slide_dir: Vec2::ZERO,
            slide_cooldown: 0.0,
            recover: 0.0,
            roll: None,
            wall_n: Vec2::ZERO,
            mantle: None,
            hang: None,
            wing: Wing::default(),
            gait: 0.0,
            lean: Vec2::ZERO,
            last_accel: Vec2::ZERO,
            aim_pitch: 0.0,
            time: 0.0,
            events: Vec::new(),
            peak_y: pos.y,
            roll_dir: Vec2::ZERO,
            roll_speed: 0.0,
            roll_time: 0.0,
            roll_steer: 0.0,
            roll_buffer: 0.0,
            wall_cooldown: 0.0,
            last_wall_n: Vec2::ZERO,
            tuck: false,
        }
    }

    /// Events raised by the last [`Avatar::step_120hz`].
    #[must_use]
    pub fn events(&self) -> &[AvatarEvent] {
        &self.events
    }

    /// Highest feet height since the last take-off (jump-height measurement).
    #[must_use]
    pub fn peak_height(&self) -> f32 {
        self.peak_y
    }

    /// Continuous stamina change (sprint drain < 0, regen > 0), skipped when
    /// an outside survival model owns the meter.
    pub(crate) fn stamina_over_time(&mut self, rate: f32, dt: f32) {
        if !self.stamina_external {
            self.stamina = (self.stamina + rate * dt).clamp(0.0, 1.0);
        }
    }

    pub(crate) fn set_mode(&mut self, m: AvatarMode) {
        if !matches!(
            m,
            AvatarMode::Walk | AvatarMode::Sprint | AvatarMode::Crouch
        ) {
            self.roll = None;
        }
        if self.mode != m {
            self.mode = m;
            self.mode_time = 0.0;
        }
    }

    pub(crate) fn emit(&mut self, e: AvatarEvent) {
        self.events.push(e);
    }

    /// Teleport (respawn, leaving a car).
    pub fn place(&mut self, pos: Vec3, yaw: f32) {
        self.pos = pos;
        self.yaw = yaw;
        self.vel = Vec3::ZERO;
        self.mantle = None;
        self.hang = None;
        self.board = None;
        self.set_mode(AvatarMode::Walk);
    }

    /// Hand the body to a skateboard rig owned by the game (`Skate` / `Grind`
    /// modes: this rig stands still and the game writes `pos` / `yaw` / `mode`).
    pub fn enter_skate(&mut self) {
        self.vel = Vec3::ZERO;
        self.mantle = None;
        self.board = None;
        self.grounded = true;
        self.set_mode(AvatarMode::Skate);
    }

    /// Mode change requested by an external rig (skateboard): `Skate` / `Grind`.
    pub fn set_external_mode(&mut self, m: AvatarMode) {
        self.set_mode(m);
    }

    /// Hand control to a vehicle (the body is hidden / seated by the game).
    pub fn enter_vehicle(&mut self) {
        self.vel = Vec3::ZERO;
        self.mantle = None;
        self.board = None;
        self.set_mode(AvatarMode::Driving);
    }

    /// Leave a vehicle at `pos` (feet), keeping some of the car's velocity.
    pub fn exit_vehicle(&mut self, pos: Vec3, yaw: f32, vel: Vec3) {
        self.place(pos, yaw);
        self.vel = flat(vel) * 0.5;
        self.set_mode(AvatarMode::Air);
        self.grounded = false;
    }

    /// Put the hero straight onto a board in the water (for scripted starts).
    pub fn start_paddling(&mut self, world: &dyn WorldQuery, t: f32) {
        let b = SurfBoard::new(self.pos, self.yaw, world, t);
        self.pos = b.rider_feet();
        self.board = Some(b);
        self.set_mode(AvatarMode::Paddle);
        self.emit(AvatarEvent::PaddleOut);
    }

    /// Advance one fixed 1/120 s tick. `t` is the world time (waves).
    pub fn step_120hz(&mut self, input: &AvatarInput, world: &dyn WorldQuery, t: f32) {
        let dt = SIM_DT;
        self.events.clear();
        self.time = t;
        self.mode_time += dt;
        self.aim_pitch = input.aim_pitch;
        let mut inp = *input;
        let l = inp.mv.length();
        if !inp.mv.is_finite() {
            inp.mv = Vec2::ZERO;
        } else if l > 1.0 {
            inp.mv /= l;
        }
        let pressed = Pressed {
            jump: inp.jump && !self.prev.jump,
            wingsuit: inp.wingsuit && !self.prev.wingsuit,
            surf: inp.surf && !self.prev.surf,
            crouch: inp.crouch && !self.prev.crouch,
            pump: inp.pump && !self.prev.pump,
            jetpack: inp.jetpack && !self.prev.jetpack,
            dodge: inp.dodge && !self.prev.dodge,
        };
        self.jump_buffer = if pressed.jump {
            0.12
        } else {
            (self.jump_buffer - dt).max(0.0)
        };
        self.double_tap = (self.double_tap - dt).max(0.0);
        self.slide_cooldown = (self.slide_cooldown - dt).max(0.0);
        self.wall_cooldown = (self.wall_cooldown - dt).max(0.0);
        self.roll_buffer = if pressed.crouch {
            moves::ROLL_WINDOW
        } else {
            (self.roll_buffer - dt).max(0.0)
        };
        let before = self.pos;

        let mut pressed = pressed;
        if pressed.jetpack && self.mode != AvatarMode::Jetpack && self.can_light_jetpack() {
            self.light_jetpack();
            pressed.jetpack = false;
        } else if self.mode != AvatarMode::Jetpack {
            self.refuel_jetpack(dt);
        }
        match self.mode {
            AvatarMode::Driving | AvatarMode::Skate | AvatarMode::Grind => {}
            AvatarMode::Jetpack => self.step_jetpack(&inp, pressed, world, dt),
            AvatarMode::Wingsuit | AvatarMode::Parachute => {
                self.step_flight(&inp, pressed, world, dt)
            }
            AvatarMode::Swim | AvatarMode::Dive => self.step_swim(&inp, pressed, world, t, dt),
            AvatarMode::Paddle | AvatarMode::Surf => self.step_board(&inp, pressed, world, t, dt),
            AvatarMode::Wipeout => self.step_wipeout(&inp, world, t, dt),
            AvatarMode::Roll => self.step_roll(&inp, world, t, dt),
            AvatarMode::WallRun => self.step_wallrun(&inp, pressed, world, dt),
            _ => self.step_ground(&inp, pressed, world, t, dt),
        }

        if !self.pos.is_finite() || !self.vel.is_finite() {
            // never let a bad sample poison the hero: fall back to the last good state
            self.pos = before;
            self.vel = Vec3::ZERO;
        }
        if matches!(
            self.mode,
            AvatarMode::Air | AvatarMode::Jetpack | AvatarMode::WallRun
        ) {
            self.peak_y = self.peak_y.max(self.pos.y);
        }
        // gait phase advances with distance travelled (stride grows with speed)
        let hs = flat(self.vel).length();
        let stride = 1.3 + 0.13 * hs;
        if self.grounded
            && matches!(
                self.mode,
                AvatarMode::Walk | AvatarMode::Sprint | AvatarMode::Crouch
            )
        {
            self.gait = (self.gait + hs * dt / (2.0 * stride)).fract();
        } else if matches!(
            self.mode,
            AvatarMode::Swim | AvatarMode::Paddle | AvatarMode::Climb
        ) {
            self.gait = (self.gait + dt * (0.6 + hs * 0.3)).fract();
        }
        self.prev = inp;
    }

    /// Face towards a horizontal direction at a bounded turn rate.
    pub(crate) fn turn_towards(&mut self, dir: Vec2, rate: f32, dt: f32) {
        if dir.length_squared() < 1e-6 {
            return;
        }
        let target = dir.x.atan2(dir.y);
        let d = wrap_pi(target - self.yaw);
        let step = rate * dt;
        self.yaw = wrap_pi(self.yaw + d.clamp(-step, step));
    }

    pub(crate) fn fwd2(&self) -> Vec2 {
        yaw_fwd2(self.yaw)
    }

    /// Everything the character renderer needs.
    #[must_use]
    pub fn anim(&self) -> AnimState {
        let (pos, yaw, lean) = match (&self.board, self.mode) {
            (Some(b), AvatarMode::Paddle | AvatarMode::Surf) => {
                (b.rider_feet(), b.yaw, Vec2::new(b.roll, b.pitch))
            }
            _ => (self.pos, self.yaw, self.lean),
        };
        let (action, action_id) = match (self.mantle, self.roll, self.mode) {
            (Some(m), _, _) => ((m.t / m.dur).clamp(0.0, 1.0), 0),
            // forward landing roll out of a glide (hero anim action 6)
            (None, Some((t, d)), _) => ((t / d).clamp(0.0, 1.0), 6),
            // 6 = whole-body forward roll (combat uses 1-5)
            (None, None, AvatarMode::Roll) => (
                (self.mode_time / self.roll_time.max(1e-3)).clamp(0.0, 1.0),
                6,
            ),
            _ => (-1.0, 0),
        };
        AnimState {
            mode: self.mode,
            pos,
            yaw,
            velocity: self.vel,
            speed: flat(self.vel).length(),
            grounded: self.grounded,
            lean,
            mode_time: self.mode_time,
            gait_phase: self.gait,
            aim_pitch: self.aim_pitch,
            action,
            action_id,
            board: None,
        }
    }

    /// The traversal move in progress (hand / foot targets for the pose).
    #[must_use]
    pub fn traversal(&self) -> Traversal {
        if let Some(m) = self.mantle {
            return Traversal::Mantle {
                from: m.from,
                to: m.to,
                edge: m.edge,
                progress: (m.t / m.dur).clamp(0.0, 1.0),
                vault: m.vault,
            };
        }
        if self.mode == AvatarMode::Climb {
            if let Some(h) = self.hang {
                let into = -h.wall_n;
                let p = self.pos + Vec3::new(into.x, 0.0, into.y) * (self.tuning.radius + 0.08);
                return Traversal::Hang {
                    edge: Vec3::new(p.x, h.edge_y, p.z),
                    wall_n: h.wall_n,
                };
            }
            return Traversal::Climb {
                wall_n: self.wall_n,
            };
        }
        Traversal::None
    }

    /// Hanging from a ledge.
    #[must_use]
    pub fn hanging(&self) -> bool {
        self.mode == AvatarMode::Climb && self.hang.is_some()
    }

    /// Wingsuit glide ratio (L/D) of the last tick, 0 when not flying.
    #[must_use]
    pub fn glide_ratio(&self) -> f32 {
        if self.mode == AvatarMode::Wingsuit {
            self.wing.glide_ratio
        } else {
            0.0
        }
    }

    /// FNV digest of the replay-relevant state (determinism tests).
    #[must_use]
    pub fn digest(&self) -> u64 {
        let mut d = Digest::default();
        d.v3(self.pos);
        d.v3(self.vel);
        d.f(self.yaw);
        d.f(self.stamina);
        d.f(self.breath);
        d.bytes(&[self.mode as u8, self.air_jumps]);
        if let Some(b) = &self.board {
            d.v3(b.pos);
            d.f(b.yaw);
        }
        d.0
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Pressed {
    pub jump: bool,
    pub wingsuit: bool,
    pub surf: bool,
    pub crouch: bool,
    pub pump: bool,
    pub jetpack: bool,
    pub dodge: bool,
}

#[cfg(test)]
mod tests;
