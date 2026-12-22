//! Clean-room `MPL-2.0` Skate physics & trick-combo engine.
//!
//! Decoupled from rendering/ECS so it can run deterministically at `120 Hz`
//! (`2` fixed physics ticks per `60 Hz` pad poll) in both live gameplay and
//! headless `foreplay-porthost` / `foreplay-verifier` oracle harnesses.

pub mod board;
pub mod flickit;

use bevy_math::Vec3;
use foreplay_ir::FeelSpecKnob;
use serde::{Deserialize, Serialize};

pub use board::{
    BoardMotionState, DECK_GROUND_HEIGHT, FIXED_DT, FIXED_STEP_HZ, FIXED_TICKS_PER_INPUT_POLL,
    FlowMeter, GrindKind, GrindSpline, INPUT_POLL_HZ, MIXAMO_BONE_NAMES, ManualBalancePid,
    ManualKind, RagdollMode, RevertWindow, SKATER_BONE_COUNT, SkateHybridMode, SkateboardState,
    SkaterRagdollState, SurfaceMaterial, SurfaceProfile, WallRideState, WallSurface,
    balance_drift_scale, wrap_angle_pi,
};
pub use flickit::{
    COMPONENT_FILTER_THRESHOLD, DEFAULT_ANTICIPATION_GATE, DEFAULT_MAX_GAP,
    DEFAULT_RADIAL_DEADZONE, DEFAULT_RADIAL_GAIN, FlickItConfig, FlickItRecognizer,
    GestureCandidates, MAX_TRICK_CANDIDATES, MirrorState, PatternNode, STICK_HISTORY_LEN, Stance,
    Stick2, StickRingBuffer, TRICK_PATTERNS, TrickCandidate, TrickIntent, TrickKind, TrickPattern,
    ZERO_EPSILON, normalize_stick,
};

use flickit::{fnv1a_u32, fnv1a_u64};

/// Data-driven tuning parameters for the Skate physics & Flick-It engine.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct SkateTuning {
    /// World vertical gravity (`m/s^2`, default `-9.8`).
    pub gravity: f32,
    /// Base vertical pop impulse (`m/s`, default `5.4`).
    pub pop_impulse: f32,
    /// Forward push impulse per push stroke (`m/s`, default `2.6`).
    pub push_impulse: f32,
    /// Maximum flatground push speed (`m/s`, default `11.5`).
    pub max_speed: f32,
    /// Roll angular speed for flip tricks (`rad/s`, default `12.566371`).
    pub flip_angular_speed: f32,
    /// Yaw angular speed for shuvit tricks (`rad/s`, default `6.2831855`).
    pub shuv_angular_speed: f32,
    /// Carve steering yaw rate (`rad/s`, default `2.4`).
    pub carve_turn_rate: f32,
    /// Lateral grip multiplier while powersliding (`0.22` default).
    pub powerslide_grip_scale: f32,
    /// Manual balance PID proportional gain.
    pub manual_pid_kp: f32,
    /// Manual balance PID integral gain.
    pub manual_pid_ki: f32,
    /// Manual balance PID derivative gain.
    pub manual_pid_kd: f32,
    /// Maximum radial lock-in distance to a `GrindSpline` (`m`, default `0.38`).
    pub grind_lock_radius: f32,
    /// Downward landing impact speed threshold that triggers a ragdoll wipeout (`m/s`, default `14.0`).
    pub wipeout_impact_threshold: f32,
    /// Duration of ragdoll wipeout before returning to animated state (`s`, default `1.5`).
    pub wipeout_recovery_secs: f32,
    /// Unified physics & combo-chaining profile (`PureSim`, `HybridPro`, `ArcadeCombo`).
    pub hybrid_mode: SkateHybridMode,
    /// Base THPS revert grace window (`s`, default `0.55`; scaled by `0.85^revert_count`).
    pub revert_base_secs: f32,
    /// Horizontal speed retention multiplier when triggering a revert (`0.88` default).
    pub revert_speed_scrub: f32,
    /// Exponent applied to repeat balance drift `(1.0 + alpha * repeat_count)^exp` (`1.35` default).
    pub balance_repeat_exponent: f32,
    /// Base Flow meter gain per cleanly landed trick (`25.0` default).
    pub flow_gain_per_trick: f32,
    /// Vertical pop impulse multiplier while `uber_tricky_active` (`1.25` default).
    pub uber_pop_multiplier: f32,
    /// Flip/shuvit/air spin multiplier while `uber_tricky_active` (`1.35` default).
    pub uber_spin_multiplier: f32,
    /// Active duration of Uber Tricky boost once Flow hits `100.0` (`8.0 s` default).
    pub uber_duration_secs: f32,
    /// Gravity multiplier while wallriding (`0.45` default).
    pub wallride_gravity_scale: f32,
    /// Upward pop impulse when executing a wallplant (`m/s`, default `5.8`).
    pub wallplant_pop_impulse: f32,
    /// Outward kick impulse along wall normal on wallplant (`m/s`, default `4.5`).
    pub wallplant_kick_impulse: f32,
    /// Per-wall cooldown after wallplant/exit (`s`, default `0.25`).
    pub wallplant_cooldown_secs: f32,
    /// Flick-It stick normalization and gesture matching configuration.
    pub flickit: FlickItConfig,
}

impl Default for SkateTuning {
    fn default() -> Self {
        Self {
            gravity: -9.8,
            pop_impulse: 5.4,
            push_impulse: 2.6,
            max_speed: 11.5,
            flip_angular_speed: std::f32::consts::TAU * 2.0,
            shuv_angular_speed: std::f32::consts::TAU,
            carve_turn_rate: 2.4,
            powerslide_grip_scale: 0.22,
            manual_pid_kp: 14.0,
            manual_pid_ki: 1.5,
            manual_pid_kd: 3.2,
            grind_lock_radius: 0.38,
            wipeout_impact_threshold: 14.0,
            wipeout_recovery_secs: 1.5,
            hybrid_mode: SkateHybridMode::PureSim,
            revert_base_secs: 0.55,
            revert_speed_scrub: 0.88,
            balance_repeat_exponent: 1.35,
            flow_gain_per_trick: 25.0,
            uber_pop_multiplier: 1.25,
            uber_spin_multiplier: 1.35,
            uber_duration_secs: 8.0,
            wallride_gravity_scale: 0.45,
            wallplant_pop_impulse: 5.8,
            wallplant_kick_impulse: 4.5,
            wallplant_cooldown_secs: 0.25,
            flickit: FlickItConfig::default(),
        }
    }
}

impl SkateTuning {
    /// Export tuning parameters as `foreplay-ir` `FeelSpecKnob`s for live editor & agent tuning.
    #[must_use]
    pub fn to_feel_spec_knobs(&self) -> Vec<FeelSpecKnob> {
        vec![
            FeelSpecKnob {
                key: "skate.gravity".into(),
                intent: "Vertical gravitational acceleration controlling airtime and floatiness"
                    .into(),
                unit: "m/s^2".into(),
                min: -20.0,
                max: -4.0,
                default_value: f64::from(self.gravity),
            },
            FeelSpecKnob {
                key: "skate.pop_impulse".into(),
                intent: "Base vertical pop velocity on ollie and flip tricks".into(),
                unit: "m/s".into(),
                min: 2.5,
                max: 9.0,
                default_value: f64::from(self.pop_impulse),
            },
            FeelSpecKnob {
                key: "skate.push_impulse".into(),
                intent: "Forward speed gained per skate push".into(),
                unit: "m/s".into(),
                min: 0.5,
                max: 6.0,
                default_value: f64::from(self.push_impulse),
            },
            FeelSpecKnob {
                key: "skate.max_speed".into(),
                intent: "Top flatground rolling speed cap".into(),
                unit: "m/s".into(),
                min: 5.0,
                max: 20.0,
                default_value: f64::from(self.max_speed),
            },
            FeelSpecKnob {
                key: "skate.flip_angular_speed".into(),
                intent: "Deck roll angular speed during kickflips and heelflips".into(),
                unit: "rad/s".into(),
                min: 6.0,
                max: 25.0,
                default_value: f64::from(self.flip_angular_speed),
            },
            FeelSpecKnob {
                key: "skate.shuv_angular_speed".into(),
                intent: "Deck yaw angular speed during shuvits and 360 flips".into(),
                unit: "rad/s".into(),
                min: 3.0,
                max: 16.0,
                default_value: f64::from(self.shuv_angular_speed),
            },
            FeelSpecKnob {
                key: "skate.carve_turn_rate".into(),
                intent: "Truck carving yaw rate on left-stick steering".into(),
                unit: "rad/s".into(),
                min: 0.8,
                max: 5.0,
                default_value: f64::from(self.carve_turn_rate),
            },
            FeelSpecKnob {
                key: "skate.powerslide_grip_scale".into(),
                intent: "Lateral grip multiplier during powerslides".into(),
                unit: "ratio".into(),
                min: 0.05,
                max: 0.80,
                default_value: f64::from(self.powerslide_grip_scale),
            },
            FeelSpecKnob {
                key: "skate.manual_pid_kp".into(),
                intent: "Proportional pitch stabilization gain during manuals".into(),
                unit: "1/s^2".into(),
                min: 4.0,
                max: 30.0,
                default_value: f64::from(self.manual_pid_kp),
            },
            FeelSpecKnob {
                key: "skate.manual_pid_kd".into(),
                intent: "Derivative pitch damping gain during manuals".into(),
                unit: "1/s".into(),
                min: 0.5,
                max: 10.0,
                default_value: f64::from(self.manual_pid_kd),
            },
            FeelSpecKnob {
                key: "skate.grind_lock_radius".into(),
                intent: "Maximum distance from rail spline for grind lock-in".into(),
                unit: "m".into(),
                min: 0.15,
                max: 0.80,
                default_value: f64::from(self.grind_lock_radius),
            },
            FeelSpecKnob {
                key: "skate.wipeout_impact_threshold".into(),
                intent: "Vertical landing impact speed that triggers a ragdoll wipeout".into(),
                unit: "m/s".into(),
                min: 6.0,
                max: 25.0,
                default_value: f64::from(self.wipeout_impact_threshold),
            },
            FeelSpecKnob {
                key: "skate.flickit.radial_deadzone".into(),
                intent: "Right-stick radial deadzone radius".into(),
                unit: "ratio".into(),
                min: 0.05,
                max: 0.45,
                default_value: f64::from(self.flickit.radial_deadzone),
            },
            FeelSpecKnob {
                key: "skate.flickit.anticipation_gate".into(),
                intent: "Minimum normalized stick magnitude required to arm a pop".into(),
                unit: "ratio".into(),
                min: 0.50,
                max: 0.99,
                default_value: f64::from(self.flickit.anticipation_gate),
            },
            FeelSpecKnob {
                key: "skate.flickit.stick_multiplier".into(),
                intent: "Per-stick sensitivity multiplier".into(),
                unit: "ratio".into(),
                min: 0.40,
                max: 1.20,
                default_value: f64::from(self.flickit.stick_multiplier),
            },
            FeelSpecKnob {
                key: "skate.hybrid_mode".into(),
                intent: "Unified mode: 0=PureSim, 1=HybridPro, 2=ArcadeCombo".into(),
                unit: "mode".into(),
                min: 0.0,
                max: 2.0,
                default_value: self.hybrid_mode.to_knob_index(),
            },
            FeelSpecKnob {
                key: "skate.revert_base_secs".into(),
                intent: "THPS post-landing revert-to-manual grace window duration".into(),
                unit: "s".into(),
                min: 0.0,
                max: 1.2,
                default_value: f64::from(self.revert_base_secs),
            },
            FeelSpecKnob {
                key: "skate.balance_repeat_exponent".into(),
                intent: "Exponent tightening manual/grind instability on repeated combo links"
                    .into(),
                unit: "exp".into(),
                min: 1.0,
                max: 2.5,
                default_value: f64::from(self.balance_repeat_exponent),
            },
            FeelSpecKnob {
                key: "skate.flow_gain_per_trick".into(),
                intent: "Base SSX Flow meter gain per cleanly landed trick".into(),
                unit: "flow".into(),
                min: 5.0,
                max: 60.0,
                default_value: f64::from(self.flow_gain_per_trick),
            },
            FeelSpecKnob {
                key: "skate.uber_pop_multiplier".into(),
                intent: "Vertical pop multiplier granted while Uber Tricky is active".into(),
                unit: "mult".into(),
                min: 1.0,
                max: 2.0,
                default_value: f64::from(self.uber_pop_multiplier),
            },
            FeelSpecKnob {
                key: "skate.uber_spin_multiplier".into(),
                intent: "Flip and spin angular rate multiplier while Uber Tricky is active".into(),
                unit: "mult".into(),
                min: 1.0,
                max: 2.5,
                default_value: f64::from(self.uber_spin_multiplier),
            },
            FeelSpecKnob {
                key: "skate.wallride_gravity_scale".into(),
                intent: "Gravity multiplier during parabolic wallride arcs".into(),
                unit: "ratio".into(),
                min: 0.1,
                max: 1.0,
                default_value: f64::from(self.wallride_gravity_scale),
            },
            FeelSpecKnob {
                key: "skate.wallplant_pop_impulse".into(),
                intent: "Vertical rebound velocity on wallplant kick-off".into(),
                unit: "m/s".into(),
                min: 2.0,
                max: 12.0,
                default_value: f64::from(self.wallplant_pop_impulse),
            },
            FeelSpecKnob {
                key: "skate.wallplant_kick_impulse".into(),
                intent: "Outward wall-normal rebound impulse on wallplant".into(),
                unit: "m/s".into(),
                min: 1.0,
                max: 10.0,
                default_value: f64::from(self.wallplant_kick_impulse),
            },
        ]
    }

    /// Apply a live `FeelSpec` knob override by key. Returns `true` if recognized.
    pub fn apply_feel_spec_knob(&mut self, key: &str, value: f64) -> bool {
        if !value.is_finite() {
            return false;
        }
        let v = value as f32;
        match key {
            "skate.gravity" => self.gravity = v.clamp(-20.0, -4.0),
            "skate.pop_impulse" => self.pop_impulse = v.clamp(2.5, 9.0),
            "skate.push_impulse" => self.push_impulse = v.clamp(0.5, 6.0),
            "skate.max_speed" => self.max_speed = v.clamp(5.0, 20.0),
            "skate.flip_angular_speed" => self.flip_angular_speed = v.clamp(6.0, 25.0),
            "skate.shuv_angular_speed" => self.shuv_angular_speed = v.clamp(3.0, 16.0),
            "skate.carve_turn_rate" => self.carve_turn_rate = v.clamp(0.8, 5.0),
            "skate.powerslide_grip_scale" => self.powerslide_grip_scale = v.clamp(0.05, 0.80),
            "skate.manual_pid_kp" => self.manual_pid_kp = v.clamp(4.0, 30.0),
            "skate.manual_pid_kd" => self.manual_pid_kd = v.clamp(0.5, 10.0),
            "skate.grind_lock_radius" => self.grind_lock_radius = v.clamp(0.15, 0.80),
            "skate.wipeout_impact_threshold" => self.wipeout_impact_threshold = v.clamp(6.0, 25.0),
            "skate.flickit.radial_deadzone" => self.flickit.radial_deadzone = v.clamp(0.05, 0.45),
            "skate.flickit.anticipation_gate" => {
                self.flickit.anticipation_gate = v.clamp(0.50, 0.99)
            }
            "skate.flickit.stick_multiplier" => self.flickit.stick_multiplier = v.clamp(0.40, 1.20),
            "skate.hybrid_mode" => self.hybrid_mode = SkateHybridMode::from_knob_index(value),
            "skate.revert_base_secs" => self.revert_base_secs = v.clamp(0.0, 1.2),
            "skate.balance_repeat_exponent" => self.balance_repeat_exponent = v.clamp(1.0, 2.5),
            "skate.flow_gain_per_trick" => self.flow_gain_per_trick = v.clamp(5.0, 60.0),
            "skate.uber_pop_multiplier" => self.uber_pop_multiplier = v.clamp(1.0, 2.0),
            "skate.uber_spin_multiplier" => self.uber_spin_multiplier = v.clamp(1.0, 2.5),
            "skate.wallride_gravity_scale" => self.wallride_gravity_scale = v.clamp(0.1, 1.0),
            "skate.wallplant_pop_impulse" => self.wallplant_pop_impulse = v.clamp(2.0, 12.0),
            "skate.wallplant_kick_impulse" => self.wallplant_kick_impulse = v.clamp(1.0, 10.0),
            _ => return false,
        }
        true
    }
}

/// Per-frame player controller input to `SkateWorld`.
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct SkateInput {
    /// Left analog stick (carve steering, air spin, grind lateral pop-out).
    pub left_stick: Stick2,
    /// Right analog stick (Flick-It gestures and manual balance).
    pub right_stick: Stick2,
    /// Forward push stroke button.
    pub push: bool,
    /// Powerslide / revert button.
    pub powerslide: bool,
    /// Toggle switch stance edge trigger.
    pub switch_stance: bool,
    /// Board grab button (stabilizes deck flip in air).
    pub grab: bool,
}

/// Domain events emitted during `SkateWorld` stepping for audio, VFX, HUD, and scoring.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub enum SkateEvent {
    TrickTriggered {
        trick: TrickKind,
        stance: Stance,
        score: f32,
    },
    ManualEntered {
        kind: ManualKind,
    },
    ManualExited {
        kind: ManualKind,
        duration_secs: f32,
    },
    GrindLocked {
        rail_id: u32,
        kind: GrindKind,
    },
    GrindPoppedOut {
        rail_id: u32,
        kind: GrindKind,
        duration_secs: f32,
    },
    Landed {
        clean: bool,
        trick: Option<TrickKind>,
        combo_count: u32,
        combo_points: u32,
    },
    Wipeout {
        impact_impulse: f32,
        lost_combo_points: u32,
    },
    Recovered,
    RevertTriggered {
        revert_count: u32,
        speed_after: f32,
    },
    SpineTransferred {
        preserved_speed: f32,
    },
    AcidDropped {
        drop_height: f32,
        bank_angle_rad: f32,
        converted_speed: f32,
    },
    WallRideEntered {
        wall_id: u32,
    },
    Wallplanted {
        wall_id: u32,
        impulse: Vec3,
    },
    UberTrickyActivated {
        flow_value: f32,
    },
    ComboBanked {
        combo_count: u32,
        combo_points: u32,
    },
}

/// Complete, bit-exact rollback snapshot of a `SkateWorld`.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct SkateSnapshot {
    pub tick: u64,
    pub board: SkateboardState,
    pub flickit: FlickItRecognizer,
    pub ragdoll: SkaterRagdollState,
    pub combo_count: u32,
    pub combo_points: u32,
    pub total_score: u32,
    pub active_trick: Option<TrickKind>,
    pub revert_window: RevertWindow,
    pub wall_ride: WallRideState,
    pub flow_meter: FlowMeter,
    pub manual_enter_count: u32,
    pub grind_enter_count: u32,
    pub pending_flow_tricks: Vec<TrickKind>,
}

impl SkateSnapshot {
    /// Deterministic FNV-1a 64-bit hash over exact IEEE-754 float bits and state enums.
    #[must_use]
    pub fn state_hash(&self) -> u64 {
        let mut h: u64 = 0xCBF2_9CE4_8422_2325;
        fnv1a_u64(&mut h, self.tick);
        self.board.hash_bits(&mut h);
        self.flickit.hash_bits(&mut h);
        self.ragdoll.hash_bits(&mut h);
        fnv1a_u32(&mut h, self.combo_count);
        fnv1a_u32(&mut h, self.combo_points);
        fnv1a_u32(&mut h, self.total_score);
        match self.active_trick {
            None => fnv1a_u32(&mut h, 0xFFFF_FFFF),
            Some(t) => fnv1a_u32(&mut h, t as u32),
        }
        self.revert_window.hash_bits(&mut h);
        self.wall_ride.hash_bits(&mut h);
        self.flow_meter.hash_bits(&mut h);
        fnv1a_u32(&mut h, self.manual_enter_count);
        fnv1a_u32(&mut h, self.grind_enter_count);
        fnv1a_u64(&mut h, self.pending_flow_tricks.len() as u64);
        for &t in &self.pending_flow_tricks {
            fnv1a_u32(&mut h, t as u32);
        }
        h
    }
}

/// Deterministic 120 Hz skate physics & trick-combo simulation world.
#[derive(Clone, Debug)]
pub struct SkateWorld {
    pub tuning: SkateTuning,
    pub board: SkateboardState,
    pub flickit: FlickItRecognizer,
    pub ragdoll: SkaterRagdollState,
    pub rails: Vec<GrindSpline>,
    pub walls: Vec<WallSurface>,
    pub tick: u64,
    pub combo_count: u32,
    pub combo_points: u32,
    pub total_score: u32,
    pub active_trick: Option<TrickKind>,
    pub revert_window: RevertWindow,
    pub wall_ride: WallRideState,
    pub flow_meter: FlowMeter,
    pub manual_enter_count: u32,
    pub grind_enter_count: u32,
    pub pending_flow_tricks: Vec<TrickKind>,
}

impl Default for SkateWorld {
    fn default() -> Self {
        Self::new(SkateTuning::default())
    }
}

impl SkateWorld {
    /// Create a new skate world with the given tuning parameters.
    #[must_use]
    pub fn new(tuning: SkateTuning) -> Self {
        let mut board = SkateboardState::new();
        board.manual_pid = ManualBalancePid::new(
            tuning.manual_pid_kp,
            tuning.manual_pid_ki,
            tuning.manual_pid_kd,
        );
        Self {
            flickit: FlickItRecognizer::new(tuning.flickit),
            tuning,
            board,
            ragdoll: SkaterRagdollState::new(),
            rails: Vec::new(),
            walls: Vec::new(),
            tick: 0,
            combo_count: 0,
            combo_points: 0,
            total_score: 0,
            active_trick: None,
            revert_window: RevertWindow::default(),
            wall_ride: WallRideState::default(),
            flow_meter: FlowMeter::new(),
            manual_enter_count: 0,
            grind_enter_count: 0,
            pending_flow_tricks: Vec::new(),
        }
    }

    /// Switch the unified `SkateHybridMode` at runtime.
    pub fn set_hybrid_mode(&mut self, mode: SkateHybridMode) {
        self.tuning.hybrid_mode = mode;
    }

    /// Add a grindable rail or ledge spline to the world.
    pub fn add_rail(&mut self, rail: GrindSpline) {
        self.rails.push(rail);
    }

    /// Add a rideable vertical wall surface to the world.
    pub fn add_wall(&mut self, wall: WallSurface) {
        self.walls.push(wall);
    }

    /// Set the current ground surface material under the board.
    pub fn set_surface(&mut self, surface: SurfaceMaterial) {
        self.board.surface = surface;
    }

    /// Number of manual repeats already performed within the current unbanked combo.
    #[must_use]
    pub const fn manual_repeat_count(&self) -> u32 {
        self.manual_enter_count.saturating_sub(1)
    }

    /// Number of grind repeats already performed within the current unbanked combo.
    #[must_use]
    pub const fn grind_repeat_count(&self) -> u32 {
        self.grind_enter_count.saturating_sub(1)
    }

    /// Capture a bit-exact rollback snapshot.
    #[must_use]
    pub fn snapshot(&self) -> SkateSnapshot {
        SkateSnapshot {
            tick: self.tick,
            board: self.board.clone(),
            flickit: self.flickit.clone(),
            ragdoll: self.ragdoll.clone(),
            combo_count: self.combo_count,
            combo_points: self.combo_points,
            total_score: self.total_score,
            active_trick: self.active_trick,
            revert_window: self.revert_window,
            wall_ride: self.wall_ride,
            flow_meter: self.flow_meter.clone(),
            manual_enter_count: self.manual_enter_count,
            grind_enter_count: self.grind_enter_count,
            pending_flow_tricks: self.pending_flow_tricks.clone(),
        }
    }

    /// Restore world state bit-exactly from a previously captured `SkateSnapshot`.
    pub fn restore(&mut self, snapshot: SkateSnapshot) {
        self.tick = snapshot.tick;
        self.board = snapshot.board;
        self.flickit = snapshot.flickit;
        self.ragdoll = snapshot.ragdoll;
        self.combo_count = snapshot.combo_count;
        self.combo_points = snapshot.combo_points;
        self.total_score = snapshot.total_score;
        self.active_trick = snapshot.active_trick;
        self.revert_window = snapshot.revert_window;
        self.wall_ride = snapshot.wall_ride;
        self.flow_meter = snapshot.flow_meter;
        self.manual_enter_count = snapshot.manual_enter_count;
        self.grind_enter_count = snapshot.grind_enter_count;
        self.pending_flow_tricks = snapshot.pending_flow_tricks;
    }

    /// Execute one canonical `60 Hz` input frame (`2` fixed `120 Hz` physics ticks).
    pub fn step_input_frame(&mut self, input: SkateInput) -> Vec<SkateEvent> {
        let mut events = Vec::new();
        // Feed right-stick into the 60 Hz Flick-It ring buffer once per input poll.
        let trick_intent = if self.ragdoll.mode == RagdollMode::Animated {
            self.flickit
                .push_sample(input.right_stick, self.board.stance)
        } else {
            None
        };

        for subtick in 0..FIXED_TICKS_PER_INPUT_POLL {
            let sub_intent = if subtick == 0 { trick_intent } else { None };
            let sub_input = if subtick == 0 {
                input
            } else {
                SkateInput {
                    push: false,
                    switch_stance: false,
                    ..input
                }
            };
            self.step_fixed_internal(sub_input, sub_intent, &mut events);
        }
        events
    }

    /// Execute a single `120 Hz` fixed physics tick (`FIXED_DT`), sampling Flick-It inline.
    pub fn step_fixed(&mut self, input: SkateInput) -> Vec<SkateEvent> {
        let mut events = Vec::new();
        let trick_intent = if self.ragdoll.mode == RagdollMode::Animated {
            self.flickit
                .push_sample(input.right_stick, self.board.stance)
        } else {
            None
        };
        self.step_fixed_internal(input, trick_intent, &mut events);
        events
    }

    fn step_fixed_internal(
        &mut self,
        input: SkateInput,
        trick_intent: Option<TrickIntent>,
        events: &mut Vec<SkateEvent>,
    ) {
        let dt = FIXED_DT;
        self.tick += 1;
        self.board.grind_cooldown_secs = (self.board.grind_cooldown_secs - dt).max(0.0);
        self.wall_ride.step_cooldown(dt);
        self.flow_meter.step(dt, self.tuning.uber_duration_secs);

        // Sync PID gains from live FeelSpec tuning.
        self.board.manual_pid.kp = self.tuning.manual_pid_kp;
        self.board.manual_pid.ki = self.tuning.manual_pid_ki;
        self.board.manual_pid.kd = self.tuning.manual_pid_kd;
        self.flickit.config = self.tuning.flickit;

        // Handle ragdoll wipeout & recovery state.
        if self.ragdoll.mode != RagdollMode::Animated {
            self.step_wiped_out(dt, events);
            return;
        }

        if input.switch_stance && matches!(self.board.motion, BoardMotionState::Grounded) {
            self.board.stance = self.board.stance.toggle_switch();
        }

        // Handle trick pop from Grounded, Manual, Grinding, or WallRiding.
        if let Some(intent) = trick_intent {
            match self.board.motion {
                BoardMotionState::Grounded => {
                    self.trigger_pop(intent, events);
                }
                BoardMotionState::Manual {
                    kind,
                    duration_secs,
                } => {
                    events.push(SkateEvent::ManualExited {
                        kind,
                        duration_secs,
                    });
                    self.trigger_pop(intent, events);
                }
                BoardMotionState::Grinding {
                    rail_id,
                    kind,
                    duration_secs,
                    ..
                } => {
                    events.push(SkateEvent::GrindPoppedOut {
                        rail_id,
                        kind,
                        duration_secs,
                    });
                    let lateral = self.board.right() * (input.left_stick.x * 1.8);
                    self.board.velocity += lateral;
                    self.trigger_pop(intent, events);
                }
                BoardMotionState::WallRiding { .. } => {
                    if let Some(ev) = self.trigger_wallplant() {
                        events.push(ev);
                    }
                }
                BoardMotionState::Airborne | BoardMotionState::WipedOut => {}
            }
        }

        match self.board.motion {
            BoardMotionState::Grounded => self.step_grounded(input, dt, events),
            BoardMotionState::Manual {
                kind,
                duration_secs,
            } => {
                self.step_manual(input, kind, duration_secs, dt, events);
            }
            BoardMotionState::Airborne => self.step_airborne(input, dt, events),
            BoardMotionState::WallRiding {
                wall_id,
                duration_secs,
            } => {
                self.step_wallriding(input, wall_id, duration_secs, dt, events);
            }
            BoardMotionState::Grinding {
                rail_id,
                kind,
                param_t,
                direction_sign,
                balance,
                duration_secs,
            } => {
                self.step_grinding(
                    input,
                    rail_id,
                    kind,
                    param_t,
                    direction_sign,
                    balance,
                    duration_secs,
                    dt,
                    events,
                );
            }
            BoardMotionState::WipedOut => self.step_wiped_out(dt, events),
        }
    }

    /// Consume an open `RevertWindow` to chain an air/vert landing directly into a `Manual`.
    pub fn trigger_revert(&mut self, manual_kind: Option<ManualKind>) -> Vec<SkateEvent> {
        let mut events = Vec::new();
        if self.ragdoll.mode == RagdollMode::Animated
            && self.board.motion == BoardMotionState::Grounded
            && self.revert_window.is_open()
        {
            let kind = manual_kind.unwrap_or(ManualKind::TailManual);
            self.execute_revert_to_manual(kind, &mut events);
        }
        events
    }

    /// Execute an arcade button-style trick in `HybridPro` or `ArcadeCombo` modes.
    pub fn trigger_arcade_trick(&mut self, trick: TrickKind) -> Vec<SkateEvent> {
        let mut events = Vec::new();
        if self.tuning.hybrid_mode == SkateHybridMode::PureSim
            || self.ragdoll.mode != RagdollMode::Animated
        {
            return events;
        }
        let intent = TrickIntent {
            trick,
            score: 1.0,
            stance: self.board.stance,
            flick_velocity: 1.0,
        };
        match self.board.motion {
            BoardMotionState::Grounded => self.trigger_pop(intent, &mut events),
            BoardMotionState::Manual {
                kind,
                duration_secs,
            } => {
                events.push(SkateEvent::ManualExited {
                    kind,
                    duration_secs,
                });
                self.trigger_pop(intent, &mut events);
            }
            BoardMotionState::Grinding {
                rail_id,
                kind,
                duration_secs,
                ..
            } => {
                events.push(SkateEvent::GrindPoppedOut {
                    rail_id,
                    kind,
                    duration_secs,
                });
                self.trigger_pop(intent, &mut events);
            }
            BoardMotionState::WallRiding { .. } => {
                if let Some(ev) = self.trigger_wallplant() {
                    events.push(ev);
                }
            }
            BoardMotionState::Airborne | BoardMotionState::WipedOut => {}
        }
        events
    }

    /// Level deck pitch mid-air over back-to-back transitions (`THPS` Spine Transfer),
    /// conserving 94% of total speed and transferring momentum across `spine_normal`.
    pub fn trigger_spine_transfer(&mut self, spine_normal: Vec3) -> Option<SkateEvent> {
        if self.ragdoll.mode != RagdollMode::Animated
            || self.board.motion != BoardMotionState::Airborne
        {
            return None;
        }
        let n_xz = Vec3::new(spine_normal.x, 0.0, spine_normal.z).normalize_or_zero();
        let n = if n_xz.length_squared() > 1e-6 {
            n_xz
        } else {
            self.board.forward()
        };

        let speed_in = self.board.velocity.length();
        let preserved_speed = (speed_in * 0.94).max(3.0);

        let v_xz = Vec3::new(self.board.velocity.x, 0.0, self.board.velocity.z);
        let transferred_xz = if v_xz.length_squared() > 0.25 {
            if v_xz.dot(n) < 0.0 {
                v_xz - n * (2.0 * v_xz.dot(n))
            } else {
                v_xz
            }
        } else {
            n * (preserved_speed * 0.55)
        };
        let combined = Vec3::new(transferred_xz.x, self.board.velocity.y, transferred_xz.z);
        let dir = combined.normalize_or_zero();
        if dir.length_squared() > 1e-6 {
            self.board.velocity = dir * preserved_speed;
        } else {
            self.board.velocity = n * preserved_speed;
        }
        if transferred_xz.length_squared() > 1e-5 {
            self.board.yaw_rad = transferred_xz.x.atan2(transferred_xz.z);
        }

        // Smoothly slerp deck pitch toward level (0.0 rad) over 0.12 s, starting immediately.
        let initial_pitch = wrap_angle_pi(self.board.pitch_rad);
        self.board.spine_start_pitch_rad = initial_pitch * 0.75;
        self.board.pitch_rad = self.board.spine_start_pitch_rad;
        self.board.spine_total_secs = 0.12;
        self.board.spine_transfer_secs = 0.12;
        self.board.roll_rad *= 0.25;
        self.board.angular_velocity = Vec3::ZERO;

        self.combo_count += 1;
        self.combo_points += 250;

        Some(SkateEvent::SpineTransferred { preserved_speed })
    }

    /// Convert vertical fall energy from `drop_height` (`m`) onto a sloped bank (`bank_angle_rad`)
    /// into forward roll speed along the deck's forward direction, returning the new forward speed.
    pub fn apply_acid_drop(&mut self, drop_height: f32, bank_angle_rad: f32) -> f32 {
        let fall_from_height = (2.0 * self.tuning.gravity.abs() * drop_height.max(0.0)).sqrt();
        let fall_from_vel = (-self.board.velocity.y).max(0.0);
        let v_fall = fall_from_height.max(fall_from_vel);
        let v_horiz = self.board.speed_xz();

        let eta = self.tuning.hybrid_mode.acid_drop_efficiency();
        let bank_factor = bank_angle_rad.abs().sin().clamp(0.20, 1.0);
        let ramp_cap = self.tuning.max_speed * 2.2;
        let v_conv = (v_horiz * v_horiz + eta * v_fall * v_fall * bank_factor)
            .sqrt()
            .min(ramp_cap);

        let fwd = self.board.forward();
        self.board.velocity = fwd * v_conv;
        self.board.position.y = DECK_GROUND_HEIGHT;
        self.board.pitch_rad = 0.0;
        self.board.roll_rad = 0.0;
        self.board.angular_velocity = Vec3::ZERO;
        self.board.motion = BoardMotionState::Grounded;
        self.wall_ride.active = false;

        self.combo_count += 1;
        self.combo_points += 150;

        if self.tuning.hybrid_mode != SkateHybridMode::PureSim {
            self.revert_window.open(self.tuning.revert_base_secs);
        } else {
            let mut dummy = Vec::new();
            self.bank_active_combo(&mut dummy);
        }

        v_conv
    }

    /// Enter a wallride manually from an external wall collision probe.
    pub fn enter_wallride(&mut self, wall_id: u32, wall_normal: Vec3) -> Option<SkateEvent> {
        if self.ragdoll.mode != RagdollMode::Animated
            || self.board.motion != BoardMotionState::Airborne
            || !self.wall_ride.can_attach(wall_id)
        {
            return None;
        }
        let mut events = Vec::new();
        self.enter_wallride_internal(wall_id, wall_normal, self.board.position, &mut events);
        events.into_iter().next()
    }

    /// Kick off from an active wallride (`Wallplant`), applying upward + normal rebound impulse
    /// and setting a per-wall cooldown to prevent multi-pop exploits.
    pub fn trigger_wallplant(&mut self) -> Option<SkateEvent> {
        if self.ragdoll.mode != RagdollMode::Animated {
            return None;
        }
        let is_wallriding = self.wall_ride.active
            || matches!(self.board.motion, BoardMotionState::WallRiding { .. });
        if !is_wallriding {
            return None;
        }

        let n_raw = Vec3::new(
            self.wall_ride.wall_normal.x,
            0.0,
            self.wall_ride.wall_normal.z,
        )
        .normalize_or_zero();
        let n = if n_raw.length_squared() > 1e-6 {
            n_raw
        } else {
            -self.board.forward()
        };
        let t_raw = Vec3::new(
            self.wall_ride.wall_tangent.x,
            0.0,
            self.wall_ride.wall_tangent.z,
        )
        .normalize_or_zero();
        let t = if t_raw.length_squared() > 1e-6 {
            t_raw
        } else {
            Vec3::new(-n.z, 0.0, n.x)
        };

        let pop_mult = if self.flow_meter.uber_tricky_active {
            self.tuning.uber_pop_multiplier
        } else {
            1.0
        };
        let v_t = self.board.velocity.dot(t).max(0.0);
        let impulse = t * (v_t * 0.75)
            + n * self.tuning.wallplant_kick_impulse
            + Vec3::Y * (self.tuning.wallplant_pop_impulse * pop_mult);

        let wall_id = self.wall_ride.wall_id;
        self.board.velocity = impulse;
        let horiz = Vec3::new(impulse.x, 0.0, impulse.z);
        if horiz.length_squared() > 1e-5 {
            self.board.yaw_rad = horiz.x.atan2(horiz.z);
        }
        self.board.motion = BoardMotionState::Airborne;
        self.board.pitch_rad = 0.0;
        self.board.roll_rad = 0.0;
        self.wall_ride.end_ride(self.tuning.wallplant_cooldown_secs);

        self.combo_count += 1;
        self.combo_points += 350;

        Some(SkateEvent::Wallplanted { wall_id, impulse })
    }

    fn execute_revert_to_manual(&mut self, kind: ManualKind, events: &mut Vec<SkateEvent>) {
        self.revert_window.consume_revert();
        self.board.velocity *= self.tuning.revert_speed_scrub;
        self.board.powersliding = false;
        self.manual_enter_count += 1;
        self.combo_count += 1;
        self.combo_points += 100;

        self.board.manual_pid.reset();
        self.board.pitch_rad = match kind {
            ManualKind::TailManual => self.board.manual_pid.target_pitch_rad,
            ManualKind::NoseManual => -self.board.manual_pid.target_pitch_rad,
        };
        self.board.manual_entered_via_revert = true;
        self.board.manual_stick_engaged = false;
        self.board.motion = BoardMotionState::Manual {
            kind,
            duration_secs: 0.0,
        };

        events.push(SkateEvent::RevertTriggered {
            revert_count: self.revert_window.revert_count,
            speed_after: self.board.speed_xz(),
        });
        events.push(SkateEvent::ManualEntered { kind });
    }

    fn bank_active_combo(&mut self, events: &mut Vec<SkateEvent>) {
        if self.combo_count > 0 {
            let banked = self.combo_points * self.combo_count;
            self.total_score += banked;
            events.push(SkateEvent::ComboBanked {
                combo_count: self.combo_count,
                combo_points: banked,
            });
            self.combo_count = 0;
            self.combo_points = 0;
            self.active_trick = None;
        }
        self.manual_enter_count = 0;
        self.grind_enter_count = 0;
        self.revert_window.reset_combo();
        self.pending_flow_tricks.clear();
    }

    fn credit_pending_flow_tricks(&mut self, events: &mut Vec<SkateEvent>) {
        for trick in self.pending_flow_tricks.drain(..) {
            if self.flow_meter.record_clean_trick(
                trick,
                self.tuning.flow_gain_per_trick,
                self.tuning.uber_duration_secs,
            ) {
                events.push(SkateEvent::UberTrickyActivated {
                    flow_value: self.flow_meter.value,
                });
            }
        }
    }

    fn trigger_pop(&mut self, intent: TrickIntent, events: &mut Vec<SkateEvent>) {
        let pop_mult = if self.flow_meter.uber_tricky_active {
            self.tuning.uber_pop_multiplier
        } else {
            1.0
        };
        let spin_mult = if self.flow_meter.uber_tricky_active {
            self.tuning.uber_spin_multiplier
        } else {
            1.0
        };
        self.board.apply_pop_and_flip(
            intent,
            self.tuning.pop_impulse * pop_mult,
            self.tuning.flip_angular_speed * spin_mult,
            self.tuning.shuv_angular_speed * spin_mult,
        );
        self.active_trick = Some(intent.trick);
        self.pending_flow_tricks.push(intent.trick);
        self.revert_window.remaining_secs = 0.0;
        self.combo_count += 1;
        self.combo_points += intent.trick.base_points();
        events.push(SkateEvent::TrickTriggered {
            trick: intent.trick,
            stance: intent.stance,
            score: intent.score,
        });
    }

    fn step_grounded(&mut self, input: SkateInput, dt: f32, events: &mut Vec<SkateEvent>) {
        let profile = self.board.surface.profile();

        // Carve steering
        if input.left_stick.x.abs() > 0.08 {
            self.board.yaw_rad += input.left_stick.x * self.tuning.carve_turn_rate * dt;
        }

        let fwd = self.board.forward();
        let right = self.board.right();

        // Forward push stroke
        if input.push {
            let speed_fwd = self.board.velocity.dot(fwd);
            if speed_fwd < self.tuning.max_speed {
                let added = self
                    .tuning
                    .push_impulse
                    .min(self.tuning.max_speed - speed_fwd);
                self.board.velocity += fwd * added;
            }
        }

        // Powerslide vs normal carving grip
        let speed = self.board.speed_xz();
        self.board.powersliding = input.powerslide && speed > 1.2;

        let v_fwd = self.board.velocity.dot(fwd);
        let v_lat = self.board.velocity.dot(right);

        let decel = if self.board.powersliding {
            profile.powerslide_friction
        } else {
            profile.rolling_resistance
        };
        let new_v_fwd = if v_fwd.abs() <= decel * dt {
            0.0
        } else {
            v_fwd - v_fwd.signum() * decel * dt
        };

        let grip = if self.board.powersliding {
            profile.lateral_grip * self.tuning.powerslide_grip_scale
        } else {
            profile.lateral_grip
        };
        let lat_damp = (1.0 - grip * dt).clamp(0.0, 1.0);
        let new_v_lat = v_lat * lat_damp;

        self.board.velocity = fwd * new_v_fwd + right * new_v_lat;
        self.board.position += self.board.velocity * dt;
        self.board.position.y = DECK_GROUND_HEIGHT;

        // Relax pitch/roll smoothly back to flat
        self.board.pitch_rad *= (1.0 - 12.0 * dt).clamp(0.0, 1.0);
        self.board.roll_rad *= (1.0 - 12.0 * dt).clamp(0.0, 1.0);
        self.board.angular_velocity = Vec3::ZERO;

        let norm_rs = normalize_stick(input.right_stick, &self.tuning.flickit);

        // THPS RevertWindow: pressing revert (powerslide) within grace chains into a Manual!
        if self.revert_window.is_open() {
            if input.powerslide {
                let kind = if norm_rs.y > 0.15 {
                    ManualKind::NoseManual
                } else {
                    ManualKind::TailManual
                };
                self.execute_revert_to_manual(kind, events);
                return;
            }
            if self.revert_window.step(dt) {
                self.bank_active_combo(events);
            }
        }

        // Check manual entry: right stick deflected into manual band below anticipation gate.
        let rs_mag = norm_rs.length();
        if !self.board.powersliding
            && rs_mag >= 0.25
            && rs_mag < self.tuning.flickit.anticipation_gate
            && norm_rs.x.abs() < 0.35
            && norm_rs.y.abs() >= 0.25
        {
            let kind = if norm_rs.y < 0.0 {
                ManualKind::TailManual
            } else {
                ManualKind::NoseManual
            };
            self.revert_window.remaining_secs = 0.0;
            self.manual_enter_count += 1;
            self.board.manual_pid.reset();
            self.board.manual_entered_via_revert = false;
            self.board.manual_stick_engaged = false;
            self.board.pitch_rad = match kind {
                ManualKind::TailManual => self.board.manual_pid.target_pitch_rad,
                ManualKind::NoseManual => -self.board.manual_pid.target_pitch_rad,
            };
            self.board.motion = BoardMotionState::Manual {
                kind,
                duration_secs: 0.0,
            };
            events.push(SkateEvent::ManualEntered { kind });
        }
    }

    fn step_manual(
        &mut self,
        input: SkateInput,
        kind: ManualKind,
        duration_secs: f32,
        dt: f32,
        events: &mut Vec<SkateEvent>,
    ) {
        let profile = self.board.surface.profile();

        if input.left_stick.x.abs() > 0.08 {
            self.board.yaw_rad += input.left_stick.x * self.tuning.carve_turn_rate * 0.65 * dt;
        }
        let fwd = self.board.forward();
        let v_fwd = self.board.velocity.dot(fwd);
        let decel = profile.rolling_resistance * 1.15;
        let new_v_fwd = if v_fwd.abs() <= decel * dt {
            0.0
        } else {
            v_fwd - v_fwd.signum() * decel * dt
        };
        self.board.velocity = fwd * new_v_fwd;
        self.board.position += self.board.velocity * dt;
        self.board.position.y = DECK_GROUND_HEIGHT;

        // Pitch PID regulation with THPS repeat-scaled balance drift
        let norm_rs = normalize_stick(input.right_stick, &self.tuning.flickit);
        if norm_rs.length() >= 0.20 {
            self.board.manual_stick_engaged = true;
        }
        let repeat_count = self.manual_repeat_count();
        let drift_scale = balance_drift_scale(
            self.tuning.hybrid_mode.balance_repeat_alpha(),
            repeat_count,
            self.tuning.balance_repeat_exponent,
        );
        let pitch_acc = self.board.manual_pid.step_with_drift_scale(
            self.board.pitch_rad,
            norm_rs.y,
            kind,
            dt,
            drift_scale,
        );
        let new_duration = duration_secs + dt;
        let wobble = if drift_scale > 1.0 {
            1.5 * (drift_scale - 1.0) * (new_duration * (4.0 + drift_scale)).sin()
        } else {
            0.0
        };
        self.board.angular_velocity.x += (pitch_acc + wobble) * dt;
        self.board.angular_velocity.x *= (1.0 - 4.0 * dt).clamp(0.0, 1.0);
        self.board.pitch_rad += self.board.angular_velocity.x * dt;

        // Exit manual if stick returned to neutral or pitch exceeded balance limit
        let allow_release_exit = if self.board.manual_entered_via_revert {
            self.board.manual_stick_engaged || new_duration > 0.30
        } else {
            new_duration > 0.05
        };
        let stick_released = norm_rs.length() < 0.12 && allow_release_exit;
        let tipped_out = self.board.pitch_rad.abs() > self.board.manual_pid.max_pitch_rad;

        if stick_released || tipped_out {
            self.board.motion = BoardMotionState::Grounded;
            self.board.manual_pid.reset();
            self.board.manual_entered_via_revert = false;
            self.board.manual_stick_engaged = false;
            self.board.angular_velocity = Vec3::ZERO;
            events.push(SkateEvent::ManualExited {
                kind,
                duration_secs: new_duration,
            });
            self.bank_active_combo(events);
        } else {
            self.board.motion = BoardMotionState::Manual {
                kind,
                duration_secs: new_duration,
            };
        }
    }

    fn enter_wallride_internal(
        &mut self,
        wall_id: u32,
        wall_normal: Vec3,
        contact_pt: Vec3,
        events: &mut Vec<SkateEvent>,
    ) {
        self.wall_ride
            .begin(wall_id, wall_normal, self.board.velocity);
        let n = self.wall_ride.wall_normal;
        let t = self.wall_ride.wall_tangent;
        let tangent_speed = self
            .board
            .velocity
            .dot(t)
            .abs()
            .max(self.board.speed_xz())
            .max(2.5);
        self.board.position.x = contact_pt.x + n.x * 0.25;
        self.board.position.z = contact_pt.z + n.z * 0.25;
        self.board.velocity = t * tangent_speed + Vec3::Y * self.board.velocity.y.max(2.6);
        self.board.yaw_rad = t.x.atan2(t.z);
        self.board.roll_rad = 0.55;
        self.board.pitch_rad = 0.0;
        self.board.angular_velocity = Vec3::ZERO;
        self.board.motion = BoardMotionState::WallRiding {
            wall_id,
            duration_secs: 0.0,
        };
        self.combo_count += 1;
        self.combo_points += 200;
        events.push(SkateEvent::WallRideEntered { wall_id });
    }

    fn step_wallriding(
        &mut self,
        input: SkateInput,
        wall_id: u32,
        duration_secs: f32,
        dt: f32,
        events: &mut Vec<SkateEvent>,
    ) {
        self.board.velocity.y += self.tuning.gravity * self.tuning.wallride_gravity_scale * dt;
        let t = self.wall_ride.wall_tangent;
        let t_speed = (self.board.velocity.dot(t) - 1.2 * dt).max(0.0);
        self.board.velocity.x = t.x * t_speed;
        self.board.velocity.z = t.z * t_speed;
        self.board.position += self.board.velocity * dt;

        let new_duration = duration_secs + dt;
        self.wall_ride.duration_secs = new_duration;

        // Pressing powerslide/push or flicking out can trigger a wallplant when desired,
        // or exit cleanly when parabolic arc ends or touches ground.
        if input.powerslide && new_duration > 0.03 {
            if let Some(ev) = self.trigger_wallplant() {
                events.push(ev);
            }
            return;
        }

        if self.board.position.y <= DECK_GROUND_HEIGHT || new_duration >= 1.35 || t_speed < 1.5 {
            self.board.motion = BoardMotionState::Airborne;
            self.board.roll_rad = 0.0;
            self.wall_ride.end_ride(self.tuning.wallplant_cooldown_secs);
        } else {
            self.board.motion = BoardMotionState::WallRiding {
                wall_id,
                duration_secs: new_duration,
            };
        }
    }

    fn step_airborne(&mut self, input: SkateInput, dt: f32, events: &mut Vec<SkateEvent>) {
        // Gravity & translation
        self.board.velocity.y += self.tuning.gravity * dt;
        self.board.position += self.board.velocity * dt;

        // Air body spin from left stick (scaled by hybrid mode & Uber Tricky)
        let air_spin_mult = self.tuning.hybrid_mode.air_spin_multiplier()
            * if self.flow_meter.uber_tricky_active {
                self.tuning.uber_spin_multiplier
            } else {
                1.0
            };
        if input.left_stick.x.abs() > 0.10 {
            self.board.yaw_rad +=
                input.left_stick.x * self.tuning.carve_turn_rate * 1.35 * air_spin_mult * dt;
        }

        // Grab damps deck flip rotation (clean catch)
        if input.grab {
            self.board.angular_velocity *= (1.0 - 14.0 * dt).clamp(0.0, 1.0);
        }

        // Integrate flip/shuvit angular velocities
        let d_pitch = self.board.angular_velocity.x * dt;
        let d_yaw = self.board.angular_velocity.y * dt;
        let d_roll = self.board.angular_velocity.z * dt;

        self.board.pitch_rad += d_pitch;
        self.board.yaw_rad += d_yaw;
        self.board.roll_rad += d_roll;
        self.board.accumulated_yaw += d_yaw.abs();
        self.board.accumulated_roll += d_roll.abs();

        // Gently level pitch near apex, and auto-catch completed single flips in HybridPro/ArcadeCombo
        if self.tuning.hybrid_mode != SkateHybridMode::PureSim
            && self.board.accumulated_roll >= std::f32::consts::TAU - 0.25
            && wrap_angle_pi(self.board.roll_rad).abs() <= 0.25
            && self.board.angular_velocity.z.abs() > 0.1
        {
            self.board.roll_rad = 0.0;
            self.board.angular_velocity.z = 0.0;
            self.board.angular_velocity.y = 0.0;
            self.board.pitch_rad *= 0.2;
        }
        if self.board.spine_transfer_secs > 0.0 {
            self.board.spine_transfer_secs = (self.board.spine_transfer_secs - dt).max(0.0);
            let frac = (self.board.spine_transfer_secs / self.board.spine_total_secs.max(0.01))
                .clamp(0.0, 1.0);
            self.board.pitch_rad = self.board.spine_start_pitch_rad * frac;
            self.board.angular_velocity.x = 0.0;
        } else {
            self.board.angular_velocity.x *= (1.0 - 2.5 * dt).clamp(0.0, 1.0);
        }

        // Check WallSurface contact for automatic WallRide attachment
        if self.board.velocity.y > -5.0 && self.board.speed_xz() >= 2.0 {
            let v_xz =
                Vec3::new(self.board.velocity.x, 0.0, self.board.velocity.z).normalize_or_zero();
            let mut matched_wall: Option<(u32, Vec3, Vec3)> = None;
            for wall in &self.walls {
                if !self.wall_ride.can_attach(wall.id) {
                    continue;
                }
                let (t, pt, dist) = wall.closest_horizontal_point(self.board.position);
                if t > 0.02
                    && t < 0.98
                    && dist <= 0.48
                    && wall.contains_height(self.board.position.y, t)
                {
                    let dot_n = v_xz.dot(wall.normal).abs();
                    if (0.05..=0.92).contains(&dot_n) {
                        matched_wall = Some((wall.id, wall.normal, pt));
                        break;
                    }
                }
            }
            if let Some((wall_id, normal, pt)) = matched_wall {
                self.enter_wallride_internal(wall_id, normal, pt, events);
                return;
            }
        }

        // Check grind rail lock-in when descending or near apex
        if self.board.grind_cooldown_secs <= 0.0 && self.board.velocity.y <= 1.2 {
            let mut best_rail: Option<(usize, f32, Vec3, f32)> = None;
            for (idx, rail) in self.rails.iter().enumerate() {
                let (t, pt, dist) = rail.closest_point(self.board.position);
                let lock_dist = self.tuning.grind_lock_radius + rail.radius;
                if dist <= lock_dist
                    && t > 0.02
                    && t < 0.98
                    && best_rail.is_none_or(|(_, _, _, d)| dist < d)
                {
                    best_rail = Some((idx, t, pt, dist));
                }
            }

            if let Some((idx, t, pt, _)) = best_rail {
                let rail = self.rails[idx];
                let tangent = rail.tangent();
                let speed_along = self.board.velocity.dot(tangent);
                let dir_sign = if speed_along >= 0.0 { 1.0 } else { -1.0 };
                let grind_speed = speed_along.abs().max(self.board.speed_xz()).max(2.0);
                let kind = self.board.classify_grind(tangent, input.right_stick.y);

                self.board.position = pt + Vec3::Y * (rail.radius + DECK_GROUND_HEIGHT * 0.6);
                self.board.velocity = tangent * (dir_sign * grind_speed);
                self.board.roll_rad = 0.0;
                self.board.pitch_rad = match kind {
                    GrindKind::FiveO => 0.22,
                    GrindKind::Nosegrind | GrindKind::Crooked => -0.22,
                    _ => 0.0,
                };
                self.board.angular_velocity = Vec3::ZERO;
                self.board.motion = BoardMotionState::Grinding {
                    rail_id: rail.id,
                    kind,
                    param_t: t,
                    direction_sign: dir_sign,
                    balance: 0.0,
                    duration_secs: 0.0,
                };
                self.grind_enter_count += 1;
                self.combo_count += 1;
                self.combo_points += kind.base_points();
                events.push(SkateEvent::GrindLocked {
                    rail_id: rail.id,
                    kind,
                });
                return;
            }
        }

        // Ground landing check
        if self.board.position.y <= DECK_GROUND_HEIGHT {
            let impact_speed = (-self.board.velocity.y).max(0.0);
            self.board.position.y = DECK_GROUND_HEIGHT;
            self.board.velocity.y = 0.0;

            let upright = self.board.is_landing_upright();
            let excessive_impact = impact_speed >= self.tuning.wipeout_impact_threshold;

            if !upright || excessive_impact {
                self.trigger_wipeout(impact_speed.max(5.0), events);
            } else {
                self.board.motion = BoardMotionState::Grounded;
                self.board.pitch_rad = 0.0;
                self.board.roll_rad = 0.0;
                self.board.angular_velocity = Vec3::ZERO;
                self.board.spine_transfer_secs = 0.0;

                // Clean air tricks always credit the SSX Flow meter on touchdown.
                self.credit_pending_flow_tricks(events);

                let trick = self.active_trick.take();
                let combo_count = self.combo_count;
                let combo_points = self.combo_points * combo_count.max(1);

                let effective_revert_base = match self.tuning.hybrid_mode {
                    SkateHybridMode::PureSim => 0.0,
                    SkateHybridMode::HybridPro | SkateHybridMode::ArcadeCombo => {
                        self.tuning.revert_base_secs
                    }
                };

                if effective_revert_base > 0.0 {
                    // Open THPS RevertWindow instead of banking immediately so air -> revert -> manual chains!
                    self.revert_window.open(effective_revert_base);
                } else {
                    self.total_score += combo_points;
                    self.combo_count = 0;
                    self.combo_points = 0;
                    self.manual_enter_count = 0;
                    self.grind_enter_count = 0;
                    self.revert_window.reset_combo();
                }

                events.push(SkateEvent::Landed {
                    clean: true,
                    trick,
                    combo_count,
                    combo_points,
                });
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_grinding(
        &mut self,
        input: SkateInput,
        rail_id: u32,
        kind: GrindKind,
        param_t: f32,
        direction_sign: f32,
        balance: f32,
        duration_secs: f32,
        dt: f32,
        events: &mut Vec<SkateEvent>,
    ) {
        let Some(&rail) = self.rails.iter().find(|r| r.id == rail_id) else {
            self.board.motion = BoardMotionState::Airborne;
            return;
        };

        let len = rail.length().max(0.01);
        let tangent = rail.tangent();
        let profile = rail.surface.profile();

        let speed = self.board.velocity.dot(tangent * direction_sign).max(0.0);
        let new_speed = (speed - profile.grind_friction * dt).max(0.0);
        let new_t = param_t + direction_sign * (new_speed * dt / len);

        // Lateral rail balance controlled by left_stick.x with repeat-scaled instability
        let repeat_count = self.grind_repeat_count();
        let drift_scale = balance_drift_scale(
            self.tuning.hybrid_mode.balance_repeat_alpha(),
            repeat_count,
            self.tuning.balance_repeat_exponent,
        );
        let new_duration = duration_secs + dt;
        let wobble = if drift_scale > 1.0 {
            0.35 * (drift_scale - 1.0) * (new_duration * (5.0 + drift_scale)).sin()
        } else {
            0.0
        };
        let new_balance =
            balance + (balance * 0.8 * drift_scale + wobble + input.left_stick.x * 1.4) * dt;

        // Pop off at rail end, stall, or balance tip-over
        if !(0.0..=1.0).contains(&new_t) || new_speed < 0.25 || new_balance.abs() > 1.0 {
            self.board.motion = BoardMotionState::Airborne;
            self.board.grind_cooldown_secs = 0.20;
            self.board.velocity = tangent * (direction_sign * new_speed) + Vec3::Y * 0.8;
            events.push(SkateEvent::GrindPoppedOut {
                rail_id,
                kind,
                duration_secs: new_duration,
            });
            return;
        }

        let pt = rail.point_at(new_t);
        self.board.position = pt + Vec3::Y * (rail.radius + DECK_GROUND_HEIGHT * 0.6);
        self.board.velocity = tangent * (direction_sign * new_speed);
        self.board.motion = BoardMotionState::Grinding {
            rail_id,
            kind,
            param_t: new_t,
            direction_sign,
            balance: new_balance,
            duration_secs: new_duration,
        };
    }

    fn trigger_wipeout(&mut self, impact_impulse: f32, events: &mut Vec<SkateEvent>) {
        let lost = self.combo_points * self.combo_count.max(1);
        self.combo_count = 0;
        self.combo_points = 0;
        self.active_trick = None;
        self.manual_enter_count = 0;
        self.grind_enter_count = 0;
        self.pending_flow_tricks.clear();
        self.revert_window.reset_combo();
        self.wall_ride.active = false;
        self.flow_meter.reset();
        self.board.motion = BoardMotionState::WipedOut;
        self.board.powersliding = false;
        self.ragdoll
            .trigger_wipeout(impact_impulse, self.tuning.wipeout_recovery_secs);
        events.push(SkateEvent::Wipeout {
            impact_impulse,
            lost_combo_points: lost,
        });
    }

    fn step_wiped_out(&mut self, dt: f32, events: &mut Vec<SkateEvent>) {
        // Detached board slides and decelerates on ground
        self.board.velocity.x *= (1.0 - 3.0 * dt).clamp(0.0, 1.0);
        self.board.velocity.z *= (1.0 - 3.0 * dt).clamp(0.0, 1.0);
        self.board.velocity.y = 0.0;
        self.board.position += self.board.velocity * dt;
        self.board.position.y = DECK_GROUND_HEIGHT;

        if self.ragdoll.step_recovery(dt) {
            self.board.motion = BoardMotionState::Grounded;
            self.board.pitch_rad = 0.0;
            self.board.roll_rad = 0.0;
            self.board.angular_velocity = Vec3::ZERO;
            self.board.velocity = Vec3::ZERO;
            events.push(SkateEvent::Recovered);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_step_and_surface_powerslide_physics() {
        let mut world = SkateWorld::default();
        world.set_surface(SurfaceMaterial::Marble);

        // Push up to rolling speed
        for _ in 0..4 {
            let _ = world.step_input_frame(SkateInput {
                push: true,
                ..SkateInput::default()
            });
        }
        let speed_before = world.board.speed_xz();
        assert!(
            speed_before > 5.0,
            "expected rolling speed > 5.0, got {speed_before}"
        );

        // Compare normal coasting vs powerslide deceleration on Brick
        let mut coast = world.clone();
        coast.set_surface(SurfaceMaterial::Brick);
        let mut slide = world.clone();
        slide.set_surface(SurfaceMaterial::Brick);

        for _ in 0..30 {
            let _ = coast.step_input_frame(SkateInput::default());
            let _ = slide.step_input_frame(SkateInput {
                powerslide: true,
                ..SkateInput::default()
            });
        }
        assert!(slide.board.powersliding);
        assert!(
            slide.board.speed_xz() < coast.board.speed_xz() - 1.5,
            "powerslide should bleed speed much faster than coasting"
        );
    }

    #[test]
    fn flickit_ollie_and_kickflip_pop_and_land_cleanly() {
        let mut world = SkateWorld::default();

        // Crouch -> Flick Up (Ollie)
        let _ = world.step_input_frame(SkateInput {
            right_stick: Stick2::new(0.0, -1.0),
            ..SkateInput::default()
        });
        let events = world.step_input_frame(SkateInput {
            right_stick: Stick2::new(0.0, 1.0),
            ..SkateInput::default()
        });
        assert!(events.iter().any(|e| matches!(
            e,
            SkateEvent::TrickTriggered {
                trick: TrickKind::Ollie,
                ..
            }
        )));
        assert_eq!(world.board.motion, BoardMotionState::Airborne);
        assert!(world.board.velocity.y > 4.0);

        // Step until landing
        let mut landed = false;
        for _ in 0..120 {
            let ev = world.step_input_frame(SkateInput::default());
            if ev
                .iter()
                .any(|e| matches!(e, SkateEvent::Landed { clean: true, .. }))
            {
                landed = true;
                break;
            }
        }
        assert!(landed, "ollie should land cleanly");
        assert!(world.total_score >= 100);
    }

    #[test]
    fn manual_pid_holds_balance_and_exits_cleanly() {
        let mut world = SkateWorld::default();
        world.board.velocity = Vec3::new(0.0, 0.0, 6.0);

        // Half-deflection down enters TailManual (below 0.9 anticipation gate)
        let enter_events = world.step_input_frame(SkateInput {
            right_stick: Stick2::new(0.0, -0.55),
            ..SkateInput::default()
        });
        assert!(enter_events.iter().any(|e| matches!(
            e,
            SkateEvent::ManualEntered {
                kind: ManualKind::TailManual
            }
        )));

        // Hold balance for 30 frames (0.5 s)
        for _ in 0..30 {
            let _ = world.step_input_frame(SkateInput {
                right_stick: Stick2::new(0.0, -0.55),
                ..SkateInput::default()
            });
        }
        assert!(matches!(
            world.board.motion,
            BoardMotionState::Manual {
                kind: ManualKind::TailManual,
                ..
            }
        ));
        assert!(world.board.pitch_rad.abs() < world.board.manual_pid.max_pitch_rad);

        // Release stick -> exit manual
        let exit_events = world.step_input_frame(SkateInput::default());
        assert!(exit_events.iter().any(|e| matches!(
            e,
            SkateEvent::ManualExited {
                kind: ManualKind::TailManual,
                ..
            }
        )));
        assert_eq!(world.board.motion, BoardMotionState::Grounded);
    }

    #[test]
    fn grind_spline_lock_in_ride_and_pop_out() {
        let mut world = SkateWorld::default();
        world.add_rail(GrindSpline::new(
            7,
            Vec3::new(0.0, 0.55, 1.0),
            Vec3::new(0.0, 0.55, 11.0),
            0.04,
            SurfaceMaterial::MetalRail,
        ));

        // Launch board descending directly onto rail at z = 2.0
        world.board.position = Vec3::new(0.0, 0.65, 2.0);
        world.board.velocity = Vec3::new(0.0, -0.5, 6.0);
        world.board.motion = BoardMotionState::Airborne;

        let lock_events = world.step_fixed(SkateInput::default());
        assert!(lock_events.iter().any(|e| matches!(
            e,
            SkateEvent::GrindLocked {
                rail_id: 7,
                kind: GrindKind::FiftyFifty
            }
        )));

        // Ride along rail for 20 ticks
        for _ in 0..20 {
            let _ = world.step_fixed(SkateInput::default());
        }
        assert!(matches!(
            world.board.motion,
            BoardMotionState::Grinding { rail_id: 7, .. }
        ));

        // Pop out via Ollie
        let _ = world.step_input_frame(SkateInput {
            right_stick: Stick2::new(0.0, -1.0),
            ..SkateInput::default()
        });
        let pop_events = world.step_input_frame(SkateInput {
            right_stick: Stick2::new(0.0, 1.0),
            ..SkateInput::default()
        });
        assert!(
            pop_events
                .iter()
                .any(|e| matches!(e, SkateEvent::GrindPoppedOut { rail_id: 7, .. }))
        );
        assert_eq!(world.board.motion, BoardMotionState::Airborne);
    }

    #[test]
    fn ragdoll_24_bone_wipeout_toggle_and_recovery() {
        let mut world = SkateWorld::default();
        assert_eq!(world.ragdoll.mode, RagdollMode::Animated);
        assert!(world.ragdoll.active_inv_mass.iter().all(|&m| m == 0.0));

        // Force upside-down landing to trigger wipeout
        world.board.position = Vec3::new(0.0, 0.12, 0.0);
        world.board.velocity = Vec3::new(0.0, -2.5, 4.0);
        world.board.roll_rad = std::f32::consts::PI;
        world.board.motion = BoardMotionState::Airborne;

        let mut wiped = false;
        for _ in 0..10 {
            let ev = world.step_fixed(SkateInput::default());
            if ev.iter().any(|e| matches!(e, SkateEvent::Wipeout { .. })) {
                wiped = true;
                break;
            }
        }
        assert!(wiped, "upside-down landing must trigger wipeout");
        assert_eq!(world.ragdoll.mode, RagdollMode::Ragdoll);
        assert!(world.ragdoll.board_detached);
        assert_eq!(
            world.ragdoll.active_inv_mass,
            world.ragdoll.ragdoll_inv_mass
        );
        assert!(world.ragdoll.active_inv_mass.iter().all(|&m| m > 0.0));

        // Advance until full recovery (~1.5 s = 180 ticks)
        let mut recovered = false;
        for _ in 0..220 {
            let ev = world.step_fixed(SkateInput::default());
            if ev.iter().any(|e| matches!(e, SkateEvent::Recovered)) {
                recovered = true;
                break;
            }
        }
        assert!(recovered, "ragdoll should recover back to animated");
        assert_eq!(world.ragdoll.mode, RagdollMode::Animated);
        assert!(!world.ragdoll.board_detached);
        assert!(world.ragdoll.active_inv_mass.iter().all(|&m| m == 0.0));
    }

    #[test]
    fn bit_exact_snapshot_rollback_and_feel_spec_knobs() {
        let mut tuning = SkateTuning::default();
        let knobs = tuning.to_feel_spec_knobs();
        assert!(knobs.len() >= 12);
        assert!(tuning.apply_feel_spec_knob("skate.pop_impulse", 6.25));
        assert!((tuning.pop_impulse - 6.25).abs() < 1e-6);

        let mut world = SkateWorld::new(tuning);
        for _ in 0..10 {
            let _ = world.step_input_frame(SkateInput {
                push: true,
                left_stick: Stick2::new(0.3, 0.0),
                ..SkateInput::default()
            });
        }
        let snap = world.snapshot();
        let snap_hash = snap.state_hash();

        // Advance 25 frames with tricks & carving
        let inputs = [
            SkateInput {
                right_stick: Stick2::new(0.0, -1.0),
                ..SkateInput::default()
            },
            SkateInput {
                right_stick: Stick2::new(-0.75, 0.75),
                ..SkateInput::default()
            },
        ];
        for i in 0..25 {
            let inp = inputs.get(i).copied().unwrap_or_default();
            let _ = world.step_input_frame(inp);
        }
        let run1_hash = world.snapshot().state_hash();
        assert_ne!(run1_hash, snap_hash);

        // Rollback and replay exact same inputs -> must be bit-identical
        world.restore(snap);
        assert_eq!(world.snapshot().state_hash(), snap_hash);
        for i in 0..25 {
            let inp = inputs.get(i).copied().unwrap_or_default();
            let _ = world.step_input_frame(inp);
        }
        assert_eq!(world.snapshot().state_hash(), run1_hash);
    }

    #[test]
    fn hybrid_mode_revert_window_decays_and_chains_air_into_manual() {
        assert!((RevertWindow::window_duration(0.55, 0) - 0.55).abs() < 1e-6);
        assert!((RevertWindow::window_duration(0.55, 1) - 0.55 * 0.85).abs() < 1e-6);
        assert!((RevertWindow::window_duration(0.55, 2) - 0.55 * 0.85_f32.powi(2)).abs() < 1e-6);

        let tuning = SkateTuning {
            hybrid_mode: SkateHybridMode::HybridPro,
            ..SkateTuning::default()
        };
        let mut world = SkateWorld::new(tuning);
        world.board.velocity = Vec3::new(0.0, 0.0, 8.0);

        // Pop an Ollie in HybridPro
        let _ = world.step_input_frame(SkateInput {
            right_stick: Stick2::new(0.0, -1.0),
            ..SkateInput::default()
        });
        let _ = world.step_input_frame(SkateInput {
            right_stick: Stick2::new(0.0, 1.0),
            ..SkateInput::default()
        });
        assert_eq!(world.board.motion, BoardMotionState::Airborne);

        // Step until touchdown
        let mut landed = false;
        for _ in 0..120 {
            let ev = world.step_input_frame(SkateInput::default());
            if ev
                .iter()
                .any(|e| matches!(e, SkateEvent::Landed { clean: true, .. }))
            {
                landed = true;
                break;
            }
        }
        assert!(landed);
        assert!(
            world.revert_window.is_open(),
            "HybridPro must open RevertWindow on landing"
        );
        assert_eq!(
            world.total_score, 0,
            "combo must remain pending while RevertWindow is open"
        );
        assert_eq!(world.combo_count, 1);

        // Press powerslide/revert within 0.55s window -> chains seamlessly into Manual!
        let speed_before_revert = world.board.speed_xz();
        let rev_events = world.step_input_frame(SkateInput {
            powerslide: true,
            right_stick: Stick2::new(0.0, -0.5),
            ..SkateInput::default()
        });
        assert!(rev_events.iter().any(|e| matches!(
            e,
            SkateEvent::RevertTriggered {
                revert_count: 1,
                ..
            }
        )));
        assert!(matches!(
            world.board.motion,
            BoardMotionState::Manual { .. }
        ));
        assert_eq!(world.revert_window.revert_count, 1);
        assert_eq!(world.combo_count, 2);
        assert!(world.board.speed_xz() < speed_before_revert);

        // Pop Kickflip out of the manual (combo continues without banking)
        let _ = world.step_input_frame(SkateInput {
            right_stick: Stick2::new(0.0, -1.0),
            ..SkateInput::default()
        });
        let _ = world.step_input_frame(SkateInput {
            right_stick: Stick2::new(-0.75, 0.75),
            ..SkateInput::default()
        });
        assert_eq!(world.combo_count, 3);

        // Land again -> RevertWindow duration must be decayed: 0.55 * 0.85^1
        let mut landed_second = false;
        for _ in 0..120 {
            let ev = world.step_input_frame(SkateInput::default());
            if ev
                .iter()
                .any(|e| matches!(e, SkateEvent::Landed { clean: true, .. }))
            {
                landed_second = true;
                break;
            }
        }
        assert!(landed_second);
        assert!((world.revert_window.total_secs - 0.55 * 0.85).abs() < 1e-4);

        // Let RevertWindow expire without pressing revert -> combo banks into total_score!
        let mut banked = false;
        for _ in 0..45 {
            let ev = world.step_input_frame(SkateInput::default());
            if ev
                .iter()
                .any(|e| matches!(e, SkateEvent::ComboBanked { .. }))
            {
                banked = true;
                break;
            }
        }
        assert!(banked, "expiring RevertWindow must bank active combo");
        assert!(world.total_score >= (100 + 100 + 250) * 3);
        assert_eq!(world.revert_window.revert_count, 0);
    }

    #[test]
    fn spine_transfer_levels_pitch_and_acid_drop_converts_fall_speed() {
        let tuning = SkateTuning {
            hybrid_mode: SkateHybridMode::HybridPro,
            ..SkateTuning::default()
        };
        let mut world = SkateWorld::new(tuning);

        // Steeply pitched airborne skater launching over a spine back-to-back transition
        world.board.position = Vec3::new(0.0, 2.5, 0.0);
        world.board.velocity = Vec3::new(0.0, 4.0, -5.0);
        world.board.pitch_rad = 1.15;
        world.board.motion = BoardMotionState::Airborne;

        let ev = world
            .trigger_spine_transfer(Vec3::Z)
            .expect("spine transfer fires airborne");
        assert!(matches!(ev, SkateEvent::SpineTransferred { .. }));
        assert!(
            world.board.velocity.z > 0.0,
            "velocity should transfer across spine normal"
        );

        // Advance 0.12 s (15 ticks at 120 Hz) to complete pitch slerp
        for _ in 0..15 {
            let _ = world.step_fixed(SkateInput::default());
        }
        assert!(
            world.board.pitch_rad.abs() < 0.02,
            "pitch should level smoothly, got {}",
            world.board.pitch_rad
        );
        assert!(world.board.is_landing_upright());

        // Compare Acid Drop speed conversion across all three SkateHybridModes
        let mut speeds = [0.0f32; 3];
        for (idx, mode) in [
            SkateHybridMode::PureSim,
            SkateHybridMode::HybridPro,
            SkateHybridMode::ArcadeCombo,
        ]
        .into_iter()
        .enumerate()
        {
            let mut w = SkateWorld::new(SkateTuning {
                hybrid_mode: mode,
                ..SkateTuning::default()
            });
            w.board.position = Vec3::new(0.0, 4.0, 0.0);
            w.board.velocity = Vec3::new(0.0, -2.0, 3.0);
            w.board.motion = BoardMotionState::Airborne;
            speeds[idx] = w.apply_acid_drop(4.0, std::f32::consts::FRAC_PI_4);
            assert_eq!(w.board.motion, BoardMotionState::Grounded);
        }
        assert!(speeds[0] > 3.0);
        assert!(
            speeds[1] > speeds[0],
            "HybridPro acid drop {} > PureSim {}",
            speeds[1],
            speeds[0]
        );
        assert!(
            speeds[2] > speeds[1],
            "ArcadeCombo acid drop {} > HybridPro {}",
            speeds[2],
            speeds[1]
        );
    }

    #[test]
    fn wallride_parabolic_arc_and_wallplant_rebound_impulse() {
        let tuning = SkateTuning {
            hybrid_mode: SkateHybridMode::HybridPro,
            ..SkateTuning::default()
        };
        let mut world = SkateWorld::new(tuning);
        world.add_wall(WallSurface::new(
            11,
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(2.0, 0.0, 12.0),
            4.0,
            Vec3::NEG_X,
        ));

        // Approach wall at ~26 deg angle airborne
        world.board.position = Vec3::new(1.75, 1.5, 3.0);
        world.board.velocity = Vec3::new(3.0, 1.0, 6.0);
        world.board.motion = BoardMotionState::Airborne;

        let ev = world.step_fixed(SkateInput::default());
        assert!(
            ev.iter()
                .any(|e| matches!(e, SkateEvent::WallRideEntered { wall_id: 11 }))
        );
        assert!(world.wall_ride.active);
        assert!(matches!(
            world.board.motion,
            BoardMotionState::WallRiding { wall_id: 11, .. }
        ));

        // Step a few ticks along parabolic wallride arc
        for _ in 0..8 {
            let _ = world.step_fixed(SkateInput::default());
        }
        assert!(world.wall_ride.active);

        // Execute wallplant rebound impulse
        let plant_ev = world
            .trigger_wallplant()
            .expect("wallplant succeeds during wallride");
        assert!(matches!(
            plant_ev,
            SkateEvent::Wallplanted { wall_id: 11, .. }
        ));
        assert!(!world.wall_ride.active);
        assert_eq!(world.board.motion, BoardMotionState::Airborne);
        assert!(
            world.board.velocity.x < -3.0,
            "rebound along -X wall normal, got {:?}",
            world.board.velocity
        );
        assert!(
            world.board.velocity.y > 4.5,
            "upward wallplant pop, got {:?}",
            world.board.velocity
        );
        assert!(world.wall_ride.cooldown_secs > 0.0);
        assert!(
            !world.wall_ride.can_attach(11),
            "cooldown must block instant re-attach on same wall"
        );
    }

    #[test]
    fn repeat_scaled_balance_drift_tightens_manuals_and_grinds() {
        let scale0 = balance_drift_scale(0.40, 0, 1.35);
        let scale2 = balance_drift_scale(0.40, 2, 1.35);
        assert!((scale0 - 1.0).abs() < 1e-6);
        assert!((scale2 - (1.0 + 0.40 * 2.0_f32).powf(1.35)).abs() < 1e-5);

        let tuning = SkateTuning {
            hybrid_mode: SkateHybridMode::ArcadeCombo,
            ..SkateTuning::default()
        };
        let rail = GrindSpline::new(
            1,
            Vec3::new(0.0, 0.5, 0.0),
            Vec3::new(0.0, 0.5, 60.0),
            0.04,
            SurfaceMaterial::MetalRail,
        );

        let grind_duration_for_repeats = |enter_count: u32| -> f32 {
            let mut w = SkateWorld::new(tuning);
            w.add_rail(rail);
            w.grind_enter_count = enter_count;
            w.board.position = Vec3::new(0.0, 0.56, 2.0);
            w.board.velocity = Vec3::new(0.0, 0.0, 10.0);
            w.board.motion = BoardMotionState::Grinding {
                rail_id: 1,
                kind: GrindKind::FiftyFifty,
                param_t: 0.03,
                direction_sign: 1.0,
                balance: 0.15,
                duration_secs: 0.0,
            };
            for _ in 0..300 {
                let ev = w.step_fixed(SkateInput::default());
                if let Some(SkateEvent::GrindPoppedOut { duration_secs, .. }) = ev
                    .into_iter()
                    .find(|e| matches!(e, SkateEvent::GrindPoppedOut { .. }))
                {
                    return duration_secs;
                }
            }
            999.0
        };

        let first_dur = grind_duration_for_repeats(1);
        let repeated_dur = grind_duration_for_repeats(4);
        assert!(
            repeated_dur < first_dur,
            "repeated grinds must destabilize faster: repeat4={repeated_dur}s vs first={first_dur}s"
        );

        // Verify repeat manual tightening produces stronger pitch deviation
        let manual_peak_deviation = |enter_count: u32| -> f32 {
            let mut w = SkateWorld::new(tuning);
            w.manual_enter_count = enter_count;
            w.board.velocity = Vec3::new(0.0, 0.0, 8.0);
            w.board.pitch_rad = w.board.manual_pid.target_pitch_rad + 0.05;
            w.board.motion = BoardMotionState::Manual {
                kind: ManualKind::TailManual,
                duration_secs: 0.0,
            };
            let mut max_dev = 0.0f32;
            for _ in 0..40 {
                let _ = w.step_fixed(SkateInput {
                    right_stick: Stick2::new(0.0, -0.5),
                    ..SkateInput::default()
                });
                max_dev =
                    max_dev.max((w.board.pitch_rad - w.board.manual_pid.target_pitch_rad).abs());
            }
            max_dev
        };
        assert!(manual_peak_deviation(4) > manual_peak_deviation(1));
    }

    #[test]
    fn ssx_flow_meter_fills_and_activates_uber_tricky_multipliers() {
        let tuning = SkateTuning {
            hybrid_mode: SkateHybridMode::HybridPro,
            ..SkateTuning::default()
        };
        let mut world = SkateWorld::new(tuning);

        // Measure baseline Kickflip vertical pop & roll spin velocity
        let _ = world.step_input_frame(SkateInput {
            right_stick: Stick2::new(0.0, -1.0),
            ..SkateInput::default()
        });
        let _ = world.step_input_frame(SkateInput {
            right_stick: Stick2::new(-0.75, 0.75),
            ..SkateInput::default()
        });
        let baseline_pop_vy = world.board.velocity.y;
        let baseline_spin_z = world.board.angular_velocity.z.abs();

        // Land 4 distinct tricks (TreFlip, LaserFlip, Hardflip, InwardHeelflip) to hit 100.0 Flow
        let mut flow = FlowMeter::new();
        assert!(!flow.record_clean_trick(TrickKind::Ollie, 25.0, 8.0));
        assert!(flow.value > 0.0 && flow.value < 100.0);
        assert!(!flow.uber_tricky_active);

        let mut activated = false;
        for trick in [
            TrickKind::TreFlip,
            TrickKind::LaserFlip,
            TrickKind::Hardflip,
            TrickKind::InwardHeelflip,
        ] {
            if flow.record_clean_trick(trick, 25.0, 8.0) {
                activated = true;
            }
        }
        assert!(activated);
        assert!(flow.uber_tricky_active);
        assert!((flow.value - 100.0).abs() < 1e-4);

        // Apply Uber state to SkateWorld and verify pop/spin multipliers fire on next trick!
        let mut uber_world = SkateWorld::new(tuning);
        uber_world.flow_meter = flow;
        let _ = uber_world.step_input_frame(SkateInput {
            right_stick: Stick2::new(0.0, -1.0),
            ..SkateInput::default()
        });
        let _ = uber_world.step_input_frame(SkateInput {
            right_stick: Stick2::new(-0.75, 0.75),
            ..SkateInput::default()
        });
        assert!(
            uber_world.board.velocity.y > baseline_pop_vy * 1.15,
            "Uber Tricky should boost pop velocity ({} vs baseline {})",
            uber_world.board.velocity.y,
            baseline_pop_vy
        );
        assert!(
            uber_world.board.angular_velocity.z.abs() > baseline_spin_z * 1.20,
            "Uber Tricky should boost flip spin rate ({} vs baseline {})",
            uber_world.board.angular_velocity.z.abs(),
            baseline_spin_z
        );

        // Also verify full gameplay landing loop fills SkateWorld's FlowMeter automatically
        let mut play_world = SkateWorld::new(SkateTuning {
            hybrid_mode: SkateHybridMode::ArcadeCombo,
            flow_gain_per_trick: 40.0,
            ..SkateTuning::default()
        });
        let mut uber_event_seen = false;
        for trick in [
            TrickKind::TreFlip,
            TrickKind::LaserFlip,
            TrickKind::Hardflip,
        ] {
            let _ = play_world.trigger_arcade_trick(trick);
            for _ in 0..120 {
                let ev = play_world.step_input_frame(SkateInput::default());
                if ev
                    .iter()
                    .any(|e| matches!(e, SkateEvent::UberTrickyActivated { .. }))
                {
                    uber_event_seen = true;
                }
                if play_world.board.motion == BoardMotionState::Grounded {
                    break;
                }
            }
            for _ in 0..40 {
                let _ = play_world.step_input_frame(SkateInput::default());
            }
        }
        assert!(
            uber_event_seen,
            "landing distinct clean tricks must emit UberTrickyActivated"
        );
        assert!(play_world.flow_meter.uber_tricky_active);
    }

    #[test]
    fn hybrid_mode_rollback_and_feel_spec_knobs_roundtrip() {
        let mut tuning = SkateTuning::default();
        let knobs = tuning.to_feel_spec_knobs();
        assert!(knobs.iter().any(|k| k.key == "skate.hybrid_mode"));
        assert!(knobs.iter().any(|k| k.key == "skate.revert_base_secs"));
        assert!(knobs.iter().any(|k| k.key == "skate.uber_pop_multiplier"));
        assert!(tuning.apply_feel_spec_knob("skate.hybrid_mode", 2.0));
        assert_eq!(tuning.hybrid_mode, SkateHybridMode::ArcadeCombo);

        let mut world = SkateWorld::new(tuning);
        let _ = world.trigger_arcade_trick(TrickKind::Kickflip);
        for _ in 0..10 {
            let _ = world.step_input_frame(SkateInput::default());
        }
        let snap = world.snapshot();
        let h0 = snap.state_hash();
        for _ in 0..30 {
            let _ = world.step_input_frame(SkateInput {
                powerslide: true,
                left_stick: Stick2::new(0.4, 0.0),
                ..SkateInput::default()
            });
        }
        let h1 = world.snapshot().state_hash();
        world.restore(snap);
        assert_eq!(world.snapshot().state_hash(), h0);
        for _ in 0..30 {
            let _ = world.step_input_frame(SkateInput {
                powerslide: true,
                left_stick: Stick2::new(0.4, 0.0),
                ..SkateInput::default()
            });
        }
        assert_eq!(world.snapshot().state_hash(), h1);
    }
}
