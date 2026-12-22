//! Godot 4 `Tween` / `Tweener` Engine & Hierarchical `Theme` / `StyleBox` Cascade
//! (`foreplay-core::tween_theme`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Clean-room pure-Rust implementations:
//! - [`Tween`], [`PropertyTweener`], [`IntervalTweener`], [`CallbackTweener`],
//!   [`MethodTweener`]: full 12 Penner/Godot [`TransitionType`]s and 4 [`EaseType`]s,
//!   `parallel()` / `chain()` sub-step sequencing, `set_loops`, [`TweenPauseMode`],
//!   and deterministic `step(dt)` execution with [`IrScene`] binding.
//! - [`Theme`], [`ThemeCascade`], [`ControlThemeOverrides`], [`StyleBox`],
//!   [`StyleBoxFlat`], [`StyleBoxTexture`], [`StyleBoxLine`], [`StyleBoxEmpty`]:
//!   hierarchical theme cascade (`local_override -> control_theme -> ancestors -> fallback -> default_theme`),
//!   type variations, 9-patch slice computation, and [`crate::ui_layout`] margin integration.

use crate::ui_layout::{ContainerKind, ControlLayoutNode, ControlRect};
use bevy_math::Quat;
use foreplay_ir::{IrScene, IrValue, NodeId};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::f64::consts::{FRAC_PI_2, TAU};
use std::fmt;
use std::sync::Arc;

// ============================================================================
// Part 1: Godot 4 Tween / Tweener Engine
// ============================================================================

/// Interpolation curve family matching Godot 4's `Tween::TransitionType`.
///
/// Mirrors `Tween::TransitionType` (`scene/animation/tween.h`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, Serialize, Deserialize)]
pub enum TransitionType {
    #[default]
    Linear,
    Sine,
    Quint,
    Quart,
    Quad,
    Expo,
    Elastic,
    Cubic,
    Circ,
    Bounce,
    Back,
    Spring,
}

/// Easing direction modifier matching Godot 4's `Tween::EaseType`.
///
/// Mirrors `Tween::EaseType` (`scene/animation/tween.h`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, Serialize, Deserialize)]
pub enum EaseType {
    In,
    Out,
    #[default]
    InOut,
    OutIn,
}

/// Behavior when the owning `SceneTree` is paused.
///
/// Mirrors `Tween::TweenPauseMode` (`scene/animation/tween.h`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, Serialize, Deserialize)]
pub enum TweenPauseMode {
    #[default]
    Bound,
    Stop,
    Process,
}

/// Tick schedule matching Godot 4's `Tween::TweenProcessMode`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, Serialize, Deserialize)]
pub enum TweenProcessMode {
    Physics,
    #[default]
    Idle,
}

/// Evaluates normalized easing curve `f(u) -> [~0, ~1]` with exact `f(0) = 0`, `f(1) = 1`.
///
/// Mirrors `Tween::run_equation` (`scene/animation/tween.cpp`).
pub fn evaluate_transition_ease(trans: TransitionType, ease: EaseType, u: f64) -> f64 {
    let t = u.clamp(0.0, 1.0);
    if t <= 0.0 {
        return 0.0;
    }
    if t >= 1.0 {
        return 1.0;
    }
    match ease {
        EaseType::In => eval_in(trans, t),
        EaseType::Out => 1.0 - eval_in(trans, 1.0 - t),
        EaseType::InOut => {
            if t < 0.5 {
                0.5 * eval_in(trans, 2.0 * t)
            } else {
                0.5 + 0.5 * (1.0 - eval_in(trans, 2.0 * (1.0 - t)))
            }
        }
        EaseType::OutIn => {
            if t < 0.5 {
                0.5 * (1.0 - eval_in(trans, 1.0 - 2.0 * t))
            } else {
                0.5 + 0.5 * eval_in(trans, 2.0 * t - 1.0)
            }
        }
    }
}

fn eval_in(trans: TransitionType, t: f64) -> f64 {
    match trans {
        TransitionType::Linear => t,
        TransitionType::Sine => 1.0 - (t * FRAC_PI_2).cos(),
        TransitionType::Quad => t * t,
        TransitionType::Cubic => t * t * t,
        TransitionType::Quart => t * t * t * t,
        TransitionType::Quint => t * t * t * t * t,
        TransitionType::Expo => {
            if t <= 0.0 {
                0.0
            } else {
                2.0_f64.powf(10.0 * (t - 1.0))
            }
        }
        TransitionType::Circ => 1.0 - (1.0 - t * t).max(0.0).sqrt(),
        TransitionType::Back => {
            const S: f64 = 1.70158;
            t * t * ((S + 1.0) * t - S)
        }
        TransitionType::Elastic => {
            const P: f64 = 0.3;
            const S: f64 = P / 4.0;
            -(2.0_f64.powf(10.0 * (t - 1.0))) * ((t - 1.0 - S) * TAU / P).sin()
        }
        TransitionType::Bounce => 1.0 - eval_out_bounce(1.0 - t),
        TransitionType::Spring => {
            // Exact boundary spring: at u=0 -> 0.0, at u=1 -> 1.0 with damped overshoot
            let u = 1.0 - t;
            let out = 1.0 + 2.0_f64.powf(-10.0 * u) * ((u * 9.75 - 0.75) * (TAU / 3.0)).sin();
            1.0 - out
        }
    }
}

fn eval_out_bounce(mut t: f64) -> f64 {
    const N1: f64 = 7.5625;
    const D1: f64 = 2.75;
    if t < 1.0 / D1 {
        N1 * t * t
    } else if t < 2.0 / D1 {
        t -= 1.5 / D1;
        N1 * t * t + 0.75
    } else if t < 2.5 / D1 {
        t -= 2.25 / D1;
        N1 * t * t + 0.9375
    } else {
        t -= 2.625 / D1;
        N1 * t * t + 0.984375
    }
}

/// Typed value interpolated by [`PropertyTweener`] and [`MethodTweener`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub enum TweenValue {
    F64(f64),
    Vec2([f32; 2]),
    Vec3([f32; 3]),
    Vec4([f32; 4]),
    Quat([f32; 4]),
    Color([f32; 4]),
}

#[inline]
fn lerp_arr<const N: usize>(a: [f32; N], b: [f32; N], w: f32) -> [f32; N] {
    std::array::from_fn(|i| a[i] + (b[i] - a[i]) * w)
}

#[inline]
fn add_arr<const N: usize>(a: [f32; N], b: [f32; N]) -> [f32; N] {
    std::array::from_fn(|i| a[i] + b[i])
}

impl TweenValue {
    /// Interpolates between `from` and `to` using eased factor `w` (may overshoot `0..1` for `Back`/`Elastic`/`Spring`).
    pub fn interpolate(from: Self, to: Self, w: f64) -> Self {
        let wf = w as f32;
        match (from, to) {
            (Self::F64(a), Self::F64(b)) => Self::F64(a + (b - a) * w),
            (Self::Vec2(a), Self::Vec2(b)) => Self::Vec2(lerp_arr(a, b, wf)),
            (Self::Vec3(a), Self::Vec3(b)) => Self::Vec3(lerp_arr(a, b, wf)),
            (Self::Vec4(a), Self::Vec4(b)) => Self::Vec4(lerp_arr(a, b, wf)),
            (Self::Color(a), Self::Color(b)) => Self::Color(lerp_arr(a, b, wf)),
            (Self::Quat(a), Self::Quat(b)) => {
                let qa = Quat::from_array(a).normalize();
                let qb = Quat::from_array(b).normalize();
                Self::Quat(qa.slerp(qb, wf.clamp(0.0, 1.0)).to_array())
            }
            _ => {
                if w >= 0.5 {
                    to
                } else {
                    from
                }
            }
        }
    }

    /// Relative addition `base + delta` for `as_relative()` tweeners.
    pub fn add_delta(base: Self, delta: Self) -> Self {
        match (base, delta) {
            (Self::F64(a), Self::F64(b)) => Self::F64(a + b),
            (Self::Vec2(a), Self::Vec2(b)) => Self::Vec2(add_arr(a, b)),
            (Self::Vec3(a), Self::Vec3(b)) => Self::Vec3(add_arr(a, b)),
            (Self::Vec4(a), Self::Vec4(b)) => Self::Vec4(add_arr(a, b)),
            (Self::Color(a), Self::Color(b)) => Self::Color(add_arr(a, b)),
            (Self::Quat(a), Self::Quat(b)) => Self::Quat(
                (Quat::from_array(a) * Quat::from_array(b))
                    .normalize()
                    .to_array(),
            ),
            _ => delta,
        }
    }

    pub fn from_ir(val: &IrValue) -> Option<Self> {
        match val {
            IrValue::F64(v) => Some(Self::F64(*v)),
            IrValue::I64(v) => Some(Self::F64(*v as f64)),
            IrValue::Vec2(v) => Some(Self::Vec2(*v)),
            IrValue::Vec3(v) => Some(Self::Vec3(*v)),
            IrValue::Quat(v) => Some(Self::Quat(*v)),
            IrValue::Color(v) => Some(Self::Color(*v)),
            _ => None,
        }
    }

    pub fn to_ir(self) -> IrValue {
        match self {
            Self::F64(v) => IrValue::F64(v),
            Self::Vec2(v) => IrValue::Vec2(v),
            Self::Vec3(v) => IrValue::Vec3(v),
            Self::Vec4(v) => IrValue::Color(v),
            Self::Quat(v) => IrValue::Quat(v),
            Self::Color(v) => IrValue::Color(v),
        }
    }
}

/// Property tweener interpolating `target_id.property` over `duration` after `delay`.
///
/// Mirrors `PropertyTweener` (`scene/animation/tween.cpp`).
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct PropertyTweener {
    pub target_id: u64,
    pub property: String,
    pub initial_val: Option<TweenValue>,
    pub final_val: TweenValue,
    pub duration: f64,
    pub delay: f64,
    pub trans: TransitionType,
    pub ease: EaseType,
    pub as_relative: bool,
    pub elapsed: f64,
    pub finished: bool,
    resolved_initial: Option<TweenValue>,
    resolved_final: Option<TweenValue>,
}

impl PropertyTweener {
    pub fn new(
        target_id: u64,
        property: impl Into<String>,
        final_val: TweenValue,
        duration: f64,
    ) -> Self {
        Self {
            target_id,
            property: property.into(),
            initial_val: None,
            final_val,
            duration: duration.max(0.0),
            delay: 0.0,
            trans: TransitionType::Linear,
            ease: EaseType::InOut,
            as_relative: false,
            elapsed: 0.0,
            finished: false,
            resolved_initial: None,
            resolved_final: None,
        }
    }

    pub fn with_from(&mut self, val: TweenValue) -> &mut Self {
        self.initial_val = Some(val);
        self
    }

    pub fn from(&mut self, val: TweenValue) -> &mut Self {
        self.with_from(val)
    }

    pub fn with_delay(&mut self, delay: f64) -> &mut Self {
        self.delay = delay.max(0.0);
        self
    }

    pub fn set_delay(&mut self, delay: f64) -> &mut Self {
        self.with_delay(delay)
    }

    pub fn with_trans(&mut self, trans: TransitionType) -> &mut Self {
        self.trans = trans;
        self
    }

    pub fn set_trans(&mut self, trans: TransitionType) -> &mut Self {
        self.with_trans(trans)
    }

    pub fn with_ease(&mut self, ease: EaseType) -> &mut Self {
        self.ease = ease;
        self
    }

    pub fn set_ease(&mut self, ease: EaseType) -> &mut Self {
        self.with_ease(ease)
    }

    pub fn as_relative(&mut self) -> &mut Self {
        self.as_relative = true;
        self
    }

    fn reset(&mut self) {
        self.elapsed = 0.0;
        self.finished = false;
        self.resolved_initial = None;
        self.resolved_final = None;
    }

    fn total_duration(&self) -> f64 {
        self.delay + self.duration
    }
}

/// Time-delay tweener pausing step progression for `duration` seconds.
///
/// Mirrors `IntervalTweener` (`scene/animation/tween.cpp`).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct IntervalTweener {
    pub duration: f64,
    pub elapsed: f64,
    pub finished: bool,
}

impl IntervalTweener {
    pub fn new(duration: f64) -> Self {
        Self {
            duration: duration.max(0.0),
            elapsed: 0.0,
            finished: false,
        }
    }

    fn reset(&mut self) {
        self.elapsed = 0.0;
        self.finished = false;
    }
}

/// One-shot callback trigger fired after `delay` seconds.
///
/// Mirrors `CallbackTweener` (`scene/animation/tween.cpp`).
#[derive(Clone)]
pub struct CallbackTweener {
    pub tag: String,
    pub delay: f64,
    pub elapsed: f64,
    pub finished: bool,
    callback: Option<Arc<dyn Fn() + Send + Sync>>,
}

impl PartialEq for CallbackTweener {
    fn eq(&self, other: &Self) -> bool {
        self.tag == other.tag
            && self.delay == other.delay
            && self.elapsed == other.elapsed
            && self.finished == other.finished
    }
}

impl fmt::Debug for CallbackTweener {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CallbackTweener")
            .field("tag", &self.tag)
            .field("delay", &self.delay)
            .field("elapsed", &self.elapsed)
            .field("finished", &self.finished)
            .finish()
    }
}

impl CallbackTweener {
    pub fn new(tag: impl Into<String>) -> Self {
        Self {
            tag: tag.into(),
            delay: 0.0,
            elapsed: 0.0,
            finished: false,
            callback: None,
        }
    }

    pub fn with_callback(&mut self, f: impl Fn() + Send + Sync + 'static) -> &mut Self {
        self.callback = Some(Arc::new(f));
        self
    }

    pub fn with_delay(&mut self, delay: f64) -> &mut Self {
        self.delay = delay.max(0.0);
        self
    }

    pub fn set_delay(&mut self, delay: f64) -> &mut Self {
        self.with_delay(delay)
    }

    fn reset(&mut self) {
        self.elapsed = 0.0;
        self.finished = false;
    }
}

/// Method interpolation tweener emitting interpolated [`TweenValue`] arguments each tick.
///
/// Mirrors `MethodTweener` (`scene/animation/tween.cpp`).
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct MethodTweener {
    pub target_id: u64,
    pub method: String,
    pub from: TweenValue,
    pub to: TweenValue,
    pub duration: f64,
    pub delay: f64,
    pub trans: TransitionType,
    pub ease: EaseType,
    pub elapsed: f64,
    pub finished: bool,
}

impl MethodTweener {
    pub fn new(
        target_id: u64,
        method: impl Into<String>,
        from: TweenValue,
        to: TweenValue,
        duration: f64,
    ) -> Self {
        Self {
            target_id,
            method: method.into(),
            from,
            to,
            duration: duration.max(0.0),
            delay: 0.0,
            trans: TransitionType::Linear,
            ease: EaseType::InOut,
            elapsed: 0.0,
            finished: false,
        }
    }

    pub fn with_delay(&mut self, delay: f64) -> &mut Self {
        self.delay = delay.max(0.0);
        self
    }

    pub fn set_delay(&mut self, delay: f64) -> &mut Self {
        self.with_delay(delay)
    }

    pub fn with_trans(&mut self, trans: TransitionType) -> &mut Self {
        self.trans = trans;
        self
    }

    pub fn set_trans(&mut self, trans: TransitionType) -> &mut Self {
        self.with_trans(trans)
    }

    pub fn with_ease(&mut self, ease: EaseType) -> &mut Self {
        self.ease = ease;
        self
    }

    pub fn set_ease(&mut self, ease: EaseType) -> &mut Self {
        self.with_ease(ease)
    }

    fn reset(&mut self) {
        self.elapsed = 0.0;
        self.finished = false;
    }
}

/// Polymorphic unit inside a [`Tween`] execution step.
#[derive(Clone, PartialEq, Debug)]
pub enum Tweener {
    Property(PropertyTweener),
    Interval(IntervalTweener),
    Callback(CallbackTweener),
    Method(MethodTweener),
}

impl Tweener {
    fn reset(&mut self) {
        match self {
            Self::Property(t) => t.reset(),
            Self::Interval(t) => t.reset(),
            Self::Callback(t) => t.reset(),
            Self::Method(t) => t.reset(),
        }
    }

    fn is_finished(&self) -> bool {
        match self {
            Self::Property(t) => t.finished,
            Self::Interval(t) => t.finished,
            Self::Callback(t) => t.finished,
            Self::Method(t) => t.finished,
        }
    }
}

/// Property mutation emitted by [`Tween::step`].
#[derive(Clone, PartialEq, Debug)]
pub struct TweenPropertyChange {
    pub target_id: u64,
    pub property: String,
    pub value: TweenValue,
}

/// Method invocation emitted by [`Tween::step`].
#[derive(Clone, PartialEq, Debug)]
pub struct TweenMethodCall {
    pub target_id: u64,
    pub method: String,
    pub value: TweenValue,
}

/// Signals and outputs produced during a single [`Tween::step`] tick.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct TweenStepReport {
    pub property_changes: Vec<TweenPropertyChange>,
    pub callbacks_fired: Vec<String>,
    pub method_calls: Vec<TweenMethodCall>,
    pub steps_finished: Vec<usize>,
    pub loops_finished: u32,
    pub finished: bool,
}

/// Godot 4 procedural `Tween` scheduler supporting sequential steps, parallel tweeners,
/// loops, speed scaling, and pause modes.
///
/// Mirrors `Tween` (`scene/animation/tween.cpp`).
#[derive(Clone, PartialEq, Debug)]
pub struct Tween {
    steps: Vec<Vec<Tweener>>,
    current_step: usize,
    pub default_parallel: bool,
    next_parallel: bool,
    pub default_trans: TransitionType,
    pub default_ease: EaseType,
    pub speed_scale: f64,
    pub pause_mode: TweenPauseMode,
    pub process_mode: TweenProcessMode,
    /// `0` = play once (1 loop total); `Some(n)` = total loop iterations; `None` = infinite loops.
    loops_target: Option<u32>,
    loops_completed: u32,
    running: bool,
    valid: bool,
    total_elapsed: f64,
}

impl Default for Tween {
    fn default() -> Self {
        Self::new()
    }
}

impl Tween {
    pub fn new() -> Self {
        Self {
            steps: Vec::new(),
            current_step: 0,
            default_parallel: false,
            next_parallel: false,
            default_trans: TransitionType::Linear,
            default_ease: EaseType::InOut,
            speed_scale: 1.0,
            pause_mode: TweenPauseMode::Bound,
            process_mode: TweenProcessMode::Idle,
            loops_target: Some(1),
            loops_completed: 0,
            running: true,
            valid: true,
            total_elapsed: 0.0,
        }
    }

    pub fn set_parallel(&mut self, parallel: bool) -> &mut Self {
        self.default_parallel = parallel;
        self
    }

    /// Makes the next appended tweener run in parallel with the current step.
    pub fn parallel(&mut self) -> &mut Self {
        self.next_parallel = true;
        self
    }

    /// Forces the next appended tweener into a new sequential step.
    pub fn chain(&mut self) -> &mut Self {
        self.next_parallel = false;
        self
    }

    pub fn set_trans(&mut self, trans: TransitionType) -> &mut Self {
        self.default_trans = trans;
        self
    }

    pub fn set_ease(&mut self, ease: EaseType) -> &mut Self {
        self.default_ease = ease;
        self
    }

    pub fn set_speed_scale(&mut self, speed: f64) -> &mut Self {
        self.speed_scale = speed.max(0.0);
        self
    }

    pub fn set_pause_mode(&mut self, mode: TweenPauseMode) -> &mut Self {
        self.pause_mode = mode;
        self
    }

    /// Sets loop count (`<= 0` = infinite loops, `> 0` = exact loop iterations).
    pub fn set_loops(&mut self, loops: i32) -> &mut Self {
        self.loops_target = if loops <= 0 { None } else { Some(loops as u32) };
        self
    }

    pub fn play(&mut self) {
        if self.valid {
            self.running = true;
        }
    }

    pub fn pause(&mut self) {
        self.running = false;
    }

    pub fn stop(&mut self) {
        self.running = false;
        self.current_step = 0;
        self.loops_completed = 0;
        self.total_elapsed = 0.0;
        for step in &mut self.steps {
            for tw in step {
                tw.reset();
            }
        }
    }

    pub fn kill(&mut self) {
        self.running = false;
        self.valid = false;
    }

    pub fn is_running(&self) -> bool {
        self.running && self.valid
    }

    pub fn is_valid(&self) -> bool {
        self.valid
    }

    pub fn total_elapsed_time(&self) -> f64 {
        self.total_elapsed
    }

    pub fn loops_completed(&self) -> u32 {
        self.loops_completed
    }

    /// Appends a [`PropertyTweener`] using the tween's current default transition/ease.
    pub fn tween_property(
        &mut self,
        target_id: u64,
        property: impl Into<String>,
        final_val: TweenValue,
        duration: f64,
    ) -> &mut PropertyTweener {
        let mut pt = PropertyTweener::new(target_id, property, final_val, duration);
        pt.with_trans(self.default_trans)
            .with_ease(self.default_ease);
        self.push_tweener(Tweener::Property(pt));
        match self.last_tweener_mut() {
            Tweener::Property(p) => p,
            _ => unreachable!(),
        }
    }

    pub fn tween_interval(&mut self, duration: f64) -> &mut IntervalTweener {
        self.push_tweener(Tweener::Interval(IntervalTweener::new(duration)));
        match self.last_tweener_mut() {
            Tweener::Interval(i) => i,
            _ => unreachable!(),
        }
    }

    pub fn tween_callback(&mut self, tag: impl Into<String>) -> &mut CallbackTweener {
        self.push_tweener(Tweener::Callback(CallbackTweener::new(tag)));
        match self.last_tweener_mut() {
            Tweener::Callback(c) => c,
            _ => unreachable!(),
        }
    }

    pub fn tween_method(
        &mut self,
        target_id: u64,
        method: impl Into<String>,
        from: TweenValue,
        to: TweenValue,
        duration: f64,
    ) -> &mut MethodTweener {
        let mut mt = MethodTweener::new(target_id, method, from, to, duration);
        mt.with_trans(self.default_trans)
            .with_ease(self.default_ease);
        self.push_tweener(Tweener::Method(mt));
        match self.last_tweener_mut() {
            Tweener::Method(m) => m,
            _ => unreachable!(),
        }
    }

    fn push_tweener(&mut self, tw: Tweener) {
        let join_parallel = self.next_parallel || (self.default_parallel && !self.steps.is_empty());
        self.next_parallel = false;
        if join_parallel && let Some(last_step) = self.steps.last_mut() {
            last_step.push(tw);
        } else {
            self.steps.push(vec![tw]);
        }
    }

    fn last_tweener_mut(&mut self) -> &mut Tweener {
        self.steps.last_mut().unwrap().last_mut().unwrap()
    }

    /// Deterministically advances the tween by `dt` seconds.
    ///
    /// Pass `read_property` to resolve initial values for [`PropertyTweener`]s omitting `.with_from(...)`.
    pub fn step_with_reader(
        &mut self,
        dt: f64,
        tree_paused: bool,
        read_property: impl FnMut(u64, &str) -> Option<TweenValue>,
    ) -> TweenStepReport {
        let mut report = TweenStepReport::default();
        self.step_with_reader_into(dt, tree_paused, read_property, &mut report);
        report
    }

    /// Deterministically advances the tween by `dt` seconds, reusing `report` buffers
    /// to avoid per-tick heap allocations in steady-state loops.
    pub fn step_with_reader_into(
        &mut self,
        dt: f64,
        tree_paused: bool,
        mut read_property: impl FnMut(u64, &str) -> Option<TweenValue>,
        report: &mut TweenStepReport,
    ) {
        report.property_changes.clear();
        report.callbacks_fired.clear();
        report.method_calls.clear();
        report.steps_finished.clear();
        report.loops_finished = 0;
        report.finished = false;
        if !self.valid || !self.running || self.steps.is_empty() || dt < 0.0 {
            return;
        }
        if tree_paused && self.pause_mode != TweenPauseMode::Process {
            return;
        }

        let mut remaining_dt = dt * self.speed_scale;
        self.total_elapsed += remaining_dt;

        // Guard loop iterations for zero-duration instant steps
        let mut guard = 0usize;
        while remaining_dt >= 0.0 && self.running && guard < 1024 {
            guard += 1;
            if self.current_step >= self.steps.len() {
                self.loops_completed += 1;
                report.loops_finished += 1;
                if let Some(target_loops) = self.loops_target
                    && self.loops_completed >= target_loops
                {
                    self.running = false;
                    self.valid = false;
                    report.finished = true;
                    break;
                }
                self.current_step = 0;
                for step in &mut self.steps {
                    for tw in step {
                        tw.reset();
                    }
                }
                if remaining_dt <= 1e-12 {
                    break;
                }
            }

            let step_idx = self.current_step;
            let mut max_step_used = 0.0f64;
            let mut all_done = true;

            for tw in &mut self.steps[step_idx] {
                if tw.is_finished() {
                    continue;
                }
                let prev_elapsed = match tw {
                    Tweener::Property(p) => p.elapsed,
                    Tweener::Interval(iv) => iv.elapsed,
                    Tweener::Callback(cb) => cb.elapsed,
                    Tweener::Method(m) => m.elapsed,
                };
                match tw {
                    Tweener::Property(p) => {
                        if p.resolved_initial.is_none() {
                            let init = p
                                .initial_val
                                .or_else(|| read_property(p.target_id, &p.property))
                                .unwrap_or(p.final_val);
                            p.resolved_initial = Some(init);
                            p.resolved_final = Some(if p.as_relative {
                                TweenValue::add_delta(init, p.final_val)
                            } else {
                                p.final_val
                            });
                        }
                        let total = p.total_duration();
                        p.elapsed = (p.elapsed + remaining_dt).min(total);
                        max_step_used = max_step_used.max(p.elapsed - prev_elapsed);
                        if p.elapsed >= p.delay {
                            let val = eval_tweener_value(
                                p.resolved_initial.unwrap(),
                                p.resolved_final.unwrap(),
                                p.elapsed - p.delay,
                                p.duration,
                                p.trans,
                                p.ease,
                            );
                            report.property_changes.push(TweenPropertyChange {
                                target_id: p.target_id,
                                property: p.property.clone(),
                                value: val,
                            });
                        }
                        if p.elapsed >= total - 1e-9 {
                            p.finished = true;
                        } else {
                            all_done = false;
                        }
                    }
                    Tweener::Interval(iv) => {
                        iv.elapsed = (iv.elapsed + remaining_dt).min(iv.duration);
                        max_step_used = max_step_used.max(iv.elapsed - prev_elapsed);
                        if iv.elapsed >= iv.duration - 1e-9 {
                            iv.finished = true;
                        } else {
                            all_done = false;
                        }
                    }
                    Tweener::Callback(cb) => {
                        cb.elapsed = (cb.elapsed + remaining_dt).min(cb.delay);
                        max_step_used = max_step_used.max(cb.elapsed - prev_elapsed);
                        if cb.elapsed >= cb.delay - 1e-9 {
                            cb.finished = true;
                            report.callbacks_fired.push(cb.tag.clone());
                            if let Some(ref f) = cb.callback {
                                f();
                            }
                        } else {
                            all_done = false;
                        }
                    }
                    Tweener::Method(m) => {
                        let total = m.delay + m.duration;
                        m.elapsed = (m.elapsed + remaining_dt).min(total);
                        max_step_used = max_step_used.max(m.elapsed - prev_elapsed);
                        if m.elapsed >= m.delay {
                            let val = eval_tweener_value(
                                m.from,
                                m.to,
                                m.elapsed - m.delay,
                                m.duration,
                                m.trans,
                                m.ease,
                            );
                            report.method_calls.push(TweenMethodCall {
                                target_id: m.target_id,
                                method: m.method.clone(),
                                value: val,
                            });
                        }
                        if m.elapsed >= total - 1e-9 {
                            m.finished = true;
                        } else {
                            all_done = false;
                        }
                    }
                }
            }

            if all_done {
                report.steps_finished.push(step_idx);
                self.current_step += 1;
                remaining_dt = (remaining_dt - max_step_used).max(0.0);
                if remaining_dt <= 1e-12 && self.current_step < self.steps.len() {
                    break;
                }
            } else {
                break;
            }
        }
    }

    /// Convenience deterministic step without external property lookup.
    pub fn step(&mut self, dt: f64) -> TweenStepReport {
        self.step_with_reader(dt, false, |_, _| None)
    }

    /// Steps this tween and applies resulting property updates directly into an [`IrScene`].
    pub fn step_into_scene(
        &mut self,
        scene: &mut IrScene,
        dt: f64,
        paused: bool,
    ) -> TweenStepReport {
        let mut id_map: BTreeMap<u64, NodeId> = BTreeMap::new();
        for &nid in scene.nodes.keys() {
            let packed = (u64::from(nid.generation.get()) << 32) | u64::from(nid.index);
            id_map.insert(packed, nid);
            id_map.entry(u64::from(nid.index)).or_insert(nid);
        }

        let report = self.step_with_reader(dt, paused, |target_id, prop| {
            let nid = id_map.get(&target_id)?;
            let node = scene.nodes.get(nid)?;
            node.properties.get(prop).and_then(TweenValue::from_ir)
        });

        for ch in &report.property_changes {
            if let Some(nid) = id_map.get(&ch.target_id)
                && let Some(node) = scene.nodes.get_mut(nid)
            {
                node.properties
                    .insert(ch.property.clone(), ch.value.to_ir());
            }
        }

        report
    }
}

#[inline]
fn eval_tweener_value(
    from: TweenValue,
    to: TweenValue,
    active_t: f64,
    duration: f64,
    trans: TransitionType,
    ease: EaseType,
) -> TweenValue {
    let u = if duration <= 1e-9 {
        1.0
    } else {
        (active_t / duration).clamp(0.0, 1.0)
    };
    TweenValue::interpolate(from, to, evaluate_transition_ease(trans, ease, u))
}

// ============================================================================
// Part 2: Godot 4 Theme & StyleBox Cascade
// ============================================================================

/// Box edge inset/outset distances (`left, top, right, bottom`) in logical pixels.
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct StyleMargins {
    pub left: f32,
    pub top: f32,
    pub right: f32,
    pub bottom: f32,
}

impl StyleMargins {
    pub const ZERO: Self = Self {
        left: 0.0,
        top: 0.0,
        right: 0.0,
        bottom: 0.0,
    };

    pub const fn all(v: f32) -> Self {
        Self {
            left: v,
            top: v,
            right: v,
            bottom: v,
        }
    }

    pub const fn symmetric(horizontal: f32, vertical: f32) -> Self {
        Self {
            left: horizontal,
            top: vertical,
            right: horizontal,
            bottom: vertical,
        }
    }

    pub const fn to_array(self) -> [f32; 4] {
        [self.left, self.top, self.right, self.bottom]
    }

    #[inline]
    fn resolve_with(self, fallback: [f32; 4]) -> Self {
        Self {
            left: if self.left < 0.0 {
                fallback[0]
            } else {
                self.left
            },
            top: if self.top < 0.0 {
                fallback[1]
            } else {
                self.top
            },
            right: if self.right < 0.0 {
                fallback[2]
            } else {
                self.right
            },
            bottom: if self.bottom < 0.0 {
                fallback[3]
            } else {
                self.bottom
            },
        }
    }

    #[inline]
    fn expand_rect(self, control_rect: ControlRect) -> ControlRect {
        ControlRect::new(
            control_rect.x - self.left,
            control_rect.y - self.top,
            control_rect.width + self.left + self.right,
            control_rect.height + self.top + self.bottom,
        )
    }
}

/// Corner rounding radii in pixels matching Godot's `StyleBoxFlat`.
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct CornerRadii {
    pub top_left: f32,
    pub top_right: f32,
    pub bottom_right: f32,
    pub bottom_left: f32,
}

impl CornerRadii {
    pub const fn all(r: f32) -> Self {
        Self {
            top_left: r,
            top_right: r,
            bottom_right: r,
            bottom_left: r,
        }
    }
}

/// Per-edge border thicknesses in pixels matching Godot's `StyleBoxFlat`.
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct BorderWidths {
    pub left: f32,
    pub top: f32,
    pub right: f32,
    pub bottom: f32,
}

impl BorderWidths {
    pub const fn all(w: f32) -> Self {
        Self {
            left: w,
            top: w,
            right: w,
            bottom: w,
        }
    }
}

/// Godot 4 `StyleBoxFlat` panel/button descriptor with borders, corner radii,
/// anti-aliased shadow, expand margins, and content margins.
///
/// Mirrors `StyleBoxFlat` (`scene/resources/style_box_flat.h`).
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct StyleBoxFlat {
    pub bg_color: [f32; 4],
    pub draw_center: bool,
    pub border_width: BorderWidths,
    pub border_color: [f32; 4],
    pub border_blend: bool,
    pub corner_radius: CornerRadii,
    pub corner_detail: u32,
    pub expand_margin: StyleMargins,
    /// Negative content margin values fall back to border widths in Godot 4.
    pub content_margin: StyleMargins,
    pub shadow_color: [f32; 4],
    pub shadow_size: f32,
    pub shadow_offset: [f32; 2],
    pub anti_aliased: bool,
    pub anti_aliasing_size: f32,
}

impl Default for StyleBoxFlat {
    fn default() -> Self {
        Self {
            bg_color: [0.6, 0.6, 0.6, 1.0],
            draw_center: true,
            border_width: BorderWidths::default(),
            border_color: [0.8, 0.8, 0.8, 1.0],
            border_blend: false,
            corner_radius: CornerRadii::default(),
            corner_detail: 8,
            expand_margin: StyleMargins::ZERO,
            content_margin: StyleMargins::all(-1.0),
            shadow_color: [0.0, 0.0, 0.0, 0.6],
            shadow_size: 0.0,
            shadow_offset: [0.0, 0.0],
            anti_aliased: true,
            anti_aliasing_size: 1.0,
        }
    }
}

impl StyleBoxFlat {
    pub fn effective_content_margins(&self) -> StyleMargins {
        let b = &self.border_width;
        self.content_margin
            .resolve_with([b.left, b.top, b.right, b.bottom])
    }

    pub fn outer_draw_rect(&self, control_rect: ControlRect) -> ControlRect {
        self.expand_margin.expand_rect(control_rect)
    }
}

/// 9-patch axis scaling mode matching Godot `StyleBoxTexture::AxisStretchMode`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, Serialize, Deserialize)]
pub enum NinePatchStretchMode {
    #[default]
    Stretch,
    Tile,
    TileFit,
}

/// Single output quad of a 9-patch [`StyleBoxTexture`] layout.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct NinePatchQuad {
    pub dst_rect: ControlRect,
    pub uv_min: [f32; 2],
    pub uv_max: [f32; 2],
}

/// Godot 4 `StyleBoxTexture` descriptor with 9-patch slicing metrics.
///
/// Mirrors `StyleBoxTexture` (`scene/resources/style_box_texture.h`).
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct StyleBoxTexture {
    pub texture_path: String,
    pub texture_margins: StyleMargins,
    pub expand_margin: StyleMargins,
    pub content_margin: StyleMargins,
    pub axis_stretch_horizontal: NinePatchStretchMode,
    pub axis_stretch_vertical: NinePatchStretchMode,
    pub modulate_color: [f32; 4],
    pub draw_center: bool,
}

impl Default for StyleBoxTexture {
    fn default() -> Self {
        Self {
            texture_path: String::new(),
            texture_margins: StyleMargins::ZERO,
            expand_margin: StyleMargins::ZERO,
            content_margin: StyleMargins::all(-1.0),
            axis_stretch_horizontal: NinePatchStretchMode::Stretch,
            axis_stretch_vertical: NinePatchStretchMode::Stretch,
            modulate_color: [1.0, 1.0, 1.0, 1.0],
            draw_center: true,
        }
    }
}

impl StyleBoxTexture {
    pub fn effective_content_margins(&self) -> StyleMargins {
        self.content_margin
            .resolve_with(self.texture_margins.to_array())
    }

    pub fn outer_draw_rect(&self, control_rect: ControlRect) -> ControlRect {
        self.expand_margin.expand_rect(control_rect)
    }

    /// Computes exact 9-patch screen rectangles and normalized UVs (`[0, 1]`) for `control_rect`.
    ///
    /// Automatically clamps corner slices proportionally when `control_rect` is smaller
    /// than `margin_left + margin_right` or `margin_top + margin_bottom`.
    pub fn compute_nine_patch_slices(
        &self,
        control_rect: ControlRect,
        texture_size: [f32; 2],
    ) -> Vec<NinePatchQuad> {
        let dst = self.outer_draw_rect(control_rect);
        let tw = texture_size[0].max(1.0);
        let th = texture_size[1].max(1.0);

        let mut ml = self.texture_margins.left.max(0.0);
        let mut mr = self.texture_margins.right.max(0.0);
        let mut mt = self.texture_margins.top.max(0.0);
        let mut mb = self.texture_margins.bottom.max(0.0);

        let h_sum = ml + mr;
        if h_sum > dst.width && h_sum > 1e-4 {
            let s = dst.width / h_sum;
            ml *= s;
            mr *= s;
        }
        let v_sum = mt + mb;
        if v_sum > dst.height && v_sum > 1e-4 {
            let s = dst.height / v_sum;
            mt *= s;
            mb *= s;
        }

        let xs = [dst.x, dst.x + ml, dst.right() - mr, dst.right()];
        let ys = [dst.y, dst.y + mt, dst.bottom() - mb, dst.bottom()];
        let us = [
            0.0,
            (self.texture_margins.left.max(0.0) / tw).clamp(0.0, 1.0),
            (1.0 - self.texture_margins.right.max(0.0) / tw).clamp(0.0, 1.0),
            1.0,
        ];
        let vs = [
            0.0,
            (self.texture_margins.top.max(0.0) / th).clamp(0.0, 1.0),
            (1.0 - self.texture_margins.bottom.max(0.0) / th).clamp(0.0, 1.0),
            1.0,
        ];

        let mut quads = Vec::with_capacity(9);
        for row in 0..3 {
            let h = ys[row + 1] - ys[row];
            if h <= 1e-5 {
                continue;
            }
            for col in 0..3 {
                if !self.draw_center && row == 1 && col == 1 {
                    continue;
                }
                let w = xs[col + 1] - xs[col];
                if w <= 1e-5 {
                    continue;
                }
                quads.push(NinePatchQuad {
                    dst_rect: ControlRect::new(xs[col], ys[row], w, h),
                    uv_min: [us[col], vs[row]],
                    uv_max: [us[col + 1], vs[row + 1]],
                });
            }
        }
        quads
    }
}

/// Separator line stylebox matching Godot's `StyleBoxLine`.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct StyleBoxLine {
    pub color: [f32; 4],
    pub thickness: f32,
    pub grow_begin: f32,
    pub grow_end: f32,
    pub vertical: bool,
    pub content_margin: StyleMargins,
}

impl Default for StyleBoxLine {
    fn default() -> Self {
        Self {
            color: [0.0, 0.0, 0.0, 1.0],
            thickness: 1.0,
            grow_begin: 1.0,
            grow_end: 1.0,
            vertical: false,
            content_margin: StyleMargins::ZERO,
        }
    }
}

/// Invisible spacing stylebox matching Godot's `StyleBoxEmpty`.
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct StyleBoxEmpty {
    pub content_margin: StyleMargins,
}

/// Polymorphic UI box skinning descriptor matching Godot's `StyleBox`.
///
/// Mirrors `StyleBox` (`scene/resources/style_box.h`).
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub enum StyleBox {
    Flat(StyleBoxFlat),
    Texture(StyleBoxTexture),
    Line(StyleBoxLine),
    Empty(StyleBoxEmpty),
}

impl StyleBox {
    pub fn content_margins(&self) -> StyleMargins {
        match self {
            Self::Flat(f) => f.effective_content_margins(),
            Self::Texture(t) => t.effective_content_margins(),
            Self::Line(l) => l.content_margin,
            Self::Empty(e) => e.content_margin,
        }
    }

    pub fn outer_draw_rect(&self, control_rect: ControlRect) -> ControlRect {
        match self {
            Self::Flat(f) => f.outer_draw_rect(control_rect),
            Self::Texture(t) => t.outer_draw_rect(control_rect),
            Self::Line(_) | Self::Empty(_) => control_rect,
        }
    }

    /// Computes inner content rect after subtracting effective content margins.
    pub fn inner_content_rect(&self, control_rect: ControlRect) -> ControlRect {
        let m = self.content_margins();
        ControlRect::new(
            control_rect.x + m.left,
            control_rect.y + m.top,
            (control_rect.width - m.left - m.right).max(0.0),
            (control_rect.height - m.top - m.bottom).max(0.0),
        )
    }

    /// Converts effective content margins directly into [`ContainerKind::MarginContainer`] for `ui_layout.rs`.
    pub fn to_margin_container_kind(&self) -> ContainerKind {
        ContainerKind::MarginContainer {
            margins: self.content_margins().to_array(),
        }
    }
}

/// Theme item category matching Godot's `Theme::DataType`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum ThemeDataType {
    Color,
    Constant,
    FontSize,
    StyleBox,
    Icon,
    Font,
}

/// Hierarchical UI skinning catalog (`Color`, `Constant`, `FontSize`, `StyleBox`, `Icon`, `Font`)
/// with type-variation chains.
///
/// Mirrors `Theme` (`scene/resources/theme.cpp`).
#[derive(Clone, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct Theme {
    pub default_font: Option<String>,
    pub default_font_size: Option<i32>,
    pub colors: BTreeMap<(String, String), [f32; 4]>,
    pub constants: BTreeMap<(String, String), i32>,
    pub font_sizes: BTreeMap<(String, String), i32>,
    pub styleboxes: BTreeMap<(String, String), StyleBox>,
    pub icons: BTreeMap<(String, String), String>,
    pub fonts: BTreeMap<(String, String), String>,
    pub type_variations: BTreeMap<String, String>,
}

impl Theme {
    pub fn new() -> Self {
        Self::default()
    }

    /// Built-in default theme matching Godot 4's `ThemeDB` baseline widgets.
    pub fn default_theme() -> Self {
        let mut t = Self {
            default_font: Some("builtin://sans".into()),
            default_font_size: Some(16),
            ..Self::default()
        };

        // Button
        t.set_color("Button", "font_color", [0.875, 0.875, 0.875, 1.0]);
        t.set_color("Button", "font_hover_color", [0.95, 0.95, 0.95, 1.0]);
        t.set_color("Button", "font_disabled_color", [0.875, 0.875, 0.875, 0.5]);
        t.set_constant("Button", "h_separation", 4);
        t.set_font_size("Button", "font_size", 16);
        t.set_stylebox(
            "Button",
            "normal",
            StyleBox::Flat(StyleBoxFlat {
                bg_color: [0.18, 0.19, 0.22, 0.92],
                corner_radius: CornerRadii::all(4.0),
                content_margin: StyleMargins::symmetric(8.0, 4.0),
                ..Default::default()
            }),
        );
        t.set_stylebox(
            "Button",
            "hover",
            StyleBox::Flat(StyleBoxFlat {
                bg_color: [0.25, 0.27, 0.31, 0.96],
                corner_radius: CornerRadii::all(4.0),
                content_margin: StyleMargins::symmetric(8.0, 4.0),
                ..Default::default()
            }),
        );

        // Panel & Label
        t.set_stylebox(
            "Panel",
            "panel",
            StyleBox::Flat(StyleBoxFlat {
                bg_color: [0.12, 0.13, 0.16, 0.9],
                border_width: BorderWidths::all(1.0),
                border_color: [0.25, 0.27, 0.32, 1.0],
                corner_radius: CornerRadii::all(4.0),
                content_margin: StyleMargins::all(6.0),
                ..Default::default()
            }),
        );
        t.set_color("Label", "font_color", [1.0, 1.0, 1.0, 1.0]);
        t.set_constant("Label", "line_spacing", 3);
        t.set_constant("MarginContainer", "margin_left", 0);
        t.set_constant("MarginContainer", "margin_top", 0);
        t.set_constant("MarginContainer", "margin_right", 0);
        t.set_constant("MarginContainer", "margin_bottom", 0);

        t
    }

    pub fn set_color(
        &mut self,
        theme_type: impl Into<String>,
        name: impl Into<String>,
        color: [f32; 4],
    ) {
        self.colors.insert((theme_type.into(), name.into()), color);
    }

    pub fn set_constant(
        &mut self,
        theme_type: impl Into<String>,
        name: impl Into<String>,
        val: i32,
    ) {
        self.constants.insert((theme_type.into(), name.into()), val);
    }

    pub fn set_font_size(
        &mut self,
        theme_type: impl Into<String>,
        name: impl Into<String>,
        size: i32,
    ) {
        self.font_sizes
            .insert((theme_type.into(), name.into()), size.max(1));
    }

    pub fn set_stylebox(
        &mut self,
        theme_type: impl Into<String>,
        name: impl Into<String>,
        stylebox: StyleBox,
    ) {
        self.styleboxes
            .insert((theme_type.into(), name.into()), stylebox);
    }

    pub fn set_icon(
        &mut self,
        theme_type: impl Into<String>,
        name: impl Into<String>,
        icon_path: impl Into<String>,
    ) {
        self.icons
            .insert((theme_type.into(), name.into()), icon_path.into());
    }

    pub fn set_font(
        &mut self,
        theme_type: impl Into<String>,
        name: impl Into<String>,
        font_path: impl Into<String>,
    ) {
        self.fonts
            .insert((theme_type.into(), name.into()), font_path.into());
    }

    pub fn set_type_variation(
        &mut self,
        variation: impl Into<String>,
        base_type: impl Into<String>,
    ) {
        self.type_variations
            .insert(variation.into(), base_type.into());
    }

    fn lookup_in_chain<'a, V>(
        &'a self,
        map: &'a BTreeMap<(String, String), V>,
        theme_type: &str,
        name: &str,
    ) -> Option<&'a V> {
        let mut visited = [""; 16];
        let mut visited_len = 0usize;
        let mut key = (String::new(), name.to_string());
        let mut cur = theme_type;
        while visited_len < 16 && !visited[..visited_len].contains(&cur) {
            visited[visited_len] = cur;
            visited_len += 1;
            key.0.clear();
            key.0.push_str(cur);
            if let Some(v) = map.get(&key) {
                return Some(v);
            }
            let Some(base) = self.type_variations.get(cur) else {
                break;
            };
            cur = base.as_str();
        }
        None
    }

    pub fn get_color(&self, theme_type: &str, name: &str) -> Option<[f32; 4]> {
        self.lookup_in_chain(&self.colors, theme_type, name)
            .copied()
    }

    pub fn get_constant(&self, theme_type: &str, name: &str) -> Option<i32> {
        self.lookup_in_chain(&self.constants, theme_type, name)
            .copied()
    }

    pub fn get_font_size(&self, theme_type: &str, name: &str) -> Option<i32> {
        self.lookup_in_chain(&self.font_sizes, theme_type, name)
            .copied()
            .or(self.default_font_size)
    }

    pub fn get_stylebox(&self, theme_type: &str, name: &str) -> Option<&StyleBox> {
        self.lookup_in_chain(&self.styleboxes, theme_type, name)
    }

    pub fn get_icon(&self, theme_type: &str, name: &str) -> Option<&str> {
        self.lookup_in_chain(&self.icons, theme_type, name)
            .map(String::as_str)
    }

    pub fn get_font(&self, theme_type: &str, name: &str) -> Option<&str> {
        self.lookup_in_chain(&self.fonts, theme_type, name)
            .map(String::as_str)
            .or(self.default_font.as_deref())
    }
}

/// Per-Control local theme property overrides (`Control.add_theme_*_override`).
#[derive(Clone, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct ControlThemeOverrides {
    pub colors: BTreeMap<String, [f32; 4]>,
    pub constants: BTreeMap<String, i32>,
    pub font_sizes: BTreeMap<String, i32>,
    pub styleboxes: BTreeMap<String, StyleBox>,
    pub icons: BTreeMap<String, String>,
    pub fonts: BTreeMap<String, String>,
}

/// Multi-tier theme resolver implementing Godot 4's `local_override -> control_theme -> ancestors -> fallback -> default_theme` cascade.
///
/// Mirrors `Control::_get_theme_item` (`scene/gui/control.cpp`).
#[derive(Clone, Debug)]
pub struct ThemeCascade<'a> {
    pub local_overrides: Option<&'a ControlThemeOverrides>,
    /// Ordered nearest-first (`[self_theme, parent_theme, ..., root_theme]`).
    pub theme_stack: Vec<&'a Theme>,
    pub fallback_theme: Option<&'a Theme>,
    pub default_theme: &'a Theme,
}

impl<'a> ThemeCascade<'a> {
    pub fn new(default_theme: &'a Theme) -> Self {
        Self {
            local_overrides: None,
            theme_stack: Vec::new(),
            fallback_theme: None,
            default_theme,
        }
    }

    pub fn with_local_overrides(mut self, overrides: &'a ControlThemeOverrides) -> Self {
        self.local_overrides = Some(overrides);
        self
    }

    pub fn push_theme(mut self, theme: &'a Theme) -> Self {
        self.theme_stack.push(theme);
        self
    }

    pub fn with_fallback(mut self, fallback: &'a Theme) -> Self {
        self.fallback_theme = Some(fallback);
        self
    }

    fn iter_themes(&self) -> impl Iterator<Item = &'a Theme> + '_ {
        self.theme_stack
            .iter()
            .copied()
            .chain(self.fallback_theme)
            .chain(std::iter::once(self.default_theme))
    }

    fn resolve_item<T>(
        &self,
        from_local: impl FnOnce(&'a ControlThemeOverrides) -> Option<T>,
        from_theme: impl Fn(&'a Theme) -> Option<T>,
    ) -> Option<T> {
        if let Some(ov) = self.local_overrides
            && let Some(val) = from_local(ov)
        {
            return Some(val);
        }
        self.iter_themes().find_map(from_theme)
    }

    pub fn get_color(&self, theme_type: &str, name: &str) -> Option<[f32; 4]> {
        self.resolve_item(
            |ov| ov.colors.get(name).copied(),
            |th| th.get_color(theme_type, name),
        )
    }

    pub fn get_constant(&self, theme_type: &str, name: &str) -> Option<i32> {
        self.resolve_item(
            |ov| ov.constants.get(name).copied(),
            |th| th.get_constant(theme_type, name),
        )
    }

    pub fn get_font_size(&self, theme_type: &str, name: &str) -> Option<i32> {
        self.resolve_item(
            |ov| ov.font_sizes.get(name).copied(),
            |th| th.get_font_size(theme_type, name),
        )
    }

    pub fn get_stylebox(&self, theme_type: &str, name: &str) -> Option<&'a StyleBox> {
        self.resolve_item(
            |ov| ov.styleboxes.get(name),
            |th| th.get_stylebox(theme_type, name),
        )
    }

    pub fn get_icon(&self, theme_type: &str, name: &str) -> Option<&'a str> {
        self.resolve_item(
            |ov| ov.icons.get(name).map(String::as_str),
            |th| th.get_icon(theme_type, name),
        )
    }

    pub fn get_font(&self, theme_type: &str, name: &str) -> Option<&'a str> {
        self.resolve_item(
            |ov| ov.fonts.get(name).map(String::as_str),
            |th| th.get_font(theme_type, name),
        )
    }
}

/// Applies resolved [`StyleBox`] content margins onto a [`ControlLayoutNode`] (`MarginContainer`
/// or expanding `min_size` by padding) for direct integration with [`crate::ui_layout::solve_control_hierarchy`].
pub fn apply_themed_stylebox_to_layout(node: &mut ControlLayoutNode, style: &StyleBox) {
    let m = style.content_margins();
    if matches!(node.kind, ContainerKind::MarginContainer { .. }) {
        node.kind = ContainerKind::MarginContainer {
            margins: m.to_array(),
        };
    } else {
        node.min_size[0] = (node.min_size[0] + m.left + m.right).max(0.0);
        node.min_size[1] = (node.min_size[1] + m.top + m.bottom).max(0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui_layout::{AnchorPreset, solve_control_hierarchy};
    use foreplay_ir::IrNode;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn tween_all_twelve_transitions_and_four_eases_boundary_exact() {
        let all_trans = [
            TransitionType::Linear,
            TransitionType::Sine,
            TransitionType::Quint,
            TransitionType::Quart,
            TransitionType::Quad,
            TransitionType::Expo,
            TransitionType::Elastic,
            TransitionType::Cubic,
            TransitionType::Circ,
            TransitionType::Bounce,
            TransitionType::Back,
            TransitionType::Spring,
        ];
        let all_eases = [
            EaseType::In,
            EaseType::Out,
            EaseType::InOut,
            EaseType::OutIn,
        ];
        for trans in all_trans {
            for ease in all_eases {
                let y0 = evaluate_transition_ease(trans, ease, 0.0);
                let y1 = evaluate_transition_ease(trans, ease, 1.0);
                assert!((y0 - 0.0).abs() < 1e-6, "{trans:?}/{ease:?} at 0 -> {y0}");
                assert!((y1 - 1.0).abs() < 1e-6, "{trans:?}/{ease:?} at 1 -> {y1}");
                let y_mid = evaluate_transition_ease(trans, ease, 0.5);
                assert!(y_mid.is_finite());
            }
        }
    }

    #[test]
    fn tween_parallel_chain_loops_callbacks_methods_and_ir_scene_binding() {
        let mut scene = IrScene::new("TweenTest");
        let nid = NodeId::new(1, 1).unwrap();
        let packed = (u64::from(nid.generation.get()) << 32) | u64::from(nid.index);
        let mut props = BTreeMap::new();
        props.insert("alpha".into(), IrValue::F64(0.0));
        props.insert("translation".into(), IrValue::Vec3([1.0, 0.0, 0.0]));
        scene.nodes.insert(
            nid,
            IrNode {
                id: nid,
                name: "Panel".into(),
                class_name: "Control".into(),
                parent: None,
                instance_scene: None,
                properties: props,
                groups: vec![],
            },
        );

        let cb_hits = Arc::new(AtomicUsize::new(0));
        let cb_hits_clone = Arc::clone(&cb_hits);

        let mut tween = Tween::new();
        tween.set_loops(2);
        tween
            .tween_property(packed, "alpha", TweenValue::F64(1.0), 0.5)
            .with_trans(TransitionType::Quad)
            .with_ease(EaseType::Out);
        tween
            .parallel()
            .tween_property(
                packed,
                "translation",
                TweenValue::Vec3([4.0, 0.0, 0.0]),
                0.5,
            )
            .as_relative();
        tween.chain().tween_interval(0.25);
        tween.tween_callback("step_done").with_callback(move || {
            cb_hits_clone.fetch_add(1, Ordering::SeqCst);
        });
        tween.tween_method(
            packed,
            "set_progress",
            TweenValue::F64(0.0),
            TweenValue::F64(100.0),
            0.25,
        );

        // Paused tree blocks Bound tween
        let r_paused = tween.step_into_scene(&mut scene, 0.5, true);
        assert!(r_paused.property_changes.is_empty());

        // Loop 1: 0.5s completes step 0 (alpha -> 1.0, translation -> 1 + 4 = 5.0)
        let r1 = tween.step_into_scene(&mut scene, 0.5, false);
        assert_eq!(r1.steps_finished, vec![0]);
        assert_eq!(
            scene.nodes[&nid].properties.get("alpha"),
            Some(&IrValue::F64(1.0))
        );
        assert_eq!(
            scene.nodes[&nid].properties.get("translation"),
            Some(&IrValue::Vec3([5.0, 0.0, 0.0]))
        );

        // 0.25s completes interval, fires callback, and begins method tweener -> another 0.25s completes loop 1
        let r2 = tween.step_into_scene(&mut scene, 0.5, false);
        assert_eq!(r2.callbacks_fired, vec!["step_done".to_string()]);
        assert_eq!(cb_hits.load(Ordering::SeqCst), 1);
        assert_eq!(r2.loops_finished, 1);
        assert!(!r2.finished);

        // Loop 2 (1.0s total) finishes tween
        let r3 = tween.step_into_scene(&mut scene, 1.0, false);
        assert!(r3.finished);
        assert!(!tween.is_running());
        assert_eq!(cb_hits.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn theme_cascade_stylebox_nine_patch_and_ui_layout_integration() {
        let default_theme = Theme::default_theme();
        let mut fallback = Theme::new();
        fallback.set_color("Button", "font_color", [0.2, 0.8, 1.0, 1.0]);
        fallback.set_type_variation("PrimaryButton", "Button");

        let mut local_theme = Theme::new();
        let tex_box = StyleBox::Texture(StyleBoxTexture {
            texture_path: "res://ui/btn_9patch.png".into(),
            texture_margins: StyleMargins::all(8.0),
            content_margin: StyleMargins::symmetric(12.0, 6.0),
            expand_margin: StyleMargins::all(2.0),
            ..Default::default()
        });
        local_theme.set_stylebox("Button", "normal", tex_box.clone());

        let mut overrides = ControlThemeOverrides::default();
        overrides.constants.insert("h_separation".into(), 10);

        let cascade = ThemeCascade::new(&default_theme)
            .with_fallback(&fallback)
            .push_theme(&local_theme)
            .with_local_overrides(&overrides);

        // Local override wins over default_theme
        assert_eq!(
            cascade.get_constant("PrimaryButton", "h_separation"),
            Some(10)
        );
        // Type variation PrimaryButton -> Button resolves in fallback theme
        assert_eq!(
            cascade.get_color("PrimaryButton", "font_color"),
            Some([0.2, 0.8, 1.0, 1.0])
        );
        // StyleBox resolves from local_theme
        let resolved_sb = cascade.get_stylebox("Button", "normal").unwrap();
        assert_eq!(resolved_sb, &tex_box);

        // 9-patch slice test on StyleBoxTexture
        if let StyleBox::Texture(tb) = resolved_sb {
            let quads = tb
                .compute_nine_patch_slices(ControlRect::new(10.0, 10.0, 100.0, 40.0), [64.0, 64.0]);
            assert_eq!(quads.len(), 9);
            // Outer draw rect expands by 2px on each side -> width = 104, height = 44
            assert_eq!(quads[0].dst_rect, ControlRect::new(8.0, 8.0, 8.0, 8.0));
            assert_eq!(quads[4].dst_rect, ControlRect::new(16.0, 16.0, 88.0, 28.0));
        }

        // Direct ui_layout integration
        let root_id = NodeId::new(1, 1).unwrap();
        let child_id = NodeId::new(2, 1).unwrap();
        let mut margin = ControlLayoutNode::new(
            root_id,
            ContainerKind::MarginContainer { margins: [0.0; 4] },
        )
        .with_preset(AnchorPreset::FullRect);
        margin.add_child(ControlLayoutNode::new(child_id, ContainerKind::Control));
        apply_themed_stylebox_to_layout(&mut margin, resolved_sb);

        let layout = solve_control_hierarchy(ControlRect::new(0.0, 0.0, 200.0, 100.0), &margin);
        // content_margin = (12, 6, 12, 6) -> child rect is (12, 6, 176, 88)
        assert_eq!(layout[&child_id], ControlRect::new(12.0, 6.0, 176.0, 88.0));
    }
}
