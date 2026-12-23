//! Dual-Engine Godot 4 TypeScript Runtime Bindings (`MPL-2.0`, pure safe Rust).
//!
//! Exposes typed pure-Rust engine subsystems and dynamic [`IrValue`] host dispatch
//! tables for [`crate::ts_eval::QuickJsComponentRunner`], bridging idiomatic Godot 4
//! TypeScript/JavaScript APIs to Foreplay's canonical `foreplay-ir` data model:
//! - `Tween` (`Mirrors Tween / PropertyTweener (scene/animation/tween.cpp)`)
//! - `Curve3D` (`Mirrors Curve3D (scene/resources/curve.cpp)`)
//! - `FastNoiseLite` (`Mirrors FastNoiseLite (thirdparty/misc/FastNoiseLite.h)`)
//! - `PhysicsDirectSpaceState3D` & `CharacterBody3D`
//!   (`Mirrors PhysicsDirectSpaceState3D / CharacterBody3D`)
//! - `NavigationAgent3D` (`Mirrors NavigationAgent3D (scene/3d/navigation_agent_3d.cpp)`)
//! - `ResourceLoader` (`Mirrors ResourceLoader (core/io/resource_loader.cpp)`)
//! - `AudioServer` (`Mirrors AudioServer (servers/audio_server.cpp)`)
//! - `@rpc` & `MultiplayerSynchronizer`
//!   (`Mirrors SceneMultiplayer / MultiplayerSynchronizer (modules/multiplayer/)`)

use foreplay_ir::IrValue;
use foreplay_ir::curves_noise::{
    Curve3D as IrCurve3D, EasingDirection, EasingTransition, FastNoiseLite as IrFastNoiseLite,
    FractalType as IrFractalType, NoiseType as IrNoiseType, evaluate_easing,
};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};

/// Zero-allocation ASCII case-insensitive match helper for enum `from_name` parsers.
fn match_ci(input: &str, candidates: &[&str]) -> bool {
    let trimmed = input.trim();
    candidates.iter().any(|c| trimmed.eq_ignore_ascii_case(c))
}

/// Internal map key identifying the engine handle kind inside an [`IrValue::Map`].
pub const HANDLE_KIND_KEY: &str = "__foreplay_handle_kind";
/// Internal map key identifying the numeric engine handle ID inside an [`IrValue::Map`].
pub const HANDLE_ID_KEY: &str = "__foreplay_handle_id";

/// Broadcast peer target constant (`Mirrors MultiplayerPeer::TARGET_PEER_BROADCAST`).
pub const TARGET_PEER_BROADCAST: i64 = 0;
/// Canonical server peer ID (`Mirrors MultiplayerPeer::TARGET_PEER_SERVER`).
pub const SERVER_PEER_ID: i64 = 1;

/// Live TypeScript host object handle kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum TsHandleKind {
    Tween,
    Curve3D,
    FastNoiseLite,
    PhysicsDirectSpaceState3D,
    CharacterBody3D,
    NavigationAgent3D,
    MultiplayerSynchronizer,
}

impl TsHandleKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tween => "Tween",
            Self::Curve3D => "Curve3D",
            Self::FastNoiseLite => "FastNoiseLite",
            Self::PhysicsDirectSpaceState3D => "PhysicsDirectSpaceState3D",
            Self::CharacterBody3D => "CharacterBody3D",
            Self::NavigationAgent3D => "NavigationAgent3D",
            Self::MultiplayerSynchronizer => "MultiplayerSynchronizer",
        }
    }

    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "Tween" => Some(Self::Tween),
            "Curve3D" => Some(Self::Curve3D),
            "FastNoiseLite" => Some(Self::FastNoiseLite),
            "PhysicsDirectSpaceState3D" => Some(Self::PhysicsDirectSpaceState3D),
            "CharacterBody3D" => Some(Self::CharacterBody3D),
            "NavigationAgent3D" => Some(Self::NavigationAgent3D),
            "MultiplayerSynchronizer" => Some(Self::MultiplayerSynchronizer),
            _ => None,
        }
    }
}

/// Encodes an engine object handle into a serializable [`IrValue::Map`].
#[must_use]
pub fn make_handle_value(kind: TsHandleKind, id: u64) -> IrValue {
    IrValue::Map(BTreeMap::from([
        (
            HANDLE_KIND_KEY.to_owned(),
            IrValue::String(kind.as_str().to_owned()),
        ),
        (HANDLE_ID_KEY.to_owned(), IrValue::I64(id as i64)),
    ]))
}

/// Extracts `(TsHandleKind, u64)` if `value` is a typed engine object handle.
#[must_use]
pub fn parse_handle_value(value: &IrValue) -> Option<(TsHandleKind, u64)> {
    let IrValue::Map(map) = value else {
        return None;
    };
    let IrValue::String(kind_str) = map.get(HANDLE_KIND_KEY)? else {
        return None;
    };
    let IrValue::I64(id) = map.get(HANDLE_ID_KEY)? else {
        return None;
    };
    if *id < 0 {
        return None;
    }
    Some((TsHandleKind::from_name(kind_str)?, *id as u64))
}

// ============================================================================
// 1. Tween Engine (`Mirrors Tween / PropertyTweener (scene/animation/tween.cpp)`)
// ============================================================================

/// Transition curve type mirroring Godot 4's `Tween::TransitionType`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum TsTransitionType {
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

impl TsTransitionType {
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        const TABLE: &[(&[&str], TsTransitionType)] = &[
            (&["linear", "trans_linear"], TsTransitionType::Linear),
            (&["sine", "trans_sine"], TsTransitionType::Sine),
            (&["quint", "trans_quint"], TsTransitionType::Quint),
            (&["quart", "trans_quart"], TsTransitionType::Quart),
            (&["quad", "trans_quad"], TsTransitionType::Quad),
            (&["expo", "trans_expo"], TsTransitionType::Expo),
            (&["elastic", "trans_elastic"], TsTransitionType::Elastic),
            (&["cubic", "trans_cubic"], TsTransitionType::Cubic),
            (&["circ", "trans_circ"], TsTransitionType::Circ),
            (&["bounce", "trans_bounce"], TsTransitionType::Bounce),
            (&["back", "trans_back"], TsTransitionType::Back),
            (&["spring", "trans_spring"], TsTransitionType::Spring),
        ];
        TABLE
            .iter()
            .find(|(names, _)| match_ci(name, names))
            .map(|(_, v)| *v)
    }

    const fn to_ir(self) -> EasingTransition {
        match self {
            Self::Linear => EasingTransition::Linear,
            Self::Sine => EasingTransition::Sine,
            Self::Quint => EasingTransition::Quint,
            Self::Quart => EasingTransition::Quart,
            Self::Quad => EasingTransition::Quad,
            Self::Expo => EasingTransition::Expo,
            Self::Elastic => EasingTransition::Elastic,
            Self::Cubic => EasingTransition::Cubic,
            Self::Circ => EasingTransition::Circ,
            Self::Bounce => EasingTransition::Bounce,
            Self::Back => EasingTransition::Back,
            Self::Spring => EasingTransition::Spring,
        }
    }
}

/// Ease direction mirroring Godot 4's `Tween::EaseType`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum TsEaseType {
    In,
    Out,
    #[default]
    InOut,
    OutIn,
}

impl TsEaseType {
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        if match_ci(name, &["in", "ease_in"]) {
            Some(Self::In)
        } else if match_ci(name, &["out", "ease_out"]) {
            Some(Self::Out)
        } else if match_ci(name, &["in_out", "inout", "ease_in_out"]) {
            Some(Self::InOut)
        } else if match_ci(name, &["out_in", "outin", "ease_out_in"]) {
            Some(Self::OutIn)
        } else {
            None
        }
    }

    const fn to_ir(self) -> EasingDirection {
        match self {
            Self::In => EasingDirection::In,
            Self::Out => EasingDirection::Out,
            Self::InOut => EasingDirection::InOut,
            Self::OutIn => EasingDirection::OutIn,
        }
    }
}

/// Evaluates Godot 4's transition + ease curve for normalized `t` in `[0.0, 1.0]`.
///
/// Delegates directly to [`foreplay_ir::curves_noise::evaluate_easing`].
#[must_use]
pub fn evaluate_ts_ease(trans: TsTransitionType, ease: TsEaseType, t: f64) -> f64 {
    evaluate_easing(trans.to_ir(), ease.to_ir(), t)
}

fn lerp_ir_value(from: &IrValue, to: &IrValue, weight: f64) -> IrValue {
    match (from, to) {
        (IrValue::F64(a), IrValue::F64(b)) => IrValue::F64(a + (b - a) * weight),
        (IrValue::I64(a), IrValue::F64(b)) => {
            let af = *a as f64;
            IrValue::F64(af + (b - af) * weight)
        }
        (IrValue::F64(a), IrValue::I64(b)) => IrValue::F64(a + (*b as f64 - a) * weight),
        (IrValue::I64(a), IrValue::I64(b)) => {
            let af = *a as f64;
            IrValue::I64((af + (*b as f64 - af) * weight).round() as i64)
        }
        (IrValue::Vec2(a), IrValue::Vec2(b)) => {
            let w = weight as f32;
            IrValue::Vec2([a[0] + (b[0] - a[0]) * w, a[1] + (b[1] - a[1]) * w])
        }
        (IrValue::Vec3(a), IrValue::Vec3(b)) => {
            let w = weight as f32;
            IrValue::Vec3([
                a[0] + (b[0] - a[0]) * w,
                a[1] + (b[1] - a[1]) * w,
                a[2] + (b[2] - a[2]) * w,
            ])
        }
        (IrValue::Color(a), IrValue::Color(b)) => {
            let w = weight as f32;
            IrValue::Color([
                a[0] + (b[0] - a[0]) * w,
                a[1] + (b[1] - a[1]) * w,
                a[2] + (b[2] - a[2]) * w,
                a[3] + (b[3] - a[3]) * w,
            ])
        }
        _ => {
            if weight >= 1.0 {
                to.clone()
            } else {
                from.clone()
            }
        }
    }
}

/// A single sequential or parallel step inside a [`TsTween`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum TsTweenerStep {
    Property {
        property: String,
        from: Option<IrValue>,
        to: IrValue,
        duration: f64,
        elapsed: f64,
        trans: TsTransitionType,
        ease: TsEaseType,
        parallel: bool,
    },
    Interval {
        duration: f64,
        elapsed: f64,
        parallel: bool,
    },
    Callback {
        method: String,
        fired: bool,
        parallel: bool,
    },
}

impl TsTweenerStep {
    fn is_parallel(&self) -> bool {
        match self {
            Self::Property { parallel, .. }
            | Self::Interval { parallel, .. }
            | Self::Callback { parallel, .. } => *parallel,
        }
    }

    fn is_done(&self) -> bool {
        match self {
            Self::Property {
                duration, elapsed, ..
            }
            | Self::Interval {
                duration, elapsed, ..
            } => *duration <= 0.0 || *elapsed >= *duration,
            Self::Callback { fired, .. } => *fired,
        }
    }

    fn reset(&mut self) {
        match self {
            Self::Property { from, elapsed, .. } => {
                *from = None;
                *elapsed = 0.0;
            }
            Self::Interval { elapsed, .. } => *elapsed = 0.0,
            Self::Callback { fired, .. } => *fired = false,
        }
    }
}

/// Deterministic TypeScript-bound `Tween` animation runner.
///
/// `Mirrors Tween (scene/animation/tween.cpp)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TsTween {
    pub id: u64,
    pub steps: Vec<TsTweenerStep>,
    pub active_group_start: usize,
    pub default_trans: TsTransitionType,
    pub default_ease: TsEaseType,
    pub default_parallel: bool,
    pub next_parallel_override: Option<bool>,
    pub loops_remaining: Option<u32>,
    pub infinite_loops: bool,
    pub running: bool,
    pub killed: bool,
    pub fired_callbacks: Vec<String>,
}

impl TsTween {
    #[must_use]
    pub fn new(id: u64) -> Self {
        Self {
            id,
            steps: Vec::new(),
            active_group_start: 0,
            default_trans: TsTransitionType::Linear,
            default_ease: TsEaseType::InOut,
            default_parallel: false,
            next_parallel_override: None,
            loops_remaining: Some(1),
            infinite_loops: false,
            running: true,
            killed: false,
            fired_callbacks: Vec::new(),
        }
    }

    fn consume_parallel_flag(&mut self) -> bool {
        let flag = self
            .next_parallel_override
            .take()
            .unwrap_or(self.default_parallel);
        if self.steps.is_empty() { false } else { flag }
    }

    pub fn tween_property(&mut self, property: impl Into<String>, to: IrValue, duration: f64) {
        let parallel = self.consume_parallel_flag();
        self.steps.push(TsTweenerStep::Property {
            property: property.into(),
            from: None,
            to,
            duration: duration.max(0.0),
            elapsed: 0.0,
            trans: self.default_trans,
            ease: self.default_ease,
            parallel,
        });
    }

    pub fn tween_interval(&mut self, duration: f64) {
        let parallel = self.consume_parallel_flag();
        self.steps.push(TsTweenerStep::Interval {
            duration: duration.max(0.0),
            elapsed: 0.0,
            parallel,
        });
    }

    pub fn tween_callback(&mut self, method: impl Into<String>) {
        let parallel = self.consume_parallel_flag();
        self.steps.push(TsTweenerStep::Callback {
            method: method.into(),
            fired: false,
            parallel,
        });
    }

    pub fn set_trans(&mut self, trans: TsTransitionType) {
        self.default_trans = trans;
        if let Some(TsTweenerStep::Property { trans: step_t, .. }) = self.steps.last_mut() {
            *step_t = trans;
        }
    }

    pub fn set_ease(&mut self, ease: TsEaseType) {
        self.default_ease = ease;
        if let Some(TsTweenerStep::Property { ease: step_e, .. }) = self.steps.last_mut() {
            *step_e = ease;
        }
    }

    pub fn set_parallel(&mut self, parallel: bool) {
        self.default_parallel = parallel;
    }

    pub fn parallel(&mut self) {
        self.next_parallel_override = Some(true);
    }

    pub fn chain(&mut self) {
        self.next_parallel_override = Some(false);
    }

    pub fn set_loops(&mut self, loops: i64) {
        if loops <= 0 {
            self.infinite_loops = true;
            self.loops_remaining = None;
        } else {
            self.infinite_loops = false;
            self.loops_remaining = Some(loops as u32);
        }
    }

    pub fn kill(&mut self) {
        self.running = false;
        self.killed = true;
    }

    #[must_use]
    pub const fn is_running(&self) -> bool {
        self.running && !self.killed
    }

    /// Advances this tween by `dt` seconds, mutating `target_props` and returning newly fired
    /// callback method names.
    pub fn step(&mut self, dt: f64, target_props: &mut BTreeMap<String, IrValue>) -> Vec<String> {
        let mut callbacks = Vec::new();
        if !self.is_running() || dt < 0.0 || self.steps.is_empty() {
            return callbacks;
        }

        let mut remaining_dt = dt;
        for _guard in 0..64 {
            if self.active_group_start >= self.steps.len() {
                if self.infinite_loops {
                    self.reset_all_steps();
                } else if let Some(left) = self.loops_remaining {
                    if left > 1 {
                        self.loops_remaining = Some(left - 1);
                        self.reset_all_steps();
                    } else {
                        self.running = false;
                        break;
                    }
                } else {
                    self.running = false;
                    break;
                }
            }

            // Determine parallel group bounds: [active_group_start .. group_end)
            let start = self.active_group_start;
            let mut end = start + 1;
            while end < self.steps.len() && self.steps[end].is_parallel() {
                end += 1;
            }

            let mut max_overshoot = remaining_dt;
            let mut group_done = true;

            for step in &mut self.steps[start..end] {
                match step {
                    TsTweenerStep::Property {
                        property,
                        from,
                        to,
                        duration,
                        elapsed,
                        trans,
                        ease,
                        ..
                    } => {
                        if from.is_none() {
                            let initial = target_props.get(property).cloned().unwrap_or(match to {
                                IrValue::Vec2(_) => IrValue::Vec2([0.0, 0.0]),
                                IrValue::Vec3(_) => IrValue::Vec3([0.0, 0.0, 0.0]),
                                IrValue::Color(_) => IrValue::Color([0.0, 0.0, 0.0, 1.0]),
                                IrValue::I64(_) => IrValue::I64(0),
                                _ => IrValue::F64(0.0),
                            });
                            *from = Some(initial);
                        }
                        if *duration <= 0.0 {
                            *elapsed = 0.0;
                            target_props.insert(property.clone(), to.clone());
                        } else {
                            let before = *elapsed;
                            *elapsed = (*elapsed + remaining_dt).min(*duration);
                            let consumed = *elapsed - before;
                            let overshoot = (remaining_dt - consumed).max(0.0);
                            max_overshoot = max_overshoot.min(overshoot);
                            let t = (*elapsed / *duration).clamp(0.0, 1.0);
                            let w = evaluate_ts_ease(*trans, *ease, t);
                            let interp = lerp_ir_value(from.as_ref().expect("set above"), to, w);
                            target_props.insert(property.clone(), interp);
                        }
                        if !step.is_done() {
                            group_done = false;
                        }
                    }
                    TsTweenerStep::Interval {
                        duration, elapsed, ..
                    } => {
                        if *duration > 0.0 {
                            let before = *elapsed;
                            *elapsed = (*elapsed + remaining_dt).min(*duration);
                            let consumed = *elapsed - before;
                            max_overshoot = max_overshoot.min((remaining_dt - consumed).max(0.0));
                        }
                        if !step.is_done() {
                            group_done = false;
                        }
                    }
                    TsTweenerStep::Callback { method, fired, .. } => {
                        if !*fired {
                            *fired = true;
                            self.fired_callbacks.push(method.clone());
                            callbacks.push(method.clone());
                        }
                    }
                }
            }

            if group_done {
                self.active_group_start = end;
                remaining_dt = max_overshoot;
                if self.active_group_start >= self.steps.len()
                    && !self.infinite_loops
                    && self.loops_remaining.unwrap_or(1) <= 1
                {
                    self.running = false;
                    break;
                }
                let next_is_instant =
                    self.steps
                        .get(self.active_group_start)
                        .is_some_and(|s| match s {
                            TsTweenerStep::Callback { .. } => true,
                            TsTweenerStep::Property { duration, .. }
                            | TsTweenerStep::Interval { duration, .. } => *duration <= 0.0,
                        });
                if remaining_dt <= 1e-12 && !next_is_instant {
                    break;
                }
            } else {
                break;
            }
        }

        callbacks
    }

    fn reset_all_steps(&mut self) {
        self.active_group_start = 0;
        for step in &mut self.steps {
            step.reset();
        }
    }
}

// ============================================================================
// 2. Curve3D (`Mirrors Curve3D (scene/resources/curve.cpp)`)
// ============================================================================

/// Control point of a cubic Bezier [`TsCurve3D`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TsCurvePoint3D {
    pub position: [f32; 3],
    pub in_handle: [f32; 3],
    pub out_handle: [f32; 3],
    pub tilt: f32,
}

/// Sampled point + orthonormal Bishop parallel-transport frame on a [`TsCurve3D`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TsCurve3DSample {
    pub position: [f32; 3],
    pub forward: [f32; 3],
    pub up: [f32; 3],
    pub right: [f32; 3],
}

/// Arc-length baked 3D cubic Bezier spline delegating to [`foreplay_ir::curves_noise::Curve3D`].
///
/// `Mirrors Curve3D (scene/resources/curve.cpp)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TsCurve3D {
    pub id: u64,
    pub points: Vec<TsCurvePoint3D>,
    pub bake_interval: f32,
    inner: IrCurve3D,
    dirty: bool,
}

impl TsCurve3D {
    #[must_use]
    pub fn new(id: u64) -> Self {
        Self {
            id,
            points: Vec::new(),
            bake_interval: 0.2,
            inner: IrCurve3D::new(),
            dirty: false,
        }
    }

    pub fn add_point(
        &mut self,
        position: [f32; 3],
        in_handle: [f32; 3],
        out_handle: [f32; 3],
        index: Option<usize>,
    ) {
        let pt = TsCurvePoint3D {
            position,
            in_handle,
            out_handle,
            tilt: 0.0,
        };
        if let Some(idx) = index {
            let clamped = idx.min(self.points.len());
            self.points.insert(clamped, pt);
            self.inner
                .insert_point(clamped, position, in_handle, out_handle, 0.0);
        } else {
            self.points.push(pt);
            self.inner.add_point(position, in_handle, out_handle, 0.0);
        }
    }

    pub fn set_point_position(&mut self, index: usize, position: [f32; 3]) -> bool {
        if let Some(pt) = self.points.get_mut(index) {
            pt.position = position;
            if !self.inner.set_point_position(index, position) {
                self.dirty = true;
            }
            true
        } else {
            false
        }
    }

    #[must_use]
    pub fn get_point_position(&self, index: usize) -> Option<[f32; 3]> {
        self.points.get(index).map(|p| p.position)
    }

    pub fn remove_point(&mut self, index: usize) -> bool {
        if index < self.points.len() {
            self.points.remove(index);
            if self.inner.remove_point(index).is_none() {
                self.dirty = true;
            }
            true
        } else {
            false
        }
    }

    pub fn clear_points(&mut self) {
        self.points.clear();
        self.inner.clear_points();
        self.dirty = false;
    }

    #[must_use]
    pub fn point_count(&self) -> usize {
        self.points.len()
    }

    pub fn set_bake_interval(&mut self, interval: f32) {
        self.bake_interval = interval.max(0.01);
        self.inner.set_bake_interval(self.bake_interval);
    }

    /// Re-syncs `inner` if public `points` or `bake_interval` fields were mutated directly.
    fn sync_inner(&mut self) {
        let interval = self.bake_interval.max(0.01);
        if (self.inner.bake_interval - interval).abs() > 1e-6 {
            self.inner.set_bake_interval(interval);
        }
        if !self.dirty && self.inner.point_count() == self.points.len() {
            return;
        }
        self.inner.clear_points();
        self.inner.set_bake_interval(interval);
        for pt in &self.points {
            self.inner
                .add_point(pt.position, pt.in_handle, pt.out_handle, pt.tilt);
        }
        self.dirty = false;
    }

    /// Evaluates the cubic Bezier segment `index -> index + 1` at `t` in `[0, 1]`.
    #[must_use]
    pub fn sample(&self, index: usize, t: f32) -> [f32; 3] {
        if !self.dirty && self.inner.point_count() == self.points.len() {
            return self.inner.sample(index, t);
        }
        let mut tmp = IrCurve3D::new();
        for pt in &self.points {
            tmp.add_point(pt.position, pt.in_handle, pt.out_handle, pt.tilt);
        }
        tmp.sample(index, t)
    }

    /// Total arc length of the baked 3D spline.
    pub fn get_baked_length(&mut self) -> f32 {
        self.sync_inner();
        self.inner.get_baked_length()
    }

    /// Samples the curve at arc-length `offset` (`cubic` selects Catmull-Rom smoothing).
    pub fn sample_baked(&mut self, offset: f32, cubic: bool) -> [f32; 3] {
        self.sync_inner();
        self.inner.sample_baked(offset, cubic)
    }

    /// Samples both position and orthonormal Bishop forward/up/right basis at arc-length `offset`.
    pub fn sample_baked_with_rotation(&mut self, offset: f32, cubic: bool) -> TsCurve3DSample {
        self.sync_inner();
        let s = self.inner.sample_baked_with_rotation(offset, cubic, true);
        TsCurve3DSample {
            position: s.position,
            forward: s.forward,
            up: s.up,
            right: s.right,
        }
    }

    /// Finds the arc-length offset on the baked spline closest to `to_point`.
    pub fn get_closest_offset(&mut self, to_point: [f32; 3]) -> f32 {
        self.sync_inner();
        self.inner.get_closest_offset(to_point)
    }

    /// Returns the point on the baked spline closest to `to_point`.
    pub fn get_closest_point(&mut self, to_point: [f32; 3]) -> [f32; 3] {
        self.sync_inner();
        self.inner.get_closest_point(to_point)
    }

    /// Returns a cloned list of all baked polyline vertices.
    pub fn get_baked_points(&mut self) -> Vec<[f32; 3]> {
        self.sync_inner();
        self.inner.get_baked_points().to_vec()
    }
}

// ============================================================================
// 3. FastNoiseLite (`Mirrors FastNoiseLite (thirdparty/misc/FastNoiseLite.h)`)
// ============================================================================

/// Noise algorithm selection mirroring Godot 4's `FastNoiseLite::NoiseType`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum TsNoiseType {
    #[default]
    Simplex,
    Perlin,
    Cellular,
    Value,
}

impl TsNoiseType {
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        if match_ci(
            name,
            &["simplex", "opensimplex2", "opensimplex2s", "type_simplex"],
        ) {
            Some(Self::Simplex)
        } else if match_ci(name, &["perlin", "type_perlin"]) {
            Some(Self::Perlin)
        } else if match_ci(name, &["cellular", "worley", "type_cellular"]) {
            Some(Self::Cellular)
        } else if match_ci(name, &["value", "value_cubic", "type_value"]) {
            Some(Self::Value)
        } else {
            None
        }
    }

    const fn to_ir(self) -> IrNoiseType {
        match self {
            Self::Simplex => IrNoiseType::OpenSimplex2,
            Self::Perlin => IrNoiseType::Perlin,
            Self::Cellular => IrNoiseType::Cellular,
            Self::Value => IrNoiseType::Value,
        }
    }
}

/// Fractal stacking mode mirroring Godot 4's `FastNoiseLite::FractalType`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum TsFractalType {
    None,
    #[default]
    Fbm,
    Ridged,
    PingPong,
}

impl TsFractalType {
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        if match_ci(name, &["none", "fractal_none"]) {
            Some(Self::None)
        } else if match_ci(name, &["fbm", "fractal_fbm"]) {
            Some(Self::Fbm)
        } else if match_ci(name, &["ridged", "fractal_ridged"]) {
            Some(Self::Ridged)
        } else if match_ci(name, &["ping_pong", "pingpong", "fractal_ping_pong"]) {
            Some(Self::PingPong)
        } else {
            None
        }
    }

    const fn to_ir(self) -> IrFractalType {
        match self {
            Self::None => IrFractalType::None,
            Self::Fbm => IrFractalType::Fbm,
            Self::Ridged => IrFractalType::Ridged,
            Self::PingPong => IrFractalType::PingPong,
        }
    }
}

/// Deterministic pure-Rust 2D/3D procedural noise generator delegating to
/// [`foreplay_ir::curves_noise::FastNoiseLite`].
///
/// `Mirrors FastNoiseLite (thirdparty/misc/FastNoiseLite.h)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TsFastNoiseLite {
    pub id: u64,
    pub seed: i32,
    pub frequency: f64,
    pub noise_type: TsNoiseType,
    pub fractal_type: TsFractalType,
    pub fractal_octaves: u32,
    pub fractal_lacunarity: f64,
    pub fractal_gain: f64,
}

impl TsFastNoiseLite {
    #[must_use]
    pub fn new(id: u64) -> Self {
        Self {
            id,
            seed: 0,
            frequency: 0.01,
            noise_type: TsNoiseType::Simplex,
            fractal_type: TsFractalType::Fbm,
            fractal_octaves: 5,
            fractal_lacunarity: 2.0,
            fractal_gain: 0.5,
        }
    }

    #[inline]
    fn to_ir(&self) -> IrFastNoiseLite {
        let mut ir = IrFastNoiseLite::new(self.seed);
        ir.frequency = self.frequency as f32;
        ir.noise_type = self.noise_type.to_ir();
        ir.fractal_type = self.fractal_type.to_ir();
        ir.fractal_octaves = self.fractal_octaves.max(1);
        ir.fractal_lacunarity = self.fractal_lacunarity as f32;
        ir.fractal_gain = self.fractal_gain as f32;
        ir
    }

    /// Evaluates deterministic 2D noise in `[-1.0, 1.0]`.
    #[must_use]
    pub fn get_noise_2d(&self, x: f64, y: f64) -> f64 {
        f64::from(self.to_ir().get_noise_2d(x as f32, y as f32))
    }

    /// Evaluates deterministic 3D noise in `[-1.0, 1.0]`.
    #[must_use]
    pub fn get_noise_3d(&self, x: f64, y: f64, z: f64) -> f64 {
        f64::from(self.to_ir().get_noise_3d(x as f32, y as f32, z as f32))
    }
}

// ============================================================================
// 4. PhysicsDirectSpaceState3D & CharacterBody3D
// ============================================================================

/// Static or kinematic collider shape in [`TsPhysicsWorld3D`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum TsColliderShape3D {
    Aabb { min: [f32; 3], max: [f32; 3] },
    Plane { normal: [f32; 3], d: f32 },
    Sphere { center: [f32; 3], radius: f32 },
}

/// World collider registered with [`TsPhysicsWorld3D`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TsCollider3D {
    pub id: u64,
    pub name: String,
    pub shape: TsColliderShape3D,
    pub collision_layer: u32,
    pub velocity: [f32; 3],
}

/// Analytical raycast result returned by `PhysicsDirectSpaceState3D.intersect_ray`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TsRayHit3D {
    pub collider_id: u64,
    pub collider_name: String,
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub distance: f32,
}

impl TsRayHit3D {
    #[must_use]
    pub fn to_ir_value(&self) -> IrValue {
        IrValue::Map(BTreeMap::from([
            (
                "collider_id".to_owned(),
                IrValue::I64(self.collider_id as i64),
            ),
            (
                "collider".to_owned(),
                IrValue::String(self.collider_name.clone()),
            ),
            ("position".to_owned(), IrValue::Vec3(self.position)),
            ("normal".to_owned(), IrValue::Vec3(self.normal)),
            (
                "distance".to_owned(),
                IrValue::F64(f64::from(self.distance)),
            ),
        ]))
    }
}

/// Slide contact produced by [`TsCharacterBody3D::move_and_slide`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TsSlideCollision3D {
    pub collider_id: u64,
    pub collider_name: String,
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub remainder: [f32; 3],
}

/// Pure-Rust 3D collision space backing `PhysicsDirectSpaceState3D` & `CharacterBody3D`.
///
/// `Mirrors PhysicsDirectSpaceState3D (servers/physics_server_3d.h)`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TsPhysicsWorld3D {
    next_collider_id: u64,
    pub colliders: Vec<TsCollider3D>,
}

impl TsPhysicsWorld3D {
    #[must_use]
    pub fn new() -> Self {
        Self {
            next_collider_id: 1,
            colliders: Vec::new(),
        }
    }

    fn add_collider(
        &mut self,
        name: impl Into<String>,
        shape: TsColliderShape3D,
        collision_layer: u32,
    ) -> u64 {
        let id = self.next_collider_id.max(1);
        self.next_collider_id = id + 1;
        self.colliders.push(TsCollider3D {
            id,
            name: name.into(),
            shape,
            collision_layer,
            velocity: [0.0, 0.0, 0.0],
        });
        id
    }

    pub fn add_aabb(
        &mut self,
        name: impl Into<String>,
        min: [f32; 3],
        max: [f32; 3],
        collision_layer: u32,
    ) -> u64 {
        self.add_collider(name, TsColliderShape3D::Aabb { min, max }, collision_layer)
    }

    pub fn add_plane(
        &mut self,
        name: impl Into<String>,
        normal: [f32; 3],
        d: f32,
        collision_layer: u32,
    ) -> u64 {
        self.add_collider(
            name,
            TsColliderShape3D::Plane {
                normal: v3_normalize_or(normal, [0.0, 1.0, 0.0]),
                d,
            },
            collision_layer,
        )
    }

    pub fn add_sphere(
        &mut self,
        name: impl Into<String>,
        center: [f32; 3],
        radius: f32,
        collision_layer: u32,
    ) -> u64 {
        self.add_collider(
            name,
            TsColliderShape3D::Sphere {
                center,
                radius: radius.max(1e-4),
            },
            collision_layer,
        )
    }

    pub fn set_collider_velocity(&mut self, collider_id: u64, velocity: [f32; 3]) -> bool {
        if let Some(c) = self.colliders.iter_mut().find(|c| c.id == collider_id) {
            c.velocity = velocity;
            true
        } else {
            false
        }
    }

    /// Performs an analytical segment raycast (`from -> to`) filtering by `collision_mask` and `exclude`.
    #[must_use]
    pub fn intersect_ray(
        &self,
        from: [f32; 3],
        to: [f32; 3],
        collision_mask: u32,
        exclude: &[u64],
    ) -> Option<TsRayHit3D> {
        let delta = v3_sub(to, from);
        let max_dist = v3_len(delta);
        if max_dist <= 1e-6 {
            return None;
        }
        let dir = v3_scale(delta, 1.0 / max_dist);
        let mut best: Option<TsRayHit3D> = None;

        for col in &self.colliders {
            if (col.collision_layer & collision_mask) == 0 || exclude.contains(&col.id) {
                continue;
            }
            let hit = match col.shape {
                TsColliderShape3D::Aabb { min, max } => ray_aabb(from, dir, max_dist, min, max),
                TsColliderShape3D::Plane { normal, d } => ray_plane(from, dir, max_dist, normal, d),
                TsColliderShape3D::Sphere { center, radius } => {
                    ray_sphere(from, dir, max_dist, center, radius)
                }
            };
            if let Some((dist, normal)) = hit
                && best.as_ref().is_none_or(|prev| dist < prev.distance)
            {
                best = Some(TsRayHit3D {
                    collider_id: col.id,
                    collider_name: col.name.clone(),
                    position: v3_add(from, v3_scale(dir, dist)),
                    normal,
                    distance: dist,
                });
            }
        }
        best
    }
}

fn ray_aabb(
    origin: [f32; 3],
    dir: [f32; 3],
    max_dist: f32,
    min: [f32; 3],
    max: [f32; 3],
) -> Option<(f32, [f32; 3])> {
    let mut tmin = 0.0f32;
    let mut tmax = max_dist;
    let mut hit_normal = [0.0f32; 3];

    for axis in 0..3 {
        if dir[axis].abs() < 1e-8 {
            if origin[axis] < min[axis] || origin[axis] > max[axis] {
                return None;
            }
        } else {
            let inv = 1.0 / dir[axis];
            let mut t1 = (min[axis] - origin[axis]) * inv;
            let mut t2 = (max[axis] - origin[axis]) * inv;
            let mut n = [0.0f32; 3];
            n[axis] = -1.0;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
                n[axis] = 1.0;
            }
            if t1 > tmin {
                tmin = t1;
                hit_normal = n;
            }
            tmax = tmax.min(t2);
            if tmin > tmax {
                return None;
            }
        }
    }
    if tmin >= 0.0 && tmin <= max_dist {
        if v3_len(hit_normal) < 0.5 {
            hit_normal = v3_normalize_or(v3_scale(dir, -1.0), [0.0, 1.0, 0.0]);
        }
        Some((tmin, hit_normal))
    } else {
        None
    }
}

fn ray_plane(
    origin: [f32; 3],
    dir: [f32; 3],
    max_dist: f32,
    normal: [f32; 3],
    d: f32,
) -> Option<(f32, [f32; 3])> {
    let denom = v3_dot(normal, dir);
    if denom.abs() < 1e-7 {
        return None;
    }
    let t = (d - v3_dot(normal, origin)) / denom;
    if t >= 0.0 && t <= max_dist {
        let out_n = if denom < 0.0 {
            normal
        } else {
            v3_scale(normal, -1.0)
        };
        Some((t, out_n))
    } else {
        None
    }
}

fn ray_sphere(
    origin: [f32; 3],
    dir: [f32; 3],
    max_dist: f32,
    center: [f32; 3],
    radius: f32,
) -> Option<(f32, [f32; 3])> {
    let oc = v3_sub(origin, center);
    let b = v3_dot(oc, dir);
    let c = v3_dot(oc, oc) - radius * radius;
    let disc = b * b - c;
    if disc < 0.0 {
        return None;
    }
    let sqrt_d = disc.sqrt();
    let mut t = -b - sqrt_d;
    if t < 0.0 {
        t = -b + sqrt_d;
    }
    if t >= 0.0 && t <= max_dist {
        let pos = v3_add(origin, v3_scale(dir, t));
        let normal = v3_normalize_or(v3_sub(pos, center), [0.0, 1.0, 0.0]);
        Some((t, normal))
    } else {
        None
    }
}

/// Deterministic TypeScript-bound `CharacterBody3D` controller with `move_and_slide()`.
///
/// `Mirrors CharacterBody3D (scene/3d/physics/character_body_3d.cpp)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TsCharacterBody3D {
    pub id: u64,
    pub position: [f32; 3],
    pub velocity: [f32; 3],
    pub up_direction: [f32; 3],
    pub half_extents: [f32; 3],
    pub floor_max_angle_rad: f32,
    pub floor_snap_length: f32,
    pub collision_mask: u32,
    pub max_slides: usize,
    pub on_floor: bool,
    pub on_wall: bool,
    pub on_ceiling: bool,
    pub floor_normal: [f32; 3],
    pub wall_normal: [f32; 3],
    pub platform_velocity: [f32; 3],
    pub slide_collisions: Vec<TsSlideCollision3D>,
}

impl TsCharacterBody3D {
    #[must_use]
    pub fn new(id: u64) -> Self {
        Self {
            id,
            position: [0.0, 0.0, 0.0],
            velocity: [0.0, 0.0, 0.0],
            up_direction: [0.0, 1.0, 0.0],
            half_extents: [0.4, 0.9, 0.4],
            floor_max_angle_rad: 45.0f32.to_radians(),
            floor_snap_length: 0.1,
            collision_mask: u32::MAX,
            max_slides: 4,
            on_floor: false,
            on_wall: false,
            on_ceiling: false,
            floor_normal: [0.0, 0.0, 0.0],
            wall_normal: [0.0, 0.0, 0.0],
            platform_velocity: [0.0, 0.0, 0.0],
            slide_collisions: Vec::new(),
        }
    }

    /// Executes Godot-style `move_and_slide(dt)` against `world`, updating position, velocity,
    /// floor/wall/ceiling flags, platform carry, and slide collision records.
    pub fn move_and_slide(&mut self, dt: f32, world: &TsPhysicsWorld3D) -> bool {
        self.slide_collisions.clear();
        let was_on_floor = self.on_floor;
        self.on_floor = false;
        self.on_wall = false;
        self.on_ceiling = false;
        self.floor_normal = [0.0, 0.0, 0.0];
        self.wall_normal = [0.0, 0.0, 0.0];

        let up = v3_normalize_or(self.up_direction, [0.0, 1.0, 0.0]);
        let cos_floor = self.floor_max_angle_rad.cos();

        // Carry platform displacement from previous grounded frame.
        if was_on_floor && v3_len(self.platform_velocity) > 1e-6 {
            self.position = v3_add(self.position, v3_scale(self.platform_velocity, dt));
        }
        self.platform_velocity = [0.0, 0.0, 0.0];

        let mut remaining_motion = v3_scale(self.velocity, dt);
        let mut collided_any = false;
        let total_dist = v3_len(remaining_motion);
        if total_dist > 1e-6 {
            let min_extent = self.half_extents[0]
                .min(self.half_extents[1])
                .min(self.half_extents[2])
                .max(0.1);
            let substeps = ((total_dist / (min_extent * 0.5)).ceil() as usize).clamp(1, 32);
            let mut step_motion = v3_scale(remaining_motion, 1.0 / substeps as f32);

            for _step in 0..substeps {
                if v3_len(step_motion) <= 1e-6 {
                    break;
                }
                self.position = v3_add(self.position, step_motion);
                remaining_motion = v3_sub(remaining_motion, step_motion);

                struct OverlapHit {
                    id: u64,
                    name: String,
                    normal: [f32; 3],
                    velocity: [f32; 3],
                    pen: f32,
                }

                for _slide in 0..self.max_slides.max(1) {
                    let mut hit_this_iter: Option<OverlapHit> = None;

                    for col in &world.colliders {
                        if (col.collision_layer & self.collision_mask) == 0 {
                            continue;
                        }
                        if let Some((normal, pen)) =
                            aabb_vs_collider_overlap(self.position, self.half_extents, col.shape)
                            && hit_this_iter.as_ref().is_none_or(|prev| pen > prev.pen)
                        {
                            hit_this_iter = Some(OverlapHit {
                                id: col.id,
                                name: col.name.clone(),
                                normal,
                                velocity: col.velocity,
                                pen,
                            });
                        }
                    }

                    let Some(OverlapHit {
                        id: col_id,
                        name: col_name,
                        normal,
                        velocity: col_vel,
                        pen,
                    }) = hit_this_iter
                    else {
                        break;
                    };
                    collided_any = true;
                    self.position = v3_add(self.position, v3_scale(normal, pen + 1e-4));

                    let dot_up = v3_dot(normal, up);
                    if dot_up >= cos_floor {
                        self.on_floor = true;
                        self.floor_normal = normal;
                        self.platform_velocity = col_vel;
                    } else if dot_up <= -cos_floor {
                        self.on_ceiling = true;
                    } else {
                        self.on_wall = true;
                        self.wall_normal = normal;
                    }

                    // Project velocity, per-substep motion, and remainder onto slide plane.
                    let vn = v3_dot(self.velocity, normal);
                    if vn < 0.0 {
                        self.velocity = v3_sub(self.velocity, v3_scale(normal, vn));
                    }
                    let sn = v3_dot(step_motion, normal);
                    if sn < 0.0 {
                        step_motion = v3_sub(step_motion, v3_scale(normal, sn));
                    }
                    let rn = v3_dot(remaining_motion, normal);
                    if rn < 0.0 {
                        remaining_motion = v3_sub(remaining_motion, v3_scale(normal, rn));
                    }

                    self.slide_collisions.push(TsSlideCollision3D {
                        collider_id: col_id,
                        collider_name: col_name,
                        position: v3_sub(self.position, v3_scale(normal, self.half_extents[1])),
                        normal,
                        remainder: remaining_motion,
                    });
                }
            }
        }

        // Floor snap when previously grounded and moving downward/horizontally.
        if was_on_floor
            && !self.on_floor
            && self.floor_snap_length > 0.0
            && v3_dot(self.velocity, up) <= 0.0
        {
            let feet = v3_sub(self.position, v3_scale(up, self.half_extents[1]));
            let snap_to = v3_sub(feet, v3_scale(up, self.floor_snap_length));
            if let Some(hit) = world.intersect_ray(feet, snap_to, self.collision_mask, &[])
                && v3_dot(hit.normal, up) >= cos_floor
            {
                self.position = v3_sub(self.position, v3_scale(up, hit.distance));
                self.on_floor = true;
                self.floor_normal = hit.normal;
            }
        }

        collided_any
    }
}

fn aabb_vs_collider_overlap(
    center: [f32; 3],
    half: [f32; 3],
    shape: TsColliderShape3D,
) -> Option<([f32; 3], f32)> {
    let bmin = v3_sub(center, half);
    let bmax = v3_add(center, half);
    match shape {
        TsColliderShape3D::Aabb { min, max } => {
            let mut min_overlap = f32::INFINITY;
            let mut best_normal = [0.0f32; 3];
            for axis in 0..3 {
                let ov1 = max[axis] - bmin[axis];
                let ov2 = bmax[axis] - min[axis];
                if ov1 <= 0.0 || ov2 <= 0.0 {
                    return None;
                }
                if ov1 < ov2 {
                    if ov1 < min_overlap {
                        min_overlap = ov1;
                        best_normal = [0.0, 0.0, 0.0];
                        best_normal[axis] = 1.0;
                    }
                } else if ov2 < min_overlap {
                    min_overlap = ov2;
                    best_normal = [0.0, 0.0, 0.0];
                    best_normal[axis] = -1.0;
                }
            }
            Some((best_normal, min_overlap))
        }
        TsColliderShape3D::Plane { normal, d } => {
            let n = v3_normalize_or(normal, [0.0, 1.0, 0.0]);
            let r = half[0] * n[0].abs() + half[1] * n[1].abs() + half[2] * n[2].abs();
            let dist = v3_dot(n, center) - d;
            if dist < r { Some((n, r - dist)) } else { None }
        }
        TsColliderShape3D::Sphere { center: sc, radius } => {
            let closest = [
                sc[0].clamp(bmin[0], bmax[0]),
                sc[1].clamp(bmin[1], bmax[1]),
                sc[2].clamp(bmin[2], bmax[2]),
            ];
            let delta = v3_sub(closest, sc);
            let dist = v3_len(delta);
            if dist < radius {
                let normal = if dist > 1e-6 {
                    v3_scale(delta, 1.0 / dist)
                } else {
                    v3_normalize_or(v3_sub(center, sc), [0.0, 1.0, 0.0])
                };
                Some((normal, radius - dist))
            } else {
                None
            }
        }
    }
}

// ============================================================================
// 5. NavigationAgent3D (`Mirrors NavigationAgent3D (scene/3d/navigation_agent_3d.cpp)`)
// ============================================================================

/// Obstacle volume registered in [`TsNavigationWorld3D`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TsNavObstacle3D {
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub layers: u32,
}

/// Obstacle-aware 2D-XZ grid A* navigation world backing [`TsNavigationAgent3D`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TsNavigationWorld3D {
    pub cell_size: f32,
    pub max_grid_steps: usize,
    pub obstacles: Vec<TsNavObstacle3D>,
}

impl Default for TsNavigationWorld3D {
    fn default() -> Self {
        Self {
            cell_size: 1.0,
            max_grid_steps: 2048,
            obstacles: Vec::new(),
        }
    }
}

impl TsNavigationWorld3D {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_obstacle(&mut self, min: [f32; 3], max: [f32; 3], layers: u32) {
        self.obstacles.push(TsNavObstacle3D { min, max, layers });
    }

    fn is_blocked_xz(&self, x: f32, z: f32, radius: f32, layers: u32) -> bool {
        self.obstacles.iter().any(|ob| {
            (ob.layers & layers) != 0
                && x >= ob.min[0] - radius
                && x <= ob.max[0] + radius
                && z >= ob.min[2] - radius
                && z <= ob.max[2] + radius
        })
    }

    fn segment_clear(&self, a: [f32; 3], b: [f32; 3], radius: f32, layers: u32) -> bool {
        let dx = b[0] - a[0];
        let dz = b[2] - a[2];
        let dist = (dx * dx + dz * dz).sqrt();
        let samples = ((dist / (self.cell_size * 0.25)).ceil() as usize).clamp(2, 128);
        for i in 0..=samples {
            let t = i as f32 / samples as f32;
            if self.is_blocked_xz(a[0] + dx * t, a[2] + dz * t, radius, layers) {
                return false;
            }
        }
        true
    }

    /// Computes a collision-free 3D waypoint path from `from` to `to` using XZ A* + string-pulling.
    #[must_use]
    pub fn compute_path(
        &self,
        from: [f32; 3],
        to: [f32; 3],
        radius: f32,
        layers: u32,
    ) -> Vec<[f32; 3]> {
        if self.segment_clear(from, to, radius, layers) {
            return vec![from, to];
        }

        let cs = self.cell_size.max(0.25);
        let to_cell = |p: [f32; 3]| -> (i32, i32) {
            ((p[0] / cs).round() as i32, (p[2] / cs).round() as i32)
        };
        let to_world =
            |(cx, cz): (i32, i32), y: f32| -> [f32; 3] { [cx as f32 * cs, y, cz as f32 * cs] };

        let start = to_cell(from);
        let goal = to_cell(to);

        #[derive(Copy, Clone, Eq, PartialEq)]
        struct Node {
            f: i32,
            g: i32,
            cell: (i32, i32),
        }
        impl Ord for Node {
            fn cmp(&self, other: &Self) -> Ordering {
                other
                    .f
                    .cmp(&self.f)
                    .then_with(|| other.g.cmp(&self.g))
                    .then_with(|| self.cell.cmp(&other.cell))
            }
        }
        impl PartialOrd for Node {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }

        let heuristic = |a: (i32, i32), b: (i32, i32)| -> i32 {
            let dx = (a.0 - b.0).abs();
            let dz = (a.1 - b.1).abs();
            10 * (dx + dz) - 6 * dx.min(dz)
        };

        let mut open = BinaryHeap::new();
        let mut g_score: BTreeMap<(i32, i32), i32> = BTreeMap::new();
        let mut came_from: BTreeMap<(i32, i32), (i32, i32)> = BTreeMap::new();
        let mut closed: BTreeSet<(i32, i32)> = BTreeSet::new();

        g_score.insert(start, 0);
        open.push(Node {
            f: heuristic(start, goal),
            g: 0,
            cell: start,
        });

        let dirs = [
            (1, 0, 10),
            (-1, 0, 10),
            (0, 1, 10),
            (0, -1, 10),
            (1, 1, 14),
            (1, -1, 14),
            (-1, 1, 14),
            (-1, -1, 14),
        ];

        let mut expansions = 0usize;
        let mut reached = false;
        while let Some(cur) = open.pop() {
            if cur.cell == goal {
                reached = true;
                break;
            }
            if !closed.insert(cur.cell) {
                continue;
            }
            expansions += 1;
            if expansions > self.max_grid_steps {
                break;
            }
            for (dx, dz, cost) in dirs {
                let next = (cur.cell.0 + dx, cur.cell.1 + dz);
                if closed.contains(&next) {
                    continue;
                }
                let wp = to_world(next, from[1]);
                if next != goal && self.is_blocked_xz(wp[0], wp[2], radius, layers) {
                    continue;
                }
                let tentative = cur.g + cost;
                if g_score.get(&next).is_none_or(|&prev| tentative < prev) {
                    came_from.insert(next, cur.cell);
                    g_score.insert(next, tentative);
                    open.push(Node {
                        f: tentative + heuristic(next, goal),
                        g: tentative,
                        cell: next,
                    });
                }
            }
        }

        if !reached {
            return Vec::new();
        }

        let mut cells = vec![goal];
        let mut cur = goal;
        while let Some(&prev) = came_from.get(&cur) {
            cells.push(prev);
            cur = prev;
        }
        cells.reverse();

        let total = (cells.len().saturating_sub(1)).max(1) as f32;
        let mut raw_path: Vec<[f32; 3]> = cells
            .iter()
            .enumerate()
            .map(|(i, &c)| {
                let t = i as f32 / total;
                let y = from[1] + (to[1] - from[1]) * t;
                if i == 0 {
                    from
                } else if i == cells.len() - 1 {
                    to
                } else {
                    to_world(c, y)
                }
            })
            .collect();

        // String-pull smoothing to remove staircase artifacts.
        if raw_path.len() <= 2 {
            return raw_path;
        }
        let mut smoothed = vec![raw_path[0]];
        let mut anchor = 0usize;
        while anchor + 1 < raw_path.len() {
            let mut farthest = anchor + 1;
            for probe in (anchor + 2)..raw_path.len() {
                if self.segment_clear(raw_path[anchor], raw_path[probe], radius, layers) {
                    farthest = probe;
                }
            }
            smoothed.push(raw_path[farthest]);
            anchor = farthest;
        }
        raw_path.clear();
        smoothed
    }
}

/// TypeScript-bound `NavigationAgent3D` with path computation and avoidance velocity.
///
/// `Mirrors NavigationAgent3D (scene/3d/navigation_agent_3d.cpp)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TsNavigationAgent3D {
    pub id: u64,
    pub current_position: [f32; 3],
    pub target_position: [f32; 3],
    pub path_desired_distance: f32,
    pub target_desired_distance: f32,
    pub max_speed: f32,
    pub radius: f32,
    pub avoidance_enabled: bool,
    pub navigation_layers: u32,
    pub path: Vec<[f32; 3]>,
    pub path_index: usize,
    pub desired_velocity: [f32; 3],
    pub safe_velocity: [f32; 3],
    pub target_reachable: bool,
}

impl TsNavigationAgent3D {
    #[must_use]
    pub fn new(id: u64) -> Self {
        Self {
            id,
            current_position: [0.0, 0.0, 0.0],
            target_position: [0.0, 0.0, 0.0],
            path_desired_distance: 0.5,
            target_desired_distance: 0.5,
            max_speed: 10.0,
            radius: 0.5,
            avoidance_enabled: true,
            navigation_layers: 1,
            path: Vec::new(),
            path_index: 0,
            desired_velocity: [0.0, 0.0, 0.0],
            safe_velocity: [0.0, 0.0, 0.0],
            target_reachable: true,
        }
    }

    pub fn set_target_position(&mut self, target: [f32; 3], world: &TsNavigationWorld3D) {
        self.target_position = target;
        self.recompute_path(world);
    }

    pub fn recompute_path(&mut self, world: &TsNavigationWorld3D) {
        self.path = world.compute_path(
            self.current_position,
            self.target_position,
            self.radius,
            self.navigation_layers,
        );
        self.target_reachable = !self.path.is_empty();
        self.path_index = usize::from(self.path.len() > 1);
    }

    pub fn get_next_path_position(&mut self) -> [f32; 3] {
        while self.path_index < self.path.len() {
            let wp = self.path[self.path_index];
            let dist = v3_len(v3_sub(wp, self.current_position));
            let is_last = self.path_index + 1 >= self.path.len();
            let threshold = if is_last {
                self.target_desired_distance
            } else {
                self.path_desired_distance
            };
            if dist <= threshold && !is_last {
                self.path_index += 1;
            } else {
                return wp;
            }
        }
        self.target_position
    }

    #[must_use]
    pub fn distance_to_target(&self) -> f32 {
        v3_len(v3_sub(self.target_position, self.current_position))
    }

    #[must_use]
    pub fn is_navigation_finished(&self) -> bool {
        self.distance_to_target() <= self.target_desired_distance
    }

    /// Computes avoidance-adjusted safe velocity repelling away from nearby peer agents.
    pub fn set_velocity_with_avoidance(
        &mut self,
        desired: [f32; 3],
        peers: &[([f32; 3], f32)],
    ) -> [f32; 3] {
        self.desired_velocity = desired;
        if !self.avoidance_enabled {
            self.safe_velocity = desired;
            return desired;
        }
        let mut adjusted = desired;
        for &(peer_pos, peer_radius) in peers {
            let diff = [
                self.current_position[0] - peer_pos[0],
                0.0,
                self.current_position[2] - peer_pos[2],
            ];
            let dist = v3_len(diff);
            let min_sep = self.radius + peer_radius + 0.5;
            if dist > 1e-4 && dist < min_sep {
                let push = (min_sep - dist) / min_sep * self.max_speed;
                adjusted = v3_add(adjusted, v3_scale(diff, push / dist));
            }
        }
        let speed = v3_len(adjusted);
        if speed > self.max_speed && speed > 1e-6 {
            adjusted = v3_scale(adjusted, self.max_speed / speed);
        }
        self.safe_velocity = adjusted;
        adjusted
    }
}

// ============================================================================
// 6. ResourceLoader (`Mirrors ResourceLoader (core/io/resource_loader.cpp)`)
// ============================================================================

/// Four-tier streaming priority matching `foreplay-assets::resource_loader::LoadPriority`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum TsLoadPriority {
    Background = 0,
    #[default]
    Normal = 1,
    High = 2,
    Critical = 3,
}

impl TsLoadPriority {
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        if match_ci(name, &["background", "low"]) {
            Some(Self::Background)
        } else if match_ci(name, &["normal", "default"]) {
            Some(Self::Normal)
        } else if match_ci(name, &["high"]) {
            Some(Self::High)
        } else if match_ci(name, &["critical", "immediate"]) {
            Some(Self::Critical)
        } else {
            None
        }
    }
}

/// Load status mirroring `ResourceLoader::ThreadLoadStatus`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum TsThreadLoadStatus {
    InvalidResource,
    InProgress,
    Failed,
    Loaded(f32),
}

impl TsThreadLoadStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InvalidResource => "invalid",
            Self::InProgress => "in_progress",
            Self::Failed => "failed",
            Self::Loaded(_) => "loaded",
        }
    }
}

/// Tracked resource entry inside [`TsResourceLoaderState`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TsResourceEntry {
    pub canonical_path: String,
    pub payload: IrValue,
    pub dependencies: Vec<String>,
    pub priority: TsLoadPriority,
    pub status: TsThreadLoadStatus,
    pub progress: f32,
    pub error: Option<String>,
}

/// Deterministic TypeScript-bound `ResourceLoader` host state.
///
/// `Mirrors ResourceLoader (core/io/resource_loader.cpp)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TsResourceLoaderState {
    pub virtual_resources: BTreeMap<String, (IrValue, Vec<String>)>,
    pub uid_to_path: BTreeMap<String, String>,
    pub entries: BTreeMap<String, TsResourceEntry>,
    /// When `true` (default), `load_threaded_request` completes immediately after cycle/DAG
    /// validation; when `false`, requests stay `InProgress` until `complete_pending()` runs.
    pub immediate_complete: bool,
}

impl Default for TsResourceLoaderState {
    fn default() -> Self {
        Self {
            virtual_resources: BTreeMap::new(),
            uid_to_path: BTreeMap::new(),
            entries: BTreeMap::new(),
            immediate_complete: true,
        }
    }
}

impl TsResourceLoaderState {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn normalize_path(&self, path_or_uid: &str) -> Result<String, String> {
        let trimmed = path_or_uid.trim();
        if let Some(mapped) = self.uid_to_path.get(trimmed) {
            return Ok(mapped.clone());
        }
        if trimmed.starts_with("uid://") {
            return Err(format!("unresolved resource UID `{trimmed}`"));
        }
        let body = trimmed.strip_prefix("res://").unwrap_or(trimmed);
        if body.is_empty() || body.contains("..") {
            return Err(format!("invalid resource path `{path_or_uid}`"));
        }
        let clean = body
            .replace('\\', "/")
            .split('/')
            .filter(|seg| !seg.is_empty() && *seg != ".")
            .collect::<Vec<_>>()
            .join("/");
        if clean.is_empty() {
            return Err(format!("invalid resource path `{path_or_uid}`"));
        }
        Ok(format!("res://{clean}"))
    }

    pub fn register_uid(&mut self, uid: impl Into<String>, path: &str) -> Result<(), String> {
        let canonical = self.normalize_path(path)?;
        self.uid_to_path.insert(uid.into(), canonical);
        Ok(())
    }

    pub fn register_virtual(
        &mut self,
        path: &str,
        payload: IrValue,
        dependencies: Vec<String>,
    ) -> Result<String, String> {
        let canonical = self.normalize_path(path)?;
        self.virtual_resources
            .insert(canonical.clone(), (payload, dependencies));
        Ok(canonical)
    }

    fn detect_cycle(&self, root: &str) -> Option<Vec<String>> {
        fn dfs<'a>(
            store: &'a BTreeMap<String, (IrValue, Vec<String>)>,
            node: &'a str,
            color: &mut BTreeMap<String, u8>,
            stack: &mut Vec<String>,
        ) -> Option<Vec<String>> {
            color.insert(node.to_owned(), 1);
            stack.push(node.to_owned());
            if let Some((_, deps)) = store.get(node) {
                for dep in deps {
                    match color.get(dep).copied().unwrap_or(0) {
                        0 => {
                            if let Some(cyc) = dfs(store, dep, color, stack) {
                                return Some(cyc);
                            }
                        }
                        1 => {
                            let start = stack.iter().position(|x| x == dep).unwrap_or(0);
                            let mut cyc = stack[start..].to_vec();
                            cyc.push(dep.clone());
                            return Some(cyc);
                        }
                        _ => {}
                    }
                }
            }
            stack.pop();
            color.insert(node.to_owned(), 2);
            None
        }

        let mut color = BTreeMap::new();
        let mut stack = Vec::new();
        dfs(&self.virtual_resources, root, &mut color, &mut stack)
    }

    fn record_failure(
        &mut self,
        canonical: &str,
        dependencies: Vec<String>,
        priority: TsLoadPriority,
        error: String,
    ) {
        self.entries.insert(
            canonical.to_owned(),
            TsResourceEntry {
                canonical_path: canonical.to_owned(),
                payload: IrValue::Nil,
                dependencies,
                priority,
                status: TsThreadLoadStatus::Failed,
                progress: 0.0,
                error: Some(error),
            },
        );
    }

    pub fn load_threaded_request(
        &mut self,
        path_or_uid: &str,
        priority: TsLoadPriority,
    ) -> Result<String, String> {
        let canonical = self.normalize_path(path_or_uid)?;
        if let Some(existing) = self.entries.get_mut(&canonical) {
            if priority > existing.priority {
                existing.priority = priority;
            }
            if matches!(
                existing.status,
                TsThreadLoadStatus::InProgress | TsThreadLoadStatus::Loaded(_)
            ) {
                return Ok(canonical);
            }
        }

        if let Some(cycle) = self.detect_cycle(&canonical) {
            self.record_failure(
                &canonical,
                Vec::new(),
                priority,
                format!("dependency cycle: {}", cycle.join(" -> ")),
            );
            return Ok(canonical);
        }

        let Some((payload, deps)) = self.virtual_resources.get(&canonical).cloned() else {
            self.record_failure(
                &canonical,
                Vec::new(),
                priority,
                format!("resource not found: {canonical}"),
            );
            return Ok(canonical);
        };

        // Recursively request dependencies at inherited priority.
        for dep in &deps {
            let _ = self.load_threaded_request(dep, priority)?;
            if self.load_threaded_get_status(dep) == TsThreadLoadStatus::Failed {
                let err_msg = format!("dependency `{dep}` failed");
                self.record_failure(&canonical, deps, priority, err_msg);
                return Ok(canonical);
            }
        }

        let (status, progress) = if self.immediate_complete {
            (TsThreadLoadStatus::Loaded(1.0), 1.0)
        } else {
            (TsThreadLoadStatus::InProgress, 0.5)
        };

        self.entries.insert(
            canonical.clone(),
            TsResourceEntry {
                canonical_path: canonical.clone(),
                payload,
                dependencies: deps,
                priority,
                status,
                progress,
                error: None,
            },
        );
        Ok(canonical)
    }

    /// Completes all `InProgress` resource requests (used when `immediate_complete == false`).
    pub fn complete_pending(&mut self) {
        for entry in self.entries.values_mut() {
            if entry.status == TsThreadLoadStatus::InProgress {
                entry.status = TsThreadLoadStatus::Loaded(1.0);
                entry.progress = 1.0;
            }
        }
    }

    #[must_use]
    pub fn load_threaded_get_status(&self, path_or_uid: &str) -> TsThreadLoadStatus {
        let Ok(canonical) = self.normalize_path(path_or_uid) else {
            return TsThreadLoadStatus::InvalidResource;
        };
        self.entries
            .get(&canonical)
            .map_or(TsThreadLoadStatus::InvalidResource, |e| e.status)
    }

    #[must_use]
    pub fn load_threaded_get_progress(&self, path_or_uid: &str) -> f32 {
        let Ok(canonical) = self.normalize_path(path_or_uid) else {
            return 0.0;
        };
        self.entries.get(&canonical).map_or(0.0, |e| e.progress)
    }

    pub fn load_threaded_get(&mut self, path_or_uid: &str) -> Result<IrValue, String> {
        let canonical = self.normalize_path(path_or_uid)?;
        let entry = self
            .entries
            .get_mut(&canonical)
            .ok_or_else(|| format!("resource `{canonical}` was not requested"))?;
        match entry.status {
            TsThreadLoadStatus::Loaded(_) => Ok(entry.payload.clone()),
            TsThreadLoadStatus::InProgress => {
                entry.status = TsThreadLoadStatus::Loaded(1.0);
                entry.progress = 1.0;
                Ok(entry.payload.clone())
            }
            TsThreadLoadStatus::Failed => Err(entry
                .error
                .clone()
                .unwrap_or_else(|| format!("resource `{canonical}` failed to load"))),
            TsThreadLoadStatus::InvalidResource => {
                Err(format!("resource `{canonical}` is invalid"))
            }
        }
    }

    #[must_use]
    pub fn exists(&self, path_or_uid: &str) -> bool {
        self.normalize_path(path_or_uid)
            .is_ok_and(|c| self.virtual_resources.contains_key(&c))
    }

    #[must_use]
    pub fn has_cached(&self, path_or_uid: &str) -> bool {
        matches!(
            self.load_threaded_get_status(path_or_uid),
            TsThreadLoadStatus::Loaded(_)
        )
    }
}

// ============================================================================
// 7. AudioServer (`Mirrors AudioServer (servers/audio_server.cpp)`)
// ============================================================================

/// Audio mixer bus entry inside [`TsAudioServerState`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TsAudioBus {
    pub name: String,
    pub volume_db: f32,
    pub mute: bool,
    pub solo: bool,
    pub send: String,
    pub effects: Vec<String>,
}

/// Recorded playback command triggered by a TypeScript script through `AudioServer`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TsAudioPlaybackEvent {
    pub voice_id: u64,
    pub stream_path: String,
    pub bus: String,
    pub volume_db: f32,
    pub pitch_scale: f32,
    pub position_3d: Option<[f32; 3]>,
}

/// Pure-Rust TypeScript-bound `AudioServer` bus & playback state.
///
/// `Mirrors AudioServer (servers/audio_server.cpp)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TsAudioServerState {
    pub buses: Vec<TsAudioBus>,
    pub playbacks: Vec<TsAudioPlaybackEvent>,
    next_voice_id: u64,
}

impl Default for TsAudioServerState {
    fn default() -> Self {
        Self {
            buses: vec![TsAudioBus {
                name: "Master".to_owned(),
                volume_db: 0.0,
                mute: false,
                solo: false,
                send: String::new(),
                effects: Vec::new(),
            }],
            playbacks: Vec::new(),
            next_voice_id: 1,
        }
    }
}

impl TsAudioServerState {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_bus(&mut self, name: impl Into<String>) -> usize {
        let name = name.into();
        if let Some(existing) = self.get_bus_index(&name) {
            return existing;
        }
        self.buses.push(TsAudioBus {
            name,
            volume_db: 0.0,
            mute: false,
            solo: false,
            send: "Master".to_owned(),
            effects: Vec::new(),
        });
        self.buses.len() - 1
    }

    #[must_use]
    pub fn get_bus_index(&self, name: &str) -> Option<usize> {
        self.buses.iter().position(|b| b.name == name)
    }

    fn resolve_bus_index(&self, bus: &IrValue) -> Option<usize> {
        match bus {
            IrValue::I64(i) if *i >= 0 => {
                (*i as usize).lt(&self.buses.len()).then_some(*i as usize)
            }
            IrValue::F64(f) if *f >= 0.0 => {
                let i = *f as usize;
                (i < self.buses.len()).then_some(i)
            }
            IrValue::String(name) => self.get_bus_index(name),
            _ => None,
        }
    }

    pub fn set_bus_volume_db(&mut self, idx: usize, db: f32) -> bool {
        self.buses.get_mut(idx).map(|b| b.volume_db = db).is_some()
    }

    #[must_use]
    pub fn get_bus_volume_db(&self, idx: usize) -> f32 {
        self.buses.get(idx).map_or(0.0, |b| b.volume_db)
    }

    pub fn set_bus_mute(&mut self, idx: usize, mute: bool) -> bool {
        self.buses.get_mut(idx).map(|b| b.mute = mute).is_some()
    }

    #[must_use]
    pub fn is_bus_muted(&self, idx: usize) -> bool {
        self.buses.get(idx).is_some_and(|b| b.mute)
    }

    pub fn set_bus_solo(&mut self, idx: usize, solo: bool) -> bool {
        self.buses.get_mut(idx).map(|b| b.solo = solo).is_some()
    }

    #[must_use]
    pub fn is_bus_solo(&self, idx: usize) -> bool {
        self.buses.get(idx).is_some_and(|b| b.solo)
    }

    pub fn add_bus_effect(&mut self, idx: usize, effect_class_name: impl Into<String>) -> bool {
        self.buses
            .get_mut(idx)
            .map(|b| b.effects.push(effect_class_name.into()))
            .is_some()
    }

    pub fn play_stream(
        &mut self,
        stream_path: impl Into<String>,
        bus: impl Into<String>,
        volume_db: f32,
        pitch_scale: f32,
        position_3d: Option<[f32; 3]>,
    ) -> u64 {
        let voice_id = self.next_voice_id.max(1);
        self.next_voice_id = voice_id + 1;
        self.playbacks.push(TsAudioPlaybackEvent {
            voice_id,
            stream_path: stream_path.into(),
            bus: bus.into(),
            volume_db,
            pitch_scale: pitch_scale.max(0.01),
            position_3d,
        });
        voice_id
    }

    /// Computes effective linear gain accounting for `mute`, `solo`, and dB attenuation.
    #[must_use]
    pub fn effective_bus_linear_gain(&self, idx: usize) -> f32 {
        let Some(bus) = self.buses.get(idx) else {
            return 0.0;
        };
        if bus.mute {
            return 0.0;
        }
        let any_solo = self.buses.iter().any(|b| b.solo);
        if any_solo && !bus.solo && idx != 0 {
            return 0.0;
        }
        10.0f32.powf(bus.volume_db / 20.0)
    }
}

// ============================================================================
// 8. @rpc & MultiplayerSynchronizer (`Mirrors modules/multiplayer/`)
// ============================================================================

/// RPC invocation authority mode mirroring Godot 4's `MultiplayerAPI::RPCMode`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum TsRpcMode {
    Disabled,
    #[default]
    Authority,
    AnyPeer,
}

impl TsRpcMode {
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        if match_ci(name, &["disabled"]) {
            Some(Self::Disabled)
        } else if match_ci(name, &["authority", "rpc_mode_authority"]) {
            Some(Self::Authority)
        } else if match_ci(name, &["any_peer", "anypeer", "rpc_mode_any_peer"]) {
            Some(Self::AnyPeer)
        } else {
            None
        }
    }
}

/// RPC transport reliability mirroring `MultiplayerPeer::TransferMode`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum TsRpcTransferMode {
    Unreliable,
    UnreliableOrdered,
    #[default]
    Reliable,
}

impl TsRpcTransferMode {
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        if match_ci(name, &["unreliable"]) {
            Some(Self::Unreliable)
        } else if match_ci(name, &["unreliable_ordered", "unreliableordered"]) {
            Some(Self::UnreliableOrdered)
        } else if match_ci(name, &["reliable"]) {
            Some(Self::Reliable)
        } else {
            None
        }
    }
}

/// Configuration attached to a `@rpc(...)`-decorated or `rpc_config(...)`-registered method.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TsRpcConfig {
    pub mode: TsRpcMode,
    pub transfer_mode: TsRpcTransferMode,
    pub call_local: bool,
    pub channel: u8,
}

/// Recorded outbound/local RPC packet produced by `rpc(...)` or `rpc_id(...)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TsRpcInvocation {
    pub sender_peer_id: i64,
    pub target_peer_id: i64,
    pub method: String,
    pub args: Vec<IrValue>,
    pub config: TsRpcConfig,
    pub executed_locally: bool,
}

/// Property replication cadence mirroring Godot 4's `SceneReplicationConfig::ReplicationMode`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum TsReplicationMode {
    Never,
    Always,
    #[default]
    OnChange,
}

impl TsReplicationMode {
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        if match_ci(name, &["never"]) {
            Some(Self::Never)
        } else if match_ci(name, &["always"]) {
            Some(Self::Always)
        } else if match_ci(name, &["on_change", "onchange"]) {
            Some(Self::OnChange)
        } else {
            None
        }
    }
}

/// Bitmask delta snapshot emitted by [`TsMultiplayerSynchronizer::capture_delta`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TsSyncPacket {
    pub sync_id: u64,
    pub tick: u64,
    pub changed_mask: u64,
    pub properties: BTreeMap<String, IrValue>,
    pub visible_peers: Vec<i64>,
}

/// Watch-property delta synchronizer mirroring `MultiplayerSynchronizer`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TsMultiplayerSynchronizer {
    pub id: u64,
    pub replication_interval: f64,
    pub delta_interval: f64,
    pub properties: Vec<(String, TsReplicationMode)>,
    pub last_sent: BTreeMap<String, IrValue>,
    pub peer_visibility: BTreeMap<i64, bool>,
    pub tick: u64,
}

impl TsMultiplayerSynchronizer {
    #[must_use]
    pub fn new(id: u64) -> Self {
        Self {
            id,
            replication_interval: 0.0,
            delta_interval: 0.0,
            properties: Vec::new(),
            last_sent: BTreeMap::new(),
            peer_visibility: BTreeMap::new(),
            tick: 0,
        }
    }

    pub fn add_property(&mut self, property: impl Into<String>, mode: TsReplicationMode) {
        let prop = property.into();
        if let Some((_, existing_mode)) = self.properties.iter_mut().find(|(p, _)| *p == prop) {
            *existing_mode = mode;
        } else if self.properties.len() < 64 {
            self.properties.push((prop, mode));
        }
    }

    pub fn set_visibility_for(&mut self, peer_id: i64, visible: bool) {
        self.peer_visibility.insert(peer_id, visible);
    }

    #[must_use]
    pub fn is_visible_for(&self, peer_id: i64) -> bool {
        self.peer_visibility.get(&peer_id).copied().unwrap_or(true)
    }

    /// Captures a bitmask delta packet against `source_props`, updating the baseline.
    pub fn capture_delta(&mut self, source_props: &BTreeMap<String, IrValue>) -> TsSyncPacket {
        self.tick += 1;
        let mut changed_mask = 0u64;
        let mut delta = BTreeMap::new();

        for (bit_idx, (prop, mode)) in self.properties.iter().enumerate() {
            if *mode == TsReplicationMode::Never {
                continue;
            }
            let Some(val) = source_props.get(prop) else {
                continue;
            };
            let should_send = match mode {
                TsReplicationMode::Always => true,
                TsReplicationMode::OnChange => self.last_sent.get(prop) != Some(val),
                TsReplicationMode::Never => false,
            };
            if should_send {
                changed_mask |= 1u64 << bit_idx;
                delta.insert(prop.clone(), val.clone());
                self.last_sent.insert(prop.clone(), val.clone());
            }
        }

        let visible_peers = self
            .peer_visibility
            .iter()
            .filter_map(|(&peer, &vis)| vis.then_some(peer))
            .collect();

        TsSyncPacket {
            sync_id: self.id,
            tick: self.tick,
            changed_mask,
            properties: delta,
            visible_peers,
        }
    }

    /// Applies an incoming delta map into `target_props`, returning how many properties updated.
    pub fn apply_delta(
        &self,
        incoming: &BTreeMap<String, IrValue>,
        target_props: &mut BTreeMap<String, IrValue>,
    ) -> usize {
        let mut applied = 0usize;
        for (prop, mode) in &self.properties {
            if *mode == TsReplicationMode::Never {
                continue;
            }
            if let Some(val) = incoming.get(prop) {
                target_props.insert(prop.clone(), val.clone());
                applied += 1;
            }
        }
        applied
    }
}

/// Host multiplayer state managing `@rpc` authority routing and `MultiplayerSynchronizer`s.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TsMultiplayerState {
    pub local_peer_id: i64,
    pub authority_peer_id: i64,
    pub rpc_configs: BTreeMap<String, TsRpcConfig>,
    pub rpc_outbox: Vec<TsRpcInvocation>,
    pub sync_packets: Vec<TsSyncPacket>,
}

impl Default for TsMultiplayerState {
    fn default() -> Self {
        Self {
            local_peer_id: SERVER_PEER_ID,
            authority_peer_id: SERVER_PEER_ID,
            rpc_configs: BTreeMap::new(),
            rpc_outbox: Vec::new(),
            sync_packets: Vec::new(),
        }
    }
}

impl TsMultiplayerState {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub const fn is_server(&self) -> bool {
        self.local_peer_id == SERVER_PEER_ID
    }

    pub fn register_rpc(&mut self, method: impl Into<String>, config: TsRpcConfig) {
        self.rpc_configs.insert(method.into(), config);
    }

    /// Validates peer authority and queues an RPC invocation, returning `Ok(executed_locally)`.
    pub fn dispatch_rpc(
        &mut self,
        target_peer_id: i64,
        method: &str,
        args: Vec<IrValue>,
    ) -> Result<bool, String> {
        let config = self
            .rpc_configs
            .get(method)
            .copied()
            .ok_or_else(|| format!("method `{method}` is not configured with @rpc"))?;

        match config.mode {
            TsRpcMode::Disabled => {
                return Err(format!("@rpc on `{method}` is disabled"));
            }
            TsRpcMode::Authority => {
                if self.local_peer_id != self.authority_peer_id {
                    return Err(format!(
                        "peer {} lacks authority (owner={}) to invoke @rpc `{method}`",
                        self.local_peer_id, self.authority_peer_id
                    ));
                }
            }
            TsRpcMode::AnyPeer => {}
        }

        let executed_locally = config.call_local
            && (target_peer_id == TARGET_PEER_BROADCAST || target_peer_id == self.local_peer_id);

        self.rpc_outbox.push(TsRpcInvocation {
            sender_peer_id: self.local_peer_id,
            target_peer_id,
            method: method.to_owned(),
            args,
            config,
            executed_locally,
        });
        Ok(executed_locally)
    }
}

/// Parses a TypeScript `@rpc(...)` decorator argument list into [`TsRpcConfig`].
///
/// Supports `@rpc`, `@rpc("any_peer", "call_local", "reliable", 2)`, and object syntax
/// `@rpc({ mode: "any_peer", transfer_mode: "unreliable_ordered", call_local: true, channel: 1 })`.
#[must_use]
pub fn parse_rpc_decorator_args(args_str: &str) -> TsRpcConfig {
    let mut cfg = TsRpcConfig::default();
    let trimmed = args_str.trim();
    if trimmed.is_empty() {
        return cfg;
    }

    let inner = trimmed
        .strip_prefix('{')
        .and_then(|s| s.strip_suffix('}'))
        .unwrap_or(trimmed);

    for raw_part in inner.split(',') {
        let part = raw_part.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((k, v)) = part.split_once(':') {
            let key = k.trim().trim_matches(|c| c == '"' || c == '\'');
            let val = v.trim().trim_matches(|c| c == '"' || c == '\'');
            match key {
                "mode" => {
                    if let Some(m) = TsRpcMode::from_name(val) {
                        cfg.mode = m;
                    }
                }
                "transfer_mode" | "transferMode" => {
                    if let Some(tm) = TsRpcTransferMode::from_name(val) {
                        cfg.transfer_mode = tm;
                    }
                }
                "call_local" | "callLocal" => {
                    cfg.call_local = matches!(val, "true" | "call_local" | "1");
                }
                "channel" => {
                    if let Ok(ch) = val.parse::<u8>() {
                        cfg.channel = ch;
                    }
                }
                _ => {}
            }
        } else {
            let token = part.trim_matches(|c| c == '"' || c == '\'');
            if let Some(m) = TsRpcMode::from_name(token) {
                cfg.mode = m;
            } else if let Some(tm) = TsRpcTransferMode::from_name(token) {
                cfg.transfer_mode = tm;
            } else if token.eq_ignore_ascii_case("call_local") {
                cfg.call_local = true;
            } else if token.eq_ignore_ascii_case("call_remote") {
                cfg.call_local = false;
            } else if let Ok(ch) = token.parse::<u8>() {
                cfg.channel = ch;
            }
        }
    }
    cfg
}

// ============================================================================
// Unified `GodotTsHost` Runtime & Dispatch Table
// ============================================================================

/// Complete pure-Rust Godot 4 host environment bound into [`crate::ts_eval::QuickJsComponentRunner`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GodotTsHost {
    next_handle_id: u64,
    pub tweens: BTreeMap<u64, TsTween>,
    pub curves: BTreeMap<u64, TsCurve3D>,
    pub noises: BTreeMap<u64, TsFastNoiseLite>,
    pub physics_world: TsPhysicsWorld3D,
    pub character_bodies: BTreeMap<u64, TsCharacterBody3D>,
    pub nav_world: TsNavigationWorld3D,
    pub nav_agents: BTreeMap<u64, TsNavigationAgent3D>,
    pub resource_loader: TsResourceLoaderState,
    pub audio_server: TsAudioServerState,
    pub multiplayer: TsMultiplayerState,
    pub synchronizers: BTreeMap<u64, TsMultiplayerSynchronizer>,
    /// Tracks callbacks requested by `Tween::tween_callback` or local `@rpc` dispatches.
    pub pending_local_callbacks: Vec<(String, Vec<IrValue>)>,
}

impl Default for GodotTsHost {
    fn default() -> Self {
        Self {
            next_handle_id: 1,
            tweens: BTreeMap::new(),
            curves: BTreeMap::new(),
            noises: BTreeMap::new(),
            physics_world: TsPhysicsWorld3D::new(),
            character_bodies: BTreeMap::new(),
            nav_world: TsNavigationWorld3D::new(),
            nav_agents: BTreeMap::new(),
            resource_loader: TsResourceLoaderState::new(),
            audio_server: TsAudioServerState::new(),
            multiplayer: TsMultiplayerState::new(),
            synchronizers: BTreeMap::new(),
            pending_local_callbacks: Vec::new(),
        }
    }
}

impl GodotTsHost {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn alloc_id(&mut self) -> u64 {
        let id = self.next_handle_id.max(1);
        self.next_handle_id = id + 1;
        id
    }

    pub fn create_tween(&mut self) -> u64 {
        let id = self.alloc_id();
        self.tweens.insert(id, TsTween::new(id));
        id
    }

    pub fn create_curve3d(&mut self) -> u64 {
        let id = self.alloc_id();
        self.curves.insert(id, TsCurve3D::new(id));
        id
    }

    pub fn create_fast_noise(&mut self) -> u64 {
        let id = self.alloc_id();
        self.noises.insert(id, TsFastNoiseLite::new(id));
        id
    }

    pub fn create_character_body(&mut self) -> u64 {
        let id = self.alloc_id();
        self.character_bodies.insert(id, TsCharacterBody3D::new(id));
        id
    }

    pub fn create_navigation_agent(&mut self) -> u64 {
        let id = self.alloc_id();
        self.nav_agents.insert(id, TsNavigationAgent3D::new(id));
        id
    }

    pub fn create_multiplayer_synchronizer(&mut self) -> u64 {
        let id = self.alloc_id();
        self.synchronizers
            .insert(id, TsMultiplayerSynchronizer::new(id));
        id
    }

    /// Advances all active tweens by `dt`, mutating `node_props` and returning fired callbacks.
    pub fn step_tweens(
        &mut self,
        dt: f64,
        node_props: &mut BTreeMap<String, IrValue>,
    ) -> Vec<String> {
        let mut fired = Vec::new();
        for tween in self.tweens.values_mut() {
            fired.extend(tween.step(dt, node_props));
        }
        fired
    }

    /// Dispatches top-level global TypeScript functions (`create_tween`, `new Curve3D`, `rpc`, `move_and_slide`, etc.).
    pub fn call_global(
        &mut self,
        callee: &str,
        args: &[IrValue],
        node_props: &mut BTreeMap<String, IrValue>,
    ) -> Option<Result<IrValue, String>> {
        match callee {
            "create_tween" | "createTween" | "Tween" => {
                let id = self.create_tween();
                Some(Ok(make_handle_value(TsHandleKind::Tween, id)))
            }
            "Curve3D" | "create_curve3d" | "createCurve3D" => {
                let id = self.create_curve3d();
                Some(Ok(make_handle_value(TsHandleKind::Curve3D, id)))
            }
            "FastNoiseLite" | "create_fast_noise" | "createFastNoise" => {
                let id = self.create_fast_noise();
                Some(Ok(make_handle_value(TsHandleKind::FastNoiseLite, id)))
            }
            "CharacterBody3D" | "create_character_body" | "createCharacterBody3D" => {
                let id = self.create_character_body();
                if let Some(pos) = args.first().and_then(val_to_vec3)
                    && let Some(body) = self.character_bodies.get_mut(&id)
                {
                    body.position = pos;
                }
                Some(Ok(make_handle_value(TsHandleKind::CharacterBody3D, id)))
            }
            "NavigationAgent3D" | "create_navigation_agent" | "createNavigationAgent3D" => {
                let id = self.create_navigation_agent();
                if let Some(pos) = node_props.get("position").and_then(val_to_vec3)
                    && let Some(agent) = self.nav_agents.get_mut(&id)
                {
                    agent.current_position = pos;
                }
                Some(Ok(make_handle_value(TsHandleKind::NavigationAgent3D, id)))
            }
            "MultiplayerSynchronizer"
            | "create_multiplayer_synchronizer"
            | "createMultiplayerSynchronizer" => {
                let id = self.create_multiplayer_synchronizer();
                Some(Ok(make_handle_value(
                    TsHandleKind::MultiplayerSynchronizer,
                    id,
                )))
            }
            "get_world_3d"
            | "getWorld3D"
            | "get_direct_space_state"
            | "PhysicsDirectSpaceState3D" => Some(Ok(IrValue::Map(BTreeMap::from([
                (
                    HANDLE_KIND_KEY.to_owned(),
                    IrValue::String(TsHandleKind::PhysicsDirectSpaceState3D.as_str().to_owned()),
                ),
                (HANDLE_ID_KEY.to_owned(), IrValue::I64(0)),
                (
                    "direct_space_state".to_owned(),
                    make_handle_value(TsHandleKind::PhysicsDirectSpaceState3D, 0),
                ),
            ])))),
            "move_and_slide" | "moveAndSlide" => {
                Some(self.step_node_move_and_slide(args, node_props))
            }
            "rpc" => Some(self.handle_rpc_call(TARGET_PEER_BROADCAST, args)),
            "rpc_id" | "rpcId" => {
                let Some(peer_id) = args.first().and_then(val_to_i64) else {
                    return Some(Err("rpc_id requires peer_id as first argument".into()));
                };
                Some(self.handle_rpc_call(peer_id, &args[1..]))
            }
            "rpc_config" | "rpcConfig" => Some(self.handle_rpc_config(args)),
            "step_tweens" | "stepTweens" => {
                let dt = args.first().and_then(val_to_f64).unwrap_or(1.0 / 60.0);
                let fired = self.step_tweens(dt, node_props);
                Some(Ok(IrValue::Array(
                    fired.into_iter().map(IrValue::String).collect(),
                )))
            }
            _ => None,
        }
    }

    /// Dispatches singleton namespace calls (`ResourceLoader.*`, `AudioServer.*`, `PhysicsDirectSpaceState3D.*`, `Multiplayer.*`).
    pub fn call_singleton_method(
        &mut self,
        singleton: &str,
        method: &str,
        args: &[IrValue],
        node_props: &mut BTreeMap<String, IrValue>,
    ) -> Option<Result<IrValue, String>> {
        match singleton {
            "ResourceLoader" => Some(self.dispatch_resource_loader(method, args)),
            "AudioServer" => Some(self.dispatch_audio_server(method, args)),
            "PhysicsDirectSpaceState3D" | "PhysicsServer3D" => {
                Some(self.dispatch_space_state(method, args))
            }
            "Multiplayer" | "multiplayer" => Some(self.dispatch_multiplayer(method, args)),
            "Tween" if method == "create" => {
                let id = self.create_tween();
                Some(Ok(make_handle_value(TsHandleKind::Tween, id)))
            }
            "node" => self.call_node_method(method, args, node_props),
            _ => None,
        }
    }

    /// Dispatches engine methods invoked directly on `node` (e.g. `node.move_and_slide(dt)`, `node.create_tween()`, `node.rpc(...)`).
    pub fn call_node_method(
        &mut self,
        method: &str,
        args: &[IrValue],
        node_props: &mut BTreeMap<String, IrValue>,
    ) -> Option<Result<IrValue, String>> {
        match method {
            "is_on_floor" | "isOnFloor" => Some(Ok(node_props
                .get("is_on_floor")
                .cloned()
                .unwrap_or(IrValue::Bool(false)))),
            "is_on_wall" | "isOnWall" => Some(Ok(node_props
                .get("is_on_wall")
                .cloned()
                .unwrap_or(IrValue::Bool(false)))),
            "is_on_ceiling" | "isOnCeiling" => Some(Ok(node_props
                .get("is_on_ceiling")
                .cloned()
                .unwrap_or(IrValue::Bool(false)))),
            "get_floor_normal" | "getFloorNormal" => Some(Ok(node_props
                .get("floor_normal")
                .cloned()
                .unwrap_or(IrValue::Vec3([0.0, 0.0, 0.0])))),
            "move_and_slide" | "moveAndSlide" | "create_tween" | "createTween" | "get_world_3d"
            | "getWorld3D" | "rpc" | "rpc_id" | "rpcId" | "rpc_config" | "rpcConfig" => {
                self.call_global(method, args, node_props)
            }
            _ => None,
        }
    }

    /// Dispatches a method call on a live typed handle (`Tween`, `Curve3D`, `FastNoiseLite`, etc.).
    pub fn call_handle_method(
        &mut self,
        kind: TsHandleKind,
        id: u64,
        method: &str,
        args: &[IrValue],
        node_props: &mut BTreeMap<String, IrValue>,
    ) -> Result<IrValue, String> {
        match kind {
            TsHandleKind::Tween => self.dispatch_tween(id, method, args, node_props),
            TsHandleKind::Curve3D => self.dispatch_curve3d(id, method, args),
            TsHandleKind::FastNoiseLite => self.dispatch_noise(id, method, args),
            TsHandleKind::PhysicsDirectSpaceState3D => self.dispatch_space_state(method, args),
            TsHandleKind::CharacterBody3D => self.dispatch_character_body(id, method, args),
            TsHandleKind::NavigationAgent3D => {
                self.dispatch_nav_agent(id, method, args, node_props)
            }
            TsHandleKind::MultiplayerSynchronizer => {
                self.dispatch_synchronizer(id, method, args, node_props)
            }
        }
    }

    /// Reads a property on a live typed handle (e.g. `noise.seed`, `body.velocity`, `agent.target_position`).
    pub fn get_handle_property(
        &self,
        kind: TsHandleKind,
        id: u64,
        prop: &str,
    ) -> Result<IrValue, String> {
        match kind {
            TsHandleKind::Tween => {
                let tw = self
                    .tweens
                    .get(&id)
                    .ok_or_else(|| format!("invalid Tween handle {id}"))?;
                match prop {
                    "is_running" | "running" => Ok(IrValue::Bool(tw.is_running())),
                    "killed" => Ok(IrValue::Bool(tw.killed)),
                    _ => Err(format!("Tween has no property `{prop}`")),
                }
            }
            TsHandleKind::Curve3D => {
                let c = self
                    .curves
                    .get(&id)
                    .ok_or_else(|| format!("invalid Curve3D handle {id}"))?;
                match prop {
                    "bake_interval" => Ok(IrValue::F64(f64::from(c.bake_interval))),
                    "point_count" => Ok(IrValue::I64(c.point_count() as i64)),
                    _ => Err(format!("Curve3D has no property `{prop}`")),
                }
            }
            TsHandleKind::FastNoiseLite => {
                let n = self
                    .noises
                    .get(&id)
                    .ok_or_else(|| format!("invalid FastNoiseLite handle {id}"))?;
                match prop {
                    "seed" => Ok(IrValue::I64(i64::from(n.seed))),
                    "frequency" => Ok(IrValue::F64(n.frequency)),
                    "fractal_octaves" => Ok(IrValue::I64(i64::from(n.fractal_octaves))),
                    "fractal_lacunarity" => Ok(IrValue::F64(n.fractal_lacunarity)),
                    "fractal_gain" => Ok(IrValue::F64(n.fractal_gain)),
                    _ => Err(format!("FastNoiseLite has no property `{prop}`")),
                }
            }
            TsHandleKind::PhysicsDirectSpaceState3D => match prop {
                "direct_space_state" => Ok(make_handle_value(
                    TsHandleKind::PhysicsDirectSpaceState3D,
                    id,
                )),
                "collider_count" => Ok(IrValue::I64(self.physics_world.colliders.len() as i64)),
                _ => Err(format!(
                    "PhysicsDirectSpaceState3D has no property `{prop}`"
                )),
            },
            TsHandleKind::CharacterBody3D => {
                let b = self
                    .character_bodies
                    .get(&id)
                    .ok_or_else(|| format!("invalid CharacterBody3D handle {id}"))?;
                match prop {
                    "position" => Ok(IrValue::Vec3(b.position)),
                    "velocity" => Ok(IrValue::Vec3(b.velocity)),
                    "up_direction" => Ok(IrValue::Vec3(b.up_direction)),
                    "floor_snap_length" => Ok(IrValue::F64(f64::from(b.floor_snap_length))),
                    "on_floor" | "is_on_floor" => Ok(IrValue::Bool(b.on_floor)),
                    "on_wall" | "is_on_wall" => Ok(IrValue::Bool(b.on_wall)),
                    "on_ceiling" | "is_on_ceiling" => Ok(IrValue::Bool(b.on_ceiling)),
                    "floor_normal" => Ok(IrValue::Vec3(b.floor_normal)),
                    "platform_velocity" => Ok(IrValue::Vec3(b.platform_velocity)),
                    _ => Err(format!("CharacterBody3D has no property `{prop}`")),
                }
            }
            TsHandleKind::NavigationAgent3D => {
                let a = self
                    .nav_agents
                    .get(&id)
                    .ok_or_else(|| format!("invalid NavigationAgent3D handle {id}"))?;
                match prop {
                    "target_position" => Ok(IrValue::Vec3(a.target_position)),
                    "current_position" => Ok(IrValue::Vec3(a.current_position)),
                    "max_speed" => Ok(IrValue::F64(f64::from(a.max_speed))),
                    "radius" => Ok(IrValue::F64(f64::from(a.radius))),
                    "avoidance_enabled" => Ok(IrValue::Bool(a.avoidance_enabled)),
                    "safe_velocity" => Ok(IrValue::Vec3(a.safe_velocity)),
                    _ => Err(format!("NavigationAgent3D has no property `{prop}`")),
                }
            }
            TsHandleKind::MultiplayerSynchronizer => {
                let s = self
                    .synchronizers
                    .get(&id)
                    .ok_or_else(|| format!("invalid MultiplayerSynchronizer handle {id}"))?;
                match prop {
                    "replication_interval" => Ok(IrValue::F64(s.replication_interval)),
                    "delta_interval" => Ok(IrValue::F64(s.delta_interval)),
                    "tick" => Ok(IrValue::I64(s.tick as i64)),
                    _ => Err(format!("MultiplayerSynchronizer has no property `{prop}`")),
                }
            }
        }
    }

    /// Writes a property on a live typed handle (e.g. `noise.seed = 42`, `body.velocity = Vector3(...)`).
    pub fn set_handle_property(
        &mut self,
        kind: TsHandleKind,
        id: u64,
        prop: &str,
        value: IrValue,
    ) -> Result<(), String> {
        match kind {
            TsHandleKind::Curve3D => {
                let c = self
                    .curves
                    .get_mut(&id)
                    .ok_or_else(|| format!("invalid Curve3D handle {id}"))?;
                if prop == "bake_interval" {
                    c.set_bake_interval(val_to_f32(&value).ok_or("bake_interval expects number")?);
                    Ok(())
                } else {
                    Err(format!("Curve3D property `{prop}` is not writable"))
                }
            }
            TsHandleKind::FastNoiseLite => {
                let n = self
                    .noises
                    .get_mut(&id)
                    .ok_or_else(|| format!("invalid FastNoiseLite handle {id}"))?;
                match prop {
                    "seed" => n.seed = val_to_i64(&value).ok_or("seed expects integer")? as i32,
                    "frequency" => {
                        n.frequency = val_to_f64(&value).ok_or("frequency expects number")?;
                    }
                    "noise_type" => {
                        let s = val_to_str(&value).ok_or("noise_type expects string")?;
                        n.noise_type = TsNoiseType::from_name(s)
                            .ok_or_else(|| format!("unknown noise_type `{s}`"))?;
                    }
                    "fractal_type" => {
                        let s = val_to_str(&value).ok_or("fractal_type expects string")?;
                        n.fractal_type = TsFractalType::from_name(s)
                            .ok_or_else(|| format!("unknown fractal_type `{s}`"))?;
                    }
                    "fractal_octaves" => {
                        n.fractal_octaves = val_to_i64(&value)
                            .ok_or("fractal_octaves expects int")?
                            .max(1) as u32;
                    }
                    "fractal_lacunarity" => {
                        n.fractal_lacunarity =
                            val_to_f64(&value).ok_or("fractal_lacunarity expects number")?;
                    }
                    "fractal_gain" => {
                        n.fractal_gain = val_to_f64(&value).ok_or("fractal_gain expects number")?;
                    }
                    _ => return Err(format!("FastNoiseLite property `{prop}` is not writable")),
                }
                Ok(())
            }
            TsHandleKind::CharacterBody3D => {
                let b = self
                    .character_bodies
                    .get_mut(&id)
                    .ok_or_else(|| format!("invalid CharacterBody3D handle {id}"))?;
                match prop {
                    "position" => {
                        b.position = val_to_vec3(&value).ok_or("position expects Vector3")?
                    }
                    "velocity" => {
                        b.velocity = val_to_vec3(&value).ok_or("velocity expects Vector3")?
                    }
                    "up_direction" => {
                        b.up_direction =
                            val_to_vec3(&value).ok_or("up_direction expects Vector3")?;
                    }
                    "floor_snap_length" => {
                        b.floor_snap_length =
                            val_to_f32(&value).ok_or("floor_snap_length expects number")?;
                    }
                    "floor_max_angle" => {
                        b.floor_max_angle_rad =
                            val_to_f32(&value).ok_or("floor_max_angle expects number")?;
                    }
                    _ => return Err(format!("CharacterBody3D property `{prop}` is not writable")),
                }
                Ok(())
            }
            TsHandleKind::NavigationAgent3D => {
                let world = &self.nav_world;
                let a = self
                    .nav_agents
                    .get_mut(&id)
                    .ok_or_else(|| format!("invalid NavigationAgent3D handle {id}"))?;
                match prop {
                    "target_position" => {
                        let target =
                            val_to_vec3(&value).ok_or("target_position expects Vector3")?;
                        a.set_target_position(target, world);
                    }
                    "current_position" => {
                        a.current_position =
                            val_to_vec3(&value).ok_or("current_position expects Vector3")?;
                    }
                    "max_speed" => {
                        a.max_speed = val_to_f32(&value).ok_or("max_speed expects number")?;
                    }
                    "radius" => {
                        a.radius = val_to_f32(&value).ok_or("radius expects number")?;
                    }
                    "avoidance_enabled" => {
                        a.avoidance_enabled =
                            val_to_bool(&value).ok_or("avoidance_enabled expects bool")?;
                    }
                    _ => {
                        return Err(format!(
                            "NavigationAgent3D property `{prop}` is not writable"
                        ));
                    }
                }
                Ok(())
            }
            TsHandleKind::MultiplayerSynchronizer => {
                let s = self
                    .synchronizers
                    .get_mut(&id)
                    .ok_or_else(|| format!("invalid MultiplayerSynchronizer handle {id}"))?;
                match prop {
                    "replication_interval" => {
                        s.replication_interval =
                            val_to_f64(&value).ok_or("replication_interval expects number")?;
                    }
                    "delta_interval" => {
                        s.delta_interval =
                            val_to_f64(&value).ok_or("delta_interval expects number")?;
                    }
                    _ => {
                        return Err(format!(
                            "MultiplayerSynchronizer property `{prop}` is not writable"
                        ));
                    }
                }
                Ok(())
            }
            _ => Err(format!(
                "handle `{}` does not support property `{prop}`",
                kind.as_str()
            )),
        }
    }

    // ---- Internal Subsystem Dispatchers ----

    fn step_node_move_and_slide(
        &mut self,
        args: &[IrValue],
        node_props: &mut BTreeMap<String, IrValue>,
    ) -> Result<IrValue, String> {
        let dt = args.first().and_then(val_to_f32).unwrap_or(1.0 / 60.0);
        let mut body = TsCharacterBody3D::new(0);
        if let Some(p) = node_props.get("position").and_then(val_to_vec3) {
            body.position = p;
        }
        if let Some(v) = node_props.get("velocity").and_then(val_to_vec3) {
            body.velocity = v;
        }
        if let Some(u) = node_props.get("up_direction").and_then(val_to_vec3) {
            body.up_direction = u;
        }
        if let Some(h) = node_props.get("half_extents").and_then(val_to_vec3) {
            body.half_extents = h;
        }
        if let Some(IrValue::Bool(f)) = node_props.get("is_on_floor") {
            body.on_floor = *f;
        }
        if let Some(pv) = node_props.get("platform_velocity").and_then(val_to_vec3) {
            body.platform_velocity = pv;
        }
        let collided = body.move_and_slide(dt, &self.physics_world);
        node_props.insert("position".to_owned(), IrValue::Vec3(body.position));
        node_props.insert("velocity".to_owned(), IrValue::Vec3(body.velocity));
        node_props.insert("is_on_floor".to_owned(), IrValue::Bool(body.on_floor));
        node_props.insert("is_on_wall".to_owned(), IrValue::Bool(body.on_wall));
        node_props.insert("is_on_ceiling".to_owned(), IrValue::Bool(body.on_ceiling));
        node_props.insert("floor_normal".to_owned(), IrValue::Vec3(body.floor_normal));
        node_props.insert(
            "platform_velocity".to_owned(),
            IrValue::Vec3(body.platform_velocity),
        );
        Ok(IrValue::Bool(collided))
    }

    fn dispatch_tween(
        &mut self,
        id: u64,
        method: &str,
        args: &[IrValue],
        node_props: &mut BTreeMap<String, IrValue>,
    ) -> Result<IrValue, String> {
        let tw = self
            .tweens
            .get_mut(&id)
            .ok_or_else(|| format!("invalid Tween handle {id}"))?;
        let self_handle = make_handle_value(TsHandleKind::Tween, id);

        match method {
            "tween_property" | "tweenProperty" => {
                let off = match args.len() {
                    4.. => 1,
                    3 => 0,
                    _ => {
                        return Err("tween_property requires (property, final_val, duration)".into());
                    }
                };
                let prop = arg_str(args, off, "tween_property expects property string")?;
                let dur = args
                    .get(off + 2)
                    .and_then(val_to_f64)
                    .ok_or("tween_property expects numeric duration")?;
                tw.tween_property(prop, args[off + 1].clone(), dur);
                Ok(self_handle)
            }
            "tween_interval" | "tweenInterval" => {
                let dur = args
                    .first()
                    .and_then(val_to_f64)
                    .ok_or("tween_interval requires numeric duration")?;
                tw.tween_interval(dur);
                Ok(self_handle)
            }
            "tween_callback" | "tweenCallback" => {
                tw.tween_callback(arg_str(
                    args,
                    0,
                    "tween_callback requires callback method name",
                )?);
                Ok(self_handle)
            }
            "set_trans" | "setTrans" => {
                let name = arg_str(args, 0, "set_trans requires transition name")?;
                let trans = TsTransitionType::from_name(name)
                    .ok_or_else(|| format!("unknown transition type `{name}`"))?;
                tw.set_trans(trans);
                Ok(self_handle)
            }
            "set_ease" | "setEase" => {
                let name = arg_str(args, 0, "set_ease requires ease name")?;
                let ease = TsEaseType::from_name(name)
                    .ok_or_else(|| format!("unknown ease type `{name}`"))?;
                tw.set_ease(ease);
                Ok(self_handle)
            }
            "set_parallel" | "setParallel" => {
                let flag = args.first().and_then(val_to_bool).unwrap_or(true);
                tw.set_parallel(flag);
                Ok(self_handle)
            }
            "parallel" => {
                tw.parallel();
                Ok(self_handle)
            }
            "chain" => {
                tw.chain();
                Ok(self_handle)
            }
            "set_loops" | "setLoops" => {
                let loops = args.first().and_then(val_to_i64).unwrap_or(0);
                tw.set_loops(loops);
                Ok(self_handle)
            }
            "step" => {
                let dt = args.first().and_then(val_to_f64).unwrap_or(1.0 / 60.0);
                let callbacks = tw.step(dt, node_props);
                let running = tw.is_running();
                for cb in callbacks {
                    self.pending_local_callbacks.push((cb, Vec::new()));
                }
                Ok(IrValue::Bool(running))
            }
            "is_running" | "isRunning" => Ok(IrValue::Bool(tw.is_running())),
            "pause" => {
                tw.running = false;
                Ok(self_handle)
            }
            "play" => {
                if !tw.killed {
                    tw.running = true;
                }
                Ok(self_handle)
            }
            "kill" => {
                tw.kill();
                Ok(IrValue::Nil)
            }
            _ => Err(format!("Tween has no method `{method}`")),
        }
    }

    fn dispatch_curve3d(
        &mut self,
        id: u64,
        method: &str,
        args: &[IrValue],
    ) -> Result<IrValue, String> {
        let curve = self
            .curves
            .get_mut(&id)
            .ok_or_else(|| format!("invalid Curve3D handle {id}"))?;
        match method {
            "add_point" | "addPoint" => {
                let pos = arg_vec3(args, 0, "Curve3D.add_point requires Vector3 position")?;
                let in_h = args.get(1).and_then(val_to_vec3).unwrap_or([0.0; 3]);
                let out_h = args.get(2).and_then(val_to_vec3).unwrap_or([0.0; 3]);
                let idx = args.get(3).and_then(val_to_usize);
                curve.add_point(pos, in_h, out_h, idx);
                Ok(IrValue::Nil)
            }
            "set_point_position" | "setPointPosition" => {
                let idx = arg_usize(args, 0, "set_point_position requires integer index")?;
                let pos = arg_vec3(args, 1, "set_point_position requires Vector3")?;
                Ok(IrValue::Bool(curve.set_point_position(idx, pos)))
            }
            "get_point_position" | "getPointPosition" => {
                let idx = arg_usize(args, 0, "get_point_position requires integer index")?;
                Ok(curve
                    .get_point_position(idx)
                    .map_or(IrValue::Nil, IrValue::Vec3))
            }
            "get_point_count" | "getPointCount" => Ok(IrValue::I64(curve.point_count() as i64)),
            "remove_point" | "removePoint" => {
                let idx = arg_usize(args, 0, "remove_point requires integer index")?;
                Ok(IrValue::Bool(curve.remove_point(idx)))
            }
            "clear_points" | "clearPoints" => {
                curve.clear_points();
                Ok(IrValue::Nil)
            }
            "get_baked_length" | "getBakedLength" => {
                Ok(IrValue::F64(f64::from(curve.get_baked_length())))
            }
            "sample" => {
                let idx = args.first().and_then(val_to_usize).unwrap_or(0);
                let t = args.get(1).and_then(val_to_f32).unwrap_or(0.0);
                Ok(IrValue::Vec3(curve.sample(idx, t)))
            }
            "sample_baked" | "sampleBaked" => {
                let offset = args.first().and_then(val_to_f32).unwrap_or(0.0);
                let cubic = args.get(1).and_then(val_to_bool).unwrap_or(false);
                Ok(IrValue::Vec3(curve.sample_baked(offset, cubic)))
            }
            "sample_baked_with_rotation" | "sampleBakedWithRotation" => {
                let offset = args.first().and_then(val_to_f32).unwrap_or(0.0);
                let cubic = args.get(1).and_then(val_to_bool).unwrap_or(false);
                let s = curve.sample_baked_with_rotation(offset, cubic);
                Ok(IrValue::Map(BTreeMap::from([
                    ("position".to_owned(), IrValue::Vec3(s.position)),
                    ("forward".to_owned(), IrValue::Vec3(s.forward)),
                    ("up".to_owned(), IrValue::Vec3(s.up)),
                    ("right".to_owned(), IrValue::Vec3(s.right)),
                ])))
            }
            "get_closest_offset" | "getClosestOffset" => {
                let pt = arg_vec3(args, 0, "get_closest_offset requires Vector3")?;
                Ok(IrValue::F64(f64::from(curve.get_closest_offset(pt))))
            }
            "get_closest_point" | "getClosestPoint" => {
                let pt = arg_vec3(args, 0, "get_closest_point requires Vector3")?;
                Ok(IrValue::Vec3(curve.get_closest_point(pt)))
            }
            "get_baked_points" | "getBakedPoints" => Ok(IrValue::Array(
                curve
                    .get_baked_points()
                    .into_iter()
                    .map(IrValue::Vec3)
                    .collect(),
            )),
            _ => Err(format!("Curve3D has no method `{method}`")),
        }
    }

    fn dispatch_noise(
        &mut self,
        id: u64,
        method: &str,
        args: &[IrValue],
    ) -> Result<IrValue, String> {
        let noise = self
            .noises
            .get_mut(&id)
            .ok_or_else(|| format!("invalid FastNoiseLite handle {id}"))?;
        match method {
            "get_noise_2d" | "getNoise2D" => Ok(IrValue::F64(noise.get_noise_2d(
                args.first().and_then(val_to_f64).unwrap_or(0.0),
                args.get(1).and_then(val_to_f64).unwrap_or(0.0),
            ))),
            "get_noise_3d" | "getNoise3D" => Ok(IrValue::F64(noise.get_noise_3d(
                args.first().and_then(val_to_f64).unwrap_or(0.0),
                args.get(1).and_then(val_to_f64).unwrap_or(0.0),
                args.get(2).and_then(val_to_f64).unwrap_or(0.0),
            ))),
            "get_noise_2dv" | "getNoise2Dv" => {
                let v = args
                    .first()
                    .and_then(val_to_vec2)
                    .ok_or("get_noise_2dv requires Vector2")?;
                Ok(IrValue::F64(
                    noise.get_noise_2d(f64::from(v[0]), f64::from(v[1])),
                ))
            }
            "get_noise_3dv" | "getNoise3Dv" => {
                let v = arg_vec3(args, 0, "get_noise_3dv requires Vector3")?;
                Ok(IrValue::F64(noise.get_noise_3d(
                    f64::from(v[0]),
                    f64::from(v[1]),
                    f64::from(v[2]),
                )))
            }
            "set_seed" | "setSeed" => {
                noise.seed = args.first().and_then(val_to_i64).unwrap_or(0) as i32;
                Ok(IrValue::Nil)
            }
            "set_frequency" | "setFrequency" => {
                noise.frequency = args.first().and_then(val_to_f64).unwrap_or(0.01);
                Ok(IrValue::Nil)
            }
            "set_noise_type" | "setNoiseType" => {
                let s = arg_str(args, 0, "set_noise_type requires string")?;
                noise.noise_type =
                    TsNoiseType::from_name(s).ok_or_else(|| format!("unknown noise type `{s}`"))?;
                Ok(IrValue::Nil)
            }
            "set_fractal_type" | "setFractalType" => {
                let s = arg_str(args, 0, "set_fractal_type requires string")?;
                noise.fractal_type = TsFractalType::from_name(s)
                    .ok_or_else(|| format!("unknown fractal type `{s}`"))?;
                Ok(IrValue::Nil)
            }
            "set_fractal_octaves" | "setFractalOctaves" => {
                noise.fractal_octaves =
                    args.first().and_then(val_to_i64).unwrap_or(5).max(1) as u32;
                Ok(IrValue::Nil)
            }
            _ => Err(format!("FastNoiseLite has no method `{method}`")),
        }
    }

    fn dispatch_space_state(&mut self, method: &str, args: &[IrValue]) -> Result<IrValue, String> {
        match method {
            "get_direct_space_state" | "getDirectSpaceState" => Ok(make_handle_value(
                TsHandleKind::PhysicsDirectSpaceState3D,
                0,
            )),
            "intersect_ray" | "intersectRay" => {
                let (from, to, mask, exclude) = if let Some(IrValue::Map(query)) = args.first() {
                    let from = query
                        .get("from")
                        .and_then(val_to_vec3)
                        .ok_or("intersect_ray query map requires `from` Vector3")?;
                    let to = query
                        .get("to")
                        .and_then(val_to_vec3)
                        .ok_or("intersect_ray query map requires `to` Vector3")?;
                    let mask = query
                        .get("collision_mask")
                        .or_else(|| query.get("mask"))
                        .and_then(val_to_i64)
                        .map_or(u32::MAX, |m| m as u32);
                    let exclude = query
                        .get("exclude")
                        .map(val_to_u64_list)
                        .unwrap_or_default();
                    (from, to, mask, exclude)
                } else {
                    let from = arg_vec3(args, 0, "intersect_ray requires `from` Vector3")?;
                    let to = arg_vec3(args, 1, "intersect_ray requires `to` Vector3")?;
                    let mask = args
                        .get(2)
                        .and_then(val_to_i64)
                        .map_or(u32::MAX, |m| m as u32);
                    let exclude = args.get(3).map(val_to_u64_list).unwrap_or_default();
                    (from, to, mask, exclude)
                };

                Ok(self
                    .physics_world
                    .intersect_ray(from, to, mask, &exclude)
                    .map_or(IrValue::Nil, |hit| hit.to_ir_value()))
            }
            _ => Err(format!(
                "PhysicsDirectSpaceState3D has no method `{method}`"
            )),
        }
    }

    fn dispatch_character_body(
        &mut self,
        id: u64,
        method: &str,
        args: &[IrValue],
    ) -> Result<IrValue, String> {
        let world = &self.physics_world;
        let body = self
            .character_bodies
            .get_mut(&id)
            .ok_or_else(|| format!("invalid CharacterBody3D handle {id}"))?;
        match method {
            "move_and_slide" | "moveAndSlide" => {
                let dt = args.first().and_then(val_to_f32).unwrap_or(1.0 / 60.0);
                Ok(IrValue::Bool(body.move_and_slide(dt, world)))
            }
            "is_on_floor" | "isOnFloor" => Ok(IrValue::Bool(body.on_floor)),
            "is_on_wall" | "isOnWall" => Ok(IrValue::Bool(body.on_wall)),
            "is_on_ceiling" | "isOnCeiling" => Ok(IrValue::Bool(body.on_ceiling)),
            "get_floor_normal" | "getFloorNormal" => Ok(IrValue::Vec3(body.floor_normal)),
            "get_wall_normal" | "getWallNormal" => Ok(IrValue::Vec3(body.wall_normal)),
            "get_platform_velocity" | "getPlatformVelocity" => {
                Ok(IrValue::Vec3(body.platform_velocity))
            }
            "get_slide_collision_count" | "getSlideCollisionCount" => {
                Ok(IrValue::I64(body.slide_collisions.len() as i64))
            }
            _ => Err(format!("CharacterBody3D has no method `{method}`")),
        }
    }

    fn dispatch_nav_agent(
        &mut self,
        id: u64,
        method: &str,
        args: &[IrValue],
        node_props: &BTreeMap<String, IrValue>,
    ) -> Result<IrValue, String> {
        if matches!(method, "set_velocity" | "setVelocity") {
            let vel = arg_vec3(args, 0, "NavigationAgent3D.set_velocity requires Vector3")?;
            let peers: Vec<([f32; 3], f32)> = self
                .nav_agents
                .iter()
                .filter(|&(&other_id, _)| other_id != id)
                .map(|(_, a)| (a.current_position, a.radius))
                .collect();
            let agent = self
                .nav_agents
                .get_mut(&id)
                .ok_or_else(|| format!("invalid NavigationAgent3D handle {id}"))?;
            return Ok(IrValue::Vec3(
                agent.set_velocity_with_avoidance(vel, &peers),
            ));
        }
        let world = &self.nav_world;
        let agent = self
            .nav_agents
            .get_mut(&id)
            .ok_or_else(|| format!("invalid NavigationAgent3D handle {id}"))?;
        match method {
            "set_target_position" | "setTargetPosition" => {
                let target = arg_vec3(
                    args,
                    0,
                    "NavigationAgent3D.set_target_position requires Vector3",
                )?;
                if let Some(node_pos) = node_props.get("position").and_then(val_to_vec3)
                    && agent.current_position == [0.0, 0.0, 0.0]
                {
                    agent.current_position = node_pos;
                }
                agent.set_target_position(target, world);
                Ok(IrValue::Nil)
            }
            "set_current_position" | "setCurrentPosition" => {
                agent.current_position =
                    arg_vec3(args, 0, "set_current_position requires Vector3")?;
                Ok(IrValue::Nil)
            }
            "get_next_path_position" | "getNextPathPosition" => {
                Ok(IrValue::Vec3(agent.get_next_path_position()))
            }
            "is_navigation_finished" | "isNavigationFinished" => {
                Ok(IrValue::Bool(agent.is_navigation_finished()))
            }
            "is_target_reachable" | "isTargetReachable" => {
                Ok(IrValue::Bool(agent.target_reachable))
            }
            "distance_to_target" | "distanceToTarget" => {
                Ok(IrValue::F64(f64::from(agent.distance_to_target())))
            }
            "get_current_navigation_path" | "getCurrentNavigationPath" => Ok(IrValue::Array(
                agent.path.iter().copied().map(IrValue::Vec3).collect(),
            )),
            "get_safe_velocity" | "getSafeVelocity" => Ok(IrValue::Vec3(agent.safe_velocity)),
            _ => Err(format!("NavigationAgent3D has no method `{method}`")),
        }
    }

    fn dispatch_resource_loader(
        &mut self,
        method: &str,
        args: &[IrValue],
    ) -> Result<IrValue, String> {
        let req_path = || arg_str(args, 0, "ResourceLoader requires path string");
        match method {
            "load_threaded_request" | "loadThreadedRequest" => {
                let prio = args
                    .get(1)
                    .and_then(val_to_str)
                    .and_then(TsLoadPriority::from_name)
                    .unwrap_or(TsLoadPriority::Normal);
                let canonical = self
                    .resource_loader
                    .load_threaded_request(req_path()?, prio)?;
                Ok(IrValue::Map(BTreeMap::from([
                    ("ok".to_owned(), IrValue::Bool(true)),
                    ("path".to_owned(), IrValue::String(canonical)),
                ])))
            }
            "load_threaded_get_status" | "loadThreadedGetStatus" => Ok(IrValue::String(
                self.resource_loader
                    .load_threaded_get_status(req_path()?)
                    .as_str()
                    .to_owned(),
            )),
            "load_threaded_get_progress" | "loadThreadedGetProgress" => Ok(IrValue::F64(
                f64::from(self.resource_loader.load_threaded_get_progress(req_path()?)),
            )),
            "load_threaded_get" | "loadThreadedGet" => {
                self.resource_loader.load_threaded_get(req_path()?)
            }
            "exists" => Ok(IrValue::Bool(self.resource_loader.exists(req_path()?))),
            "has_cached" | "hasCached" => {
                Ok(IrValue::Bool(self.resource_loader.has_cached(req_path()?)))
            }
            _ => Err(format!("ResourceLoader has no method `{method}`")),
        }
    }

    fn resolve_bus_arg(&self, args: &[IrValue], method: &str) -> Result<usize, String> {
        let bus = args
            .first()
            .ok_or_else(|| format!("{method} requires bus"))?;
        self.audio_server
            .resolve_bus_index(bus)
            .ok_or_else(|| "audio bus not found".to_owned())
    }

    fn dispatch_audio_server(&mut self, method: &str, args: &[IrValue]) -> Result<IrValue, String> {
        match method {
            "get_bus_count" | "getBusCount" => {
                Ok(IrValue::I64(self.audio_server.buses.len() as i64))
            }
            "add_bus" | "addBus" => {
                let name = args.first().and_then(val_to_str).unwrap_or("Bus");
                Ok(IrValue::I64(self.audio_server.add_bus(name) as i64))
            }
            "get_bus_index" | "getBusIndex" => {
                let name = arg_str(args, 0, "AudioServer.get_bus_index requires bus name")?;
                Ok(IrValue::I64(
                    self.audio_server
                        .get_bus_index(name)
                        .map_or(-1, |i| i as i64),
                ))
            }
            "get_bus_name" | "getBusName" => {
                let idx = arg_usize(args, 0, "get_bus_name requires bus index")?;
                Ok(IrValue::String(
                    self.audio_server
                        .buses
                        .get(idx)
                        .map_or_else(String::new, |b| b.name.clone()),
                ))
            }
            "set_bus_volume_db" | "setBusVolumeDb" => {
                let idx = self.resolve_bus_arg(args, method)?;
                let db = args.get(1).and_then(val_to_f32).unwrap_or(0.0);
                self.audio_server.set_bus_volume_db(idx, db);
                Ok(IrValue::Nil)
            }
            "get_bus_volume_db" | "getBusVolumeDb" => {
                let idx = self.resolve_bus_arg(args, method)?;
                Ok(IrValue::F64(f64::from(
                    self.audio_server.get_bus_volume_db(idx),
                )))
            }
            "set_bus_mute" | "setBusMute" => {
                let idx = self.resolve_bus_arg(args, method)?;
                let mute = args.get(1).and_then(val_to_bool).unwrap_or(false);
                self.audio_server.set_bus_mute(idx, mute);
                Ok(IrValue::Nil)
            }
            "is_bus_muted" | "isBusMuted" => {
                let idx = self.resolve_bus_arg(args, method)?;
                Ok(IrValue::Bool(self.audio_server.is_bus_muted(idx)))
            }
            "set_bus_solo" | "setBusSolo" => {
                let idx = self.resolve_bus_arg(args, method)?;
                let solo = args.get(1).and_then(val_to_bool).unwrap_or(false);
                self.audio_server.set_bus_solo(idx, solo);
                Ok(IrValue::Nil)
            }
            "is_bus_solo" | "isBusSolo" => {
                let idx = self.resolve_bus_arg(args, method)?;
                Ok(IrValue::Bool(self.audio_server.is_bus_solo(idx)))
            }
            "add_bus_effect" | "addBusEffect" => {
                let idx = self.resolve_bus_arg(args, method)?;
                let effect = arg_str(args, 1, "add_bus_effect requires effect class name")?;
                self.audio_server.add_bus_effect(idx, effect);
                Ok(IrValue::Nil)
            }
            "get_bus_effect_count" | "getBusEffectCount" => {
                let idx = self.resolve_bus_arg(args, method)?;
                Ok(IrValue::I64(
                    self.audio_server.buses[idx].effects.len() as i64
                ))
            }
            "play_stream" | "playStream" | "play_sfx" | "playSfx" => {
                let path = arg_str(args, 0, "AudioServer.play_stream requires stream path")?;
                let bus = args.get(1).and_then(val_to_str).unwrap_or("Master");
                let vol = args.get(2).and_then(val_to_f32).unwrap_or(0.0);
                let pitch = args.get(3).and_then(val_to_f32).unwrap_or(1.0);
                let vid = self.audio_server.play_stream(path, bus, vol, pitch, None);
                Ok(IrValue::I64(vid as i64))
            }
            "play_3d" | "play3D" => {
                let path = arg_str(args, 0, "AudioServer.play_3d requires stream path")?;
                let pos = arg_vec3(args, 1, "AudioServer.play_3d requires Vector3 position")?;
                let bus = args.get(2).and_then(val_to_str).unwrap_or("Master");
                let vol = args.get(3).and_then(val_to_f32).unwrap_or(0.0);
                let vid = self
                    .audio_server
                    .play_stream(path, bus, vol, 1.0, Some(pos));
                Ok(IrValue::I64(vid as i64))
            }
            _ => Err(format!("AudioServer has no method `{method}`")),
        }
    }

    fn dispatch_multiplayer(&mut self, method: &str, args: &[IrValue]) -> Result<IrValue, String> {
        match method {
            "get_unique_id" | "getUniqueId" => Ok(IrValue::I64(self.multiplayer.local_peer_id)),
            "is_server" | "isServer" => Ok(IrValue::Bool(self.multiplayer.is_server())),
            "get_authority" | "getAuthority" => {
                Ok(IrValue::I64(self.multiplayer.authority_peer_id))
            }
            "set_authority" | "setAuthority" => {
                self.multiplayer.authority_peer_id =
                    args.first().and_then(val_to_i64).unwrap_or(SERVER_PEER_ID);
                Ok(IrValue::Nil)
            }
            "rpc" => self.handle_rpc_call(TARGET_PEER_BROADCAST, args),
            "rpc_id" | "rpcId" => {
                let peer_id = args
                    .first()
                    .and_then(val_to_i64)
                    .ok_or("Multiplayer.rpc_id requires peer_id")?;
                self.handle_rpc_call(peer_id, &args[1..])
            }
            "rpc_config" | "rpcConfig" => self.handle_rpc_config(args),
            _ => Err(format!("Multiplayer has no method `{method}`")),
        }
    }

    fn handle_rpc_call(&mut self, target_peer: i64, args: &[IrValue]) -> Result<IrValue, String> {
        let method = arg_str(args, 0, "rpc requires method name as first argument")?;
        let call_args = if args.len() > 1 {
            args[1..].to_vec()
        } else {
            Vec::new()
        };
        let executed_locally =
            self.multiplayer
                .dispatch_rpc(target_peer, method, call_args.clone())?;
        if executed_locally {
            self.pending_local_callbacks
                .push((method.to_owned(), call_args));
        }
        Ok(IrValue::Bool(executed_locally))
    }

    fn handle_rpc_config(&mut self, args: &[IrValue]) -> Result<IrValue, String> {
        let method = arg_str(args, 0, "rpc_config requires method name")?;
        let mut cfg = TsRpcConfig::default();
        let (v_mode, v_tm, v_local, v_ch) = if let Some(IrValue::Map(map)) = args.get(1) {
            (
                map.get("mode"),
                map.get("transfer_mode"),
                map.get("call_local"),
                map.get("channel"),
            )
        } else {
            (args.get(1), args.get(2), args.get(3), args.get(4))
        };
        if let Some(m) = v_mode.and_then(val_to_str).and_then(TsRpcMode::from_name) {
            cfg.mode = m;
        }
        if let Some(tm) = v_tm
            .and_then(val_to_str)
            .and_then(TsRpcTransferMode::from_name)
        {
            cfg.transfer_mode = tm;
        }
        if let Some(cl) = v_local.and_then(val_to_bool) {
            cfg.call_local = cl;
        }
        if let Some(ch) = v_ch.and_then(val_to_i64) {
            cfg.channel = ch.clamp(0, 255) as u8;
        }
        self.multiplayer.register_rpc(method, cfg);
        Ok(IrValue::Nil)
    }

    fn dispatch_synchronizer(
        &mut self,
        id: u64,
        method: &str,
        args: &[IrValue],
        node_props: &mut BTreeMap<String, IrValue>,
    ) -> Result<IrValue, String> {
        let sync = self
            .synchronizers
            .get_mut(&id)
            .ok_or_else(|| format!("invalid MultiplayerSynchronizer handle {id}"))?;
        match method {
            "add_property" | "addProperty" => {
                let prop = args
                    .first()
                    .and_then(val_to_str)
                    .ok_or("MultiplayerSynchronizer.add_property requires property name")?;
                let mode = args
                    .get(1)
                    .and_then(val_to_str)
                    .and_then(TsReplicationMode::from_name)
                    .unwrap_or(TsReplicationMode::OnChange);
                sync.add_property(prop, mode);
                Ok(IrValue::Nil)
            }
            "set_replication_interval" | "setReplicationInterval" => {
                sync.replication_interval = args.first().and_then(val_to_f64).unwrap_or(0.0);
                Ok(IrValue::Nil)
            }
            "set_delta_interval" | "setDeltaInterval" => {
                sync.delta_interval = args.first().and_then(val_to_f64).unwrap_or(0.0);
                Ok(IrValue::Nil)
            }
            "set_visibility_for" | "setVisibilityFor" => {
                let peer = args
                    .first()
                    .and_then(val_to_i64)
                    .ok_or("set_visibility_for requires peer_id")?;
                let vis = args.get(1).and_then(val_to_bool).unwrap_or(true);
                sync.set_visibility_for(peer, vis);
                Ok(IrValue::Nil)
            }
            "get_visibility_for" | "getVisibilityFor" => {
                let peer = args
                    .first()
                    .and_then(val_to_i64)
                    .ok_or("get_visibility_for requires peer_id")?;
                Ok(IrValue::Bool(sync.is_visible_for(peer)))
            }
            "capture_delta" | "captureDelta" => {
                let source = match args.first() {
                    Some(IrValue::Map(custom)) => custom,
                    _ => &*node_props,
                };
                let packet = sync.capture_delta(source);
                let out = BTreeMap::from([
                    ("sync_id".to_owned(), IrValue::I64(packet.sync_id as i64)),
                    ("tick".to_owned(), IrValue::I64(packet.tick as i64)),
                    (
                        "changed_mask".to_owned(),
                        IrValue::I64(packet.changed_mask as i64),
                    ),
                    (
                        "properties".to_owned(),
                        IrValue::Map(packet.properties.clone()),
                    ),
                ]);
                self.multiplayer.sync_packets.push(packet);
                Ok(IrValue::Map(out))
            }
            "apply_delta" | "applyDelta" => {
                let incoming_map = match args.first() {
                    Some(IrValue::Map(m)) => {
                        if let Some(IrValue::Map(props)) = m.get("properties") {
                            props
                        } else {
                            m
                        }
                    }
                    _ => return Err("apply_delta requires packet/properties map".into()),
                };
                let count = sync.apply_delta(incoming_map, node_props);
                Ok(IrValue::I64(count as i64))
            }
            _ => Err(format!("MultiplayerSynchronizer has no method `{method}`")),
        }
    }
}

/// Generates ambient TypeScript `.d.ts` definitions covering all Godot 4 Foreplay runtime APIs.
#[must_use]
pub fn generate_godot_ts_ambient_d_ts() -> String {
    r#"// Foreplay Dual-Engine Godot 4 TypeScript Ambient Declarations (MPL-2.0)
export type Vector2 = [number, number];
export type Vector3 = [number, number, number];

export declare function Vector2(x: number, y: number): Vector2;
export declare function Vector3(x: number, y: number, z: number): Vector3;

export declare class Tween {
    tween_property(property: string, finalVal: any, duration: number): Tween;
    tween_interval(duration: number): Tween;
    tween_callback(method: string): Tween;
    set_trans(trans: "linear" | "sine" | "quad" | "cubic" | "quart" | "quint" | "expo" | "circ" | "back" | "elastic" | "bounce" | "spring"): Tween;
    set_ease(ease: "in" | "out" | "in_out" | "out_in"): Tween;
    set_parallel(parallel?: boolean): Tween;
    parallel(): Tween;
    chain(): Tween;
    set_loops(loops?: number): Tween;
    step(dt: number): boolean;
    is_running(): boolean;
    kill(): void;
}
export declare function create_tween(): Tween;

export declare class Curve3D {
    bake_interval: number;
    add_point(position: Vector3, inHandle?: Vector3, outHandle?: Vector3, index?: number): void;
    get_baked_length(): number;
    sample(index: number, t: number): Vector3;
    sample_baked(offset: number, cubic?: boolean): Vector3;
    sample_baked_with_rotation(offset: number, cubic?: boolean): { position: Vector3; forward: Vector3; up: Vector3; right: Vector3 };
    get_closest_offset(toPoint: Vector3): number;
    get_closest_point(toPoint: Vector3): Vector3;
}

export declare class FastNoiseLite {
    seed: number;
    frequency: number;
    noise_type: "simplex" | "perlin" | "cellular" | "value";
    fractal_type: "none" | "fbm" | "ridged" | "ping_pong";
    fractal_octaves: number;
    get_noise_2d(x: number, y: number): number;
    get_noise_3d(x: number, y: number, z: number): number;
}

export interface RayHit3D {
    collider_id: number;
    collider: string;
    position: Vector3;
    normal: Vector3;
    distance: number;
}

export declare namespace PhysicsDirectSpaceState3D {
    function intersect_ray(from: Vector3, to: Vector3, collisionMask?: number, exclude?: number[]): RayHit3D | null;
}

export declare class CharacterBody3D {
    position: Vector3;
    velocity: Vector3;
    up_direction: Vector3;
    floor_snap_length: number;
    move_and_slide(dt?: number): boolean;
    is_on_floor(): boolean;
    is_on_wall(): boolean;
    is_on_ceiling(): boolean;
    get_floor_normal(): Vector3;
    get_platform_velocity(): Vector3;
}

export declare class NavigationAgent3D {
    target_position: Vector3;
    current_position: Vector3;
    max_speed: number;
    radius: number;
    avoidance_enabled: boolean;
    set_target_position(target: Vector3): void;
    get_next_path_position(): Vector3;
    is_navigation_finished(): boolean;
    is_target_reachable(): boolean;
    distance_to_target(): number;
    set_velocity(velocity: Vector3): Vector3;
    get_safe_velocity(): Vector3;
}

export declare namespace ResourceLoader {
    function load_threaded_request(path: string, priority?: "critical" | "high" | "normal" | "background"): { ok: boolean; path: string };
    function load_threaded_get_status(path: string): "invalid" | "in_progress" | "failed" | "loaded";
    function load_threaded_get_progress(path: string): number;
    function load_threaded_get(path: string): any;
    function exists(path: string): boolean;
    function has_cached(path: string): boolean;
}

export declare namespace AudioServer {
    function get_bus_count(): number;
    function add_bus(name: string): number;
    function get_bus_index(name: string): number;
    function set_bus_volume_db(bus: string | number, db: number): void;
    function get_bus_volume_db(bus: string | number): number;
    function set_bus_mute(bus: string | number, mute: boolean): void;
    function is_bus_muted(bus: string | number): boolean;
    function add_bus_effect(bus: string | number, effectClass: string): void;
    function play_stream(path: string, bus?: string, volumeDb?: number, pitchScale?: number): number;
    function play_3d(path: string, position: Vector3, bus?: string, volumeDb?: number): number;
}

export declare function rpc(method: string, ...args: any[]): boolean;
export declare function rpc_id(peerId: number, method: string, ...args: any[]): boolean;

export declare class MultiplayerSynchronizer {
    replication_interval: number;
    delta_interval: number;
    add_property(property: string, mode?: "never" | "always" | "on_change"): void;
    set_visibility_for(peerId: number, visible: boolean): void;
    get_visibility_for(peerId: number): boolean;
    capture_delta(state?: Record<string, any>): { sync_id: number; tick: number; changed_mask: number; properties: Record<string, any> };
    apply_delta(packet: Record<string, any>): number;
}
"#
    .to_owned()
}

// ============================================================================
// Small Math & IrValue Conversion Helpers
// ============================================================================

fn val_to_f64(v: &IrValue) -> Option<f64> {
    match v {
        IrValue::F64(f) => Some(*f),
        IrValue::I64(i) => Some(*i as f64),
        _ => None,
    }
}

fn val_to_f32(v: &IrValue) -> Option<f32> {
    val_to_f64(v).map(|f| f as f32)
}

fn val_to_i64(v: &IrValue) -> Option<i64> {
    match v {
        IrValue::I64(i) => Some(*i),
        IrValue::F64(f) => Some(*f as i64),
        _ => None,
    }
}

fn val_to_bool(v: &IrValue) -> Option<bool> {
    match v {
        IrValue::Bool(b) => Some(*b),
        IrValue::I64(i) => Some(*i != 0),
        _ => None,
    }
}

fn val_to_str(v: &IrValue) -> Option<&str> {
    match v {
        IrValue::String(s) | IrValue::ResourcePath(s) | IrValue::NodePath(s) => Some(s.as_str()),
        _ => None,
    }
}

fn val_to_vec2(v: &IrValue) -> Option<[f32; 2]> {
    match v {
        IrValue::Vec2(arr) => Some(*arr),
        IrValue::Array(arr) if arr.len() >= 2 => Some([val_to_f32(&arr[0])?, val_to_f32(&arr[1])?]),
        _ => None,
    }
}

fn val_to_vec3(v: &IrValue) -> Option<[f32; 3]> {
    match v {
        IrValue::Vec3(arr) => Some(*arr),
        IrValue::Array(arr) if arr.len() >= 3 => Some([
            val_to_f32(&arr[0])?,
            val_to_f32(&arr[1])?,
            val_to_f32(&arr[2])?,
        ]),
        _ => None,
    }
}

fn val_to_usize(v: &IrValue) -> Option<usize> {
    val_to_i64(v).and_then(|i| usize::try_from(i).ok())
}

fn arg_str<'a>(args: &'a [IrValue], idx: usize, err: &str) -> Result<&'a str, String> {
    args.get(idx)
        .and_then(val_to_str)
        .ok_or_else(|| err.to_owned())
}

fn arg_vec3(args: &[IrValue], idx: usize, err: &str) -> Result<[f32; 3], String> {
    args.get(idx)
        .and_then(val_to_vec3)
        .ok_or_else(|| err.to_owned())
}

fn arg_usize(args: &[IrValue], idx: usize, err: &str) -> Result<usize, String> {
    args.get(idx)
        .and_then(val_to_usize)
        .ok_or_else(|| err.to_owned())
}

fn val_to_u64_list(v: &IrValue) -> Vec<u64> {
    let IrValue::Array(items) = v else {
        return Vec::new();
    };
    items
        .iter()
        .filter_map(val_to_i64)
        .filter_map(|i| u64::try_from(i).ok())
        .collect()
}

fn v3_add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn v3_sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn v3_scale(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn v3_dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn v3_len(a: [f32; 3]) -> f32 {
    v3_dot(a, a).sqrt()
}

fn v3_normalize_or(a: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let len = v3_len(a);
    if len > 1e-6 {
        v3_scale(a, 1.0 / len)
    } else {
        fallback
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ts_eval::QuickJsComponentRunner;
    use foreplay_ir::{IrNode, NodeId};

    fn make_node(name: &str, class_name: &str) -> IrNode {
        let mut properties = BTreeMap::new();
        properties.insert("position".to_owned(), IrValue::Vec3([0.0, 0.0, 0.0]));
        properties.insert("velocity".to_owned(), IrValue::Vec3([0.0, 0.0, 0.0]));
        properties.insert("health".to_owned(), IrValue::I64(100));
        properties.insert("speed".to_owned(), IrValue::F64(0.0));
        IrNode {
            id: NodeId::new(1, 1).expect("non-zero generation"),
            name: name.to_owned(),
            class_name: class_name.to_owned(),
            parent: None,
            instance_scene: None,
            properties,
            groups: vec!["actors".to_owned()],
        }
    }

    #[test]
    fn ts_tween_curve3d_and_fast_noise_bindings_work_end_to_end() {
        let ts = r#"
export class ProceduralMover {
    callback_count: number = 0;

    onTweenFinished() {
        this.callback_count += 1;
        node.tween_done = true;
    }

    runProcedural(node: IrNode) {
        // 1. Chained Tween with cubic ease-out, parallel property, interval, and callback
        let tw = create_tween();
        tw.tween_property("speed", 100.0, 1.0).set_trans("cubic").set_ease("out");
        tw.parallel().tween_property("position", Vector3(10.0, 20.0, 30.0), 1.0).set_trans("linear");
        tw.chain().tween_callback("onTweenFinished");

        tw.step(0.5);
        node.mid_speed = node.speed;
        node.mid_pos = node.position;

        tw.step(0.5);
        node.end_speed = node.speed;
        node.end_running = tw.is_running();

        // 2. Curve3D arc-length baking, sampling & frame evaluation
        let curve = new Curve3D();
        curve.add_point(Vector3(0.0, 0.0, 0.0), Vector3(0.0, 0.0, 0.0), Vector3(0.0, 0.0, 5.0));
        curve.add_point(Vector3(10.0, 0.0, 10.0), Vector3(-5.0, 0.0, 0.0), Vector3(0.0, 0.0, 0.0));
        let len = curve.get_baked_length();
        node.curve_len = len;
        node.curve_mid = curve.sample_baked(len * 0.5, true);
        let frame = curve.sample_baked_with_rotation(len * 0.5, false);
        node.curve_forward = frame.forward;
        node.curve_closest_off = curve.get_closest_offset(Vector3(10.0, 0.0, 10.0));

        // 3. FastNoiseLite 2D & 3D deterministic evaluation across seeds & types
        let noise = new FastNoiseLite();
        noise.seed = 1337;
        noise.frequency = 0.05;
        let n2a = noise.get_noise_2d(12.5, -4.25);
        let n2b = noise.get_noise_2d(12.5, -4.25);
        let n3 = noise.get_noise_3d(3.0, 4.0, 5.0);
        noise.set_noise_type("cellular");
        let n_cell = noise.get_noise_2d(12.5, -4.25);
        noise.seed = 42;
        noise.set_noise_type("simplex");
        let n2_other = noise.get_noise_2d(12.5, -4.25);

        node.noise_eq = n2a === n2b;
        node.noise_diff = n2a !== n2_other;
        node.noise_2d = n2a;
        node.noise_3d = n3;
        node.noise_cell = n_cell;
    }
}
"#;
        let mut runner = QuickJsComponentRunner::from_source("procedural", ts).unwrap();
        let mut node = make_node("Mover", "Node3D");
        runner.call_method("runProcedural", &mut node, &[]).unwrap();

        // Cubic ease-out at t=0.5 is 1 - (0.5)^3 = 0.875 -> 87.5!
        let mid_speed = match node.properties.get("mid_speed") {
            Some(IrValue::F64(v)) => *v,
            other => panic!("expected mid_speed f64, got {other:?}"),
        };
        assert!((mid_speed - 87.5).abs() < 1e-6, "got {mid_speed}");
        assert_eq!(
            node.properties.get("mid_pos"),
            Some(&IrValue::Vec3([5.0, 10.0, 15.0]))
        );
        assert_eq!(node.properties.get("end_speed"), Some(&IrValue::F64(100.0)));
        assert_eq!(
            node.properties.get("end_running"),
            Some(&IrValue::Bool(false))
        );
        assert_eq!(
            node.properties.get("tween_done"),
            Some(&IrValue::Bool(true))
        );
        assert_eq!(
            runner.instance_state.get("callback_count"),
            Some(&IrValue::I64(1))
        );

        // Curve3D checks: curved arc from (0,0,0) to (10,0,10) is strictly longer than chord sqrt(200) ~ 14.142
        let curve_len = match node.properties.get("curve_len") {
            Some(IrValue::F64(v)) => *v,
            other => panic!("expected curve_len, got {other:?}"),
        };
        assert!(
            curve_len > 14.2 && curve_len < 17.0,
            "unexpected curve length {curve_len}"
        );
        if let Some(IrValue::Vec3(fwd)) = node.properties.get("curve_forward") {
            let fwd_len = v3_len(*fwd);
            assert!(
                (fwd_len - 1.0).abs() < 1e-4,
                "forward not unit length: {fwd:?}"
            );
        } else {
            panic!("expected curve_forward Vec3");
        }
        let closest = match node.properties.get("curve_closest_off") {
            Some(IrValue::F64(v)) => *v,
            other => panic!("expected closest_off, got {other:?}"),
        };
        assert!((closest - curve_len).abs() < 0.05);

        // FastNoiseLite checks
        assert_eq!(node.properties.get("noise_eq"), Some(&IrValue::Bool(true)));
        assert_eq!(
            node.properties.get("noise_diff"),
            Some(&IrValue::Bool(true))
        );
        for key in ["noise_2d", "noise_3d", "noise_cell"] {
            let v = match node.properties.get(key) {
                Some(IrValue::F64(f)) => *f,
                other => panic!("expected {key} f64, got {other:?}"),
            };
            assert!(v.is_finite() && (-1.0..=1.0).contains(&v), "{key}={v}");
        }
    }

    #[test]
    fn ts_physics_direct_space_state_and_character_body_bindings() {
        let ts = r#"
export class PhysicsActor {
    stepCharacter(node: IrNode, dt: number) {
        // 1. Raycast via singleton and via get_world_3d().direct_space_state
        let hit1 = PhysicsDirectSpaceState3D.intersect_ray(Vector3(0.0, 5.0, 0.0), Vector3(0.0, -5.0, 0.0));
        node.floor_hit_name = hit1.collider;
        node.floor_hit_y = hit1.position.y;
        node.floor_hit_dist = hit1.distance;

        let space = get_world_3d().direct_space_state;
        let hit2 = space.intersect_ray({
            from: Vector3(0.0, 1.0, 0.0),
            to: Vector3(10.0, 1.0, 0.0),
            collision_mask: 2,
            exclude: []
        });
        node.wall_hit_name = hit2.collider;
        node.wall_hit_nx = hit2.normal.x;

        // Excluded layer misses cleanly
        let miss = space.intersect_ray(Vector3(0.0, 1.0, 0.0), Vector3(10.0, 1.0, 0.0), 4);
        node.layer_miss = miss === null;

        // 2. Drive node directly with move_and_slide(dt) onto moving floor
        node.velocity = Vector3(0.0, -10.0, 0.0);
        let collided = node.move_and_slide(dt);
        node.did_collide = collided;
        node.grounded = node.is_on_floor();

        // Next frame grounded carries moving platform velocity (+4 m/s X)
        node.velocity = Vector3(0.0, -1.0, 0.0);
        node.move_and_slide(dt);

        // 3. Standalone CharacterBody3D handle hitting wall
        let body = new CharacterBody3D(Vector3(3.2, 1.0, 0.0));
        body.velocity = Vector3(10.0, 0.0, 0.0);
        body.move_and_slide(0.2);
        node.standalone_wall = body.is_on_wall();
        node.standalone_vx = body.velocity.x;
    }
}
"#;
        let mut host = GodotTsHost::new();
        let floor_id = host
            .physics_world
            .add_plane("MovingFloor", [0.0, 1.0, 0.0], 0.0, 1);
        host.physics_world
            .set_collider_velocity(floor_id, [4.0, 0.0, 0.0]);
        host.physics_world
            .add_aabb("EastWall", [4.0, -2.0, -5.0], [5.0, 5.0, 5.0], 2);

        let mut runner = QuickJsComponentRunner::from_source("physics_actor", ts)
            .unwrap()
            .with_host(host);
        let mut node = make_node("Skater", "CharacterBody3D");
        node.properties
            .insert("position".to_owned(), IrValue::Vec3([0.0, 1.2, 0.0]));

        runner
            .call_method("stepCharacter", &mut node, &[IrValue::F64(0.1)])
            .unwrap();

        assert_eq!(
            node.properties.get("floor_hit_name"),
            Some(&IrValue::String("MovingFloor".into()))
        );
        assert_eq!(node.properties.get("floor_hit_y"), Some(&IrValue::F64(0.0)));
        assert_eq!(
            node.properties.get("floor_hit_dist"),
            Some(&IrValue::F64(5.0))
        );
        assert_eq!(
            node.properties.get("wall_hit_name"),
            Some(&IrValue::String("EastWall".into()))
        );
        assert_eq!(
            node.properties.get("wall_hit_nx"),
            Some(&IrValue::F64(-1.0))
        );
        assert_eq!(
            node.properties.get("layer_miss"),
            Some(&IrValue::Bool(true))
        );
        assert_eq!(
            node.properties.get("did_collide"),
            Some(&IrValue::Bool(true))
        );
        assert_eq!(node.properties.get("grounded"), Some(&IrValue::Bool(true)));
        // Carried +4.0 * 0.1 = +0.4 on X by moving platform!
        if let Some(IrValue::Vec3(pos)) = node.properties.get("position") {
            assert!(
                (pos[0] - 0.4).abs() < 1e-3,
                "expected platform carry X=0.4, got {pos:?}"
            );
            assert!(
                pos[1] >= 0.89,
                "expected feet resting on floor y=0, center>=0.9, got {pos:?}"
            );
        } else {
            panic!("expected Vec3 position");
        }
        assert_eq!(
            node.properties.get("standalone_wall"),
            Some(&IrValue::Bool(true))
        );
        assert_eq!(
            node.properties.get("standalone_vx"),
            Some(&IrValue::F64(0.0))
        );
    }

    #[test]
    fn ts_navigation_resource_loader_audio_and_multiplayer_rpc_sync_bindings() {
        let ts = r#"
export class FullStackAgent {
    damage_events: number = 0;

    @rpc("authority", "call_local", "reliable")
    applyDamage(amount: number) {
        this.damage_events += 1;
        node.health -= amount;
    }

    @rpc("any_peer", "unreliable_ordered", 2)
    pingEmote(tag: string) {
        node.last_emote = tag;
    }

    runAll(node: IrNode) {
        // 1. NavigationAgent3D pathing around obstacle + peer avoidance
        let peer = new NavigationAgent3D();
        peer.set_current_position(Vector3(0.8, 0.0, 0.0));

        let agent = new NavigationAgent3D();
        agent.set_current_position(Vector3(0.0, 0.0, 0.0));
        agent.set_target_position(Vector3(10.0, 0.0, 0.0));
        node.nav_reachable = agent.is_target_reachable();
        node.nav_finished = agent.is_navigation_finished();
        node.nav_dist = agent.distance_to_target();
        let path = agent.get_current_navigation_path();
        node.nav_wp_count = path.length;
        node.nav_next = agent.get_next_path_position();
        let safe_v = agent.set_velocity(Vector3(5.0, 0.0, 0.0));
        node.safe_vx = safe_v.x;

        // 2. ResourceLoader threaded request, status & retrieval (testing "res://..." string preservation!)
        ResourceLoader.load_threaded_request("res://levels/plaza.json", "critical");
        node.res_status = ResourceLoader.load_threaded_get_status("res://levels/plaza.json");
        node.res_progress = ResourceLoader.load_threaded_get_progress("res://levels/plaza.json");
        let loaded = ResourceLoader.load_threaded_get("res://levels/plaza.json");
        node.res_title = loaded.title;
        node.res_dep_cached = ResourceLoader.has_cached("res://textures/concrete.bin");

        // Cyclic resource fails cleanly
        ResourceLoader.load_threaded_request("res://cyc/a.json", "high");
        node.cyc_status = ResourceLoader.load_threaded_get_status("res://cyc/a.json");

        // 3. AudioServer buses, effects & 3D spatial playback
        let sfx_idx = AudioServer.add_bus("SFX");
        AudioServer.set_bus_volume_db("SFX", -6.0);
        AudioServer.add_bus_effect("SFX", "AudioEffectReverb");
        node.sfx_bus_idx = sfx_idx;
        node.sfx_vol = AudioServer.get_bus_volume_db("SFX");
        node.sfx_effects = AudioServer.get_bus_effect_count("SFX");
        node.voice_id = AudioServer.play_3d("res://audio/ollie.wav", Vector3(2.0, 1.0, -3.0), "SFX", -3.0);

        // 4. @rpc authority dispatch + call_local execution
        let ran_local = rpc("applyDamage", 30);
        node.rpc_ran_local = ran_local;
        rpc_id(2, "pingEmote", "wave");

        // 5. MultiplayerSynchronizer bitmask delta tracking & visibility filtering
        let sync = new MultiplayerSynchronizer();
        sync.add_property("position", "always");
        sync.add_property("health", "on_change");
        sync.add_property("secret", "never");
        sync.set_visibility_for(2, true);
        sync.set_visibility_for(3, false);
        node.peer3_vis = sync.get_visibility_for(3);

        node.secret = 999;
        let pkt1 = sync.capture_delta();
        node.mask1 = pkt1.changed_mask;

        // Tick 2 without changing health: only bit 0 ("position" Always) fires!
        let pkt2 = sync.capture_delta();
        node.mask2 = pkt2.changed_mask;
    }
}
"#;
        let mut host = GodotTsHost::new();
        // Blocking wall between (0,0,0) and (10,0,0) at x in [4, 6], z in [-2, 2]
        host.nav_world
            .add_obstacle([4.0, -1.0, -2.0], [6.0, 3.0, 2.0], 1);

        // Register virtual resources (with dependency + a 2-node cycle)
        let mut plaza = BTreeMap::new();
        plaza.insert(
            "title".to_owned(),
            IrValue::String("SanVanelonaPlaza".into()),
        );
        host.resource_loader
            .register_virtual(
                "res://textures/concrete.bin",
                IrValue::String("tex_ok".into()),
                vec![],
            )
            .unwrap();
        host.resource_loader
            .register_virtual(
                "res://levels/plaza.json",
                IrValue::Map(plaza),
                vec!["res://textures/concrete.bin".into()],
            )
            .unwrap();
        host.resource_loader
            .register_virtual(
                "res://cyc/a.json",
                IrValue::Nil,
                vec!["res://cyc/b.json".into()],
            )
            .unwrap();
        host.resource_loader
            .register_virtual(
                "res://cyc/b.json",
                IrValue::Nil,
                vec!["res://cyc/a.json".into()],
            )
            .unwrap();

        let mut runner = QuickJsComponentRunner::from_source("fullstack", ts)
            .unwrap()
            .with_host(host);

        // Verify @rpc decorators parsed cleanly onto JsFunction metadata
        let rpcs = runner.rpc_configs();
        assert_eq!(
            rpcs.get("applyDamage"),
            Some(&TsRpcConfig {
                mode: TsRpcMode::Authority,
                transfer_mode: TsRpcTransferMode::Reliable,
                call_local: true,
                channel: 0,
            })
        );
        assert_eq!(
            rpcs.get("pingEmote"),
            Some(&TsRpcConfig {
                mode: TsRpcMode::AnyPeer,
                transfer_mode: TsRpcTransferMode::UnreliableOrdered,
                call_local: false,
                channel: 2,
            })
        );

        let mut node = make_node("Agent", "CharacterBody3D");
        runner.call_method("runAll", &mut node, &[]).unwrap();

        // Navigation assertions
        assert_eq!(
            node.properties.get("nav_reachable"),
            Some(&IrValue::Bool(true))
        );
        assert_eq!(
            node.properties.get("nav_finished"),
            Some(&IrValue::Bool(false))
        );
        assert_eq!(node.properties.get("nav_dist"), Some(&IrValue::F64(10.0)));
        let wp_count = match node.properties.get("nav_wp_count") {
            Some(IrValue::I64(c)) => *c,
            other => panic!("expected nav_wp_count, got {other:?}"),
        };
        assert!(
            wp_count >= 3,
            "expected detour around obstacle (>=3 waypoints), got {wp_count}"
        );
        // Avoidance pushed agent back from peer sitting at x=+0.8
        let safe_vx = match node.properties.get("safe_vx") {
            Some(IrValue::F64(v)) => *v,
            other => panic!("expected safe_vx, got {other:?}"),
        };
        assert!(
            safe_vx < 5.0,
            "expected avoidance to reduce +X velocity toward peer, got {safe_vx}"
        );

        // ResourceLoader assertions
        assert_eq!(
            node.properties.get("res_status"),
            Some(&IrValue::String("loaded".into()))
        );
        assert_eq!(
            node.properties.get("res_progress"),
            Some(&IrValue::F64(1.0))
        );
        assert_eq!(
            node.properties.get("res_title"),
            Some(&IrValue::String("SanVanelonaPlaza".into()))
        );
        assert_eq!(
            node.properties.get("res_dep_cached"),
            Some(&IrValue::Bool(true))
        );
        assert_eq!(
            node.properties.get("cyc_status"),
            Some(&IrValue::String("failed".into()))
        );

        // AudioServer assertions
        assert_eq!(node.properties.get("sfx_bus_idx"), Some(&IrValue::I64(1)));
        assert_eq!(node.properties.get("sfx_vol"), Some(&IrValue::F64(-6.0)));
        assert_eq!(node.properties.get("sfx_effects"), Some(&IrValue::I64(1)));
        assert_eq!(node.properties.get("voice_id"), Some(&IrValue::I64(1)));
        assert_eq!(runner.host().audio_server.playbacks.len(), 1);
        assert_eq!(
            runner.host().audio_server.playbacks[0].position_3d,
            Some([2.0, 1.0, -3.0])
        );

        // @rpc assertions: call_local ran `applyDamage(30)` reducing health 100 -> 70
        assert_eq!(
            node.properties.get("rpc_ran_local"),
            Some(&IrValue::Bool(true))
        );
        assert_eq!(node.properties.get("health"), Some(&IrValue::I64(70)));
        assert_eq!(
            runner.instance_state.get("damage_events"),
            Some(&IrValue::I64(1))
        );
        assert_eq!(runner.host().multiplayer.rpc_outbox.len(), 2);

        // Non-authority peer must be rejected when calling an `Authority`-only @rpc!
        runner.host_mut().multiplayer.local_peer_id = 7;
        let denied = runner.host_mut().multiplayer.dispatch_rpc(
            TARGET_PEER_BROADCAST,
            "applyDamage",
            vec![IrValue::I64(10)],
        );
        assert!(denied.is_err());
        // But `AnyPeer` @rpc succeeds for peer 7!
        assert!(
            runner
                .host_mut()
                .multiplayer
                .dispatch_rpc(
                    SERVER_PEER_ID,
                    "pingEmote",
                    vec![IrValue::String("hi".into())]
                )
                .is_ok()
        );

        // MultiplayerSynchronizer bitmask delta assertions
        assert_eq!(
            node.properties.get("peer3_vis"),
            Some(&IrValue::Bool(false))
        );
        // Tick 1: bit 0 (position Always) + bit 1 (health OnChange) = 0b11 = 3 ("secret" Never omitted!)
        assert_eq!(node.properties.get("mask1"), Some(&IrValue::I64(0b11)));
        // Tick 2: health unchanged -> only bit 0 (position Always) = 0b01 = 1!
        assert_eq!(node.properties.get("mask2"), Some(&IrValue::I64(0b01)));
        assert_eq!(runner.host().multiplayer.sync_packets.len(), 2);
        assert!(
            !runner.host().multiplayer.sync_packets[0]
                .properties
                .contains_key("secret")
        );
    }

    #[test]
    fn ambient_d_ts_covers_all_godot_ts_apis() {
        let dts = generate_godot_ts_ambient_d_ts();
        for symbol in [
            "create_tween",
            "class Tween",
            "class Curve3D",
            "sample_baked",
            "class FastNoiseLite",
            "get_noise_2d",
            "get_noise_3d",
            "PhysicsDirectSpaceState3D",
            "intersect_ray",
            "class CharacterBody3D",
            "move_and_slide",
            "class NavigationAgent3D",
            "namespace ResourceLoader",
            "load_threaded_request",
            "namespace AudioServer",
            "function rpc(",
            "class MultiplayerSynchronizer",
        ] {
            assert!(dts.contains(symbol), "ambient .d.ts missing `{symbol}`");
        }
    }

    #[test]
    fn ts_curve3d_noise_and_easing_match_canonical_foreplay_ir_bit_for_bit() {
        // Curve3D delegation parity + Bishop frame orthonormality
        let mut ts_c = TsCurve3D::new(1);
        let mut ir_c = IrCurve3D::new();
        ts_c.set_bake_interval(0.15);
        ir_c.set_bake_interval(0.15);
        for (pos, ih, oh) in [
            ([0.0, 0.0, 0.0], [0.0; 3], [0.0, 2.0, 0.0]),
            ([0.0, 4.0, -4.0], [0.0, 0.0, 2.0], [0.0, 0.0, -2.0]),
            ([0.0, 4.0, -10.0], [0.0; 3], [0.0; 3]),
        ] {
            ts_c.add_point(pos, ih, oh, None);
            ir_c.add_point(pos, ih, oh, 0.0);
        }
        assert_eq!(ts_c.get_baked_length(), ir_c.get_baked_length());
        let mid = ts_c.get_baked_length() * 0.5;
        assert_eq!(ts_c.sample_baked(mid, true), ir_c.sample_baked(mid, true));
        let ts_f = ts_c.sample_baked_with_rotation(mid, false);
        let ir_f = ir_c.sample_baked_with_rotation(mid, false, true);
        assert_eq!(ts_f.position, ir_f.position);
        assert_eq!(ts_f.forward, ir_f.forward);
        assert_eq!(ts_f.up, ir_f.up);
        assert_eq!(ts_f.right, ir_f.right);

        // FastNoiseLite delegation parity across all noise & fractal variants
        for (ts_nt, ir_nt) in [
            (TsNoiseType::Simplex, IrNoiseType::OpenSimplex2),
            (TsNoiseType::Perlin, IrNoiseType::Perlin),
            (TsNoiseType::Cellular, IrNoiseType::Cellular),
            (TsNoiseType::Value, IrNoiseType::Value),
        ] {
            for (ts_ft, ir_ft) in [
                (TsFractalType::None, IrFractalType::None),
                (TsFractalType::Fbm, IrFractalType::Fbm),
                (TsFractalType::Ridged, IrFractalType::Ridged),
                (TsFractalType::PingPong, IrFractalType::PingPong),
            ] {
                let mut ts_n = TsFastNoiseLite::new(1);
                ts_n.seed = 77;
                ts_n.frequency = 0.03;
                ts_n.noise_type = ts_nt;
                ts_n.fractal_type = ts_ft;
                ts_n.fractal_octaves = 4;

                let mut ir_n = IrFastNoiseLite::new(77);
                ir_n.frequency = 0.03;
                ir_n.noise_type = ir_nt;
                ir_n.fractal_type = ir_ft;
                ir_n.fractal_octaves = 4;

                assert_eq!(
                    ts_n.get_noise_2d(12.5, -7.25),
                    f64::from(ir_n.get_noise_2d(12.5, -7.25))
                );
                assert_eq!(
                    ts_n.get_noise_3d(1.5, -2.5, 3.5),
                    f64::from(ir_n.get_noise_3d(1.5, -2.5, 3.5))
                );
            }
        }

        // Easing delegation parity
        assert_eq!(
            evaluate_ts_ease(TsTransitionType::Bounce, TsEaseType::Out, 0.37),
            evaluate_easing(EasingTransition::Bounce, EasingDirection::Out, 0.37)
        );
    }
}
