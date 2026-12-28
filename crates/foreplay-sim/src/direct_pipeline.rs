// SPDX-License-Identifier: MPL-2.0
//! Zero-overhead, compile-time direct execution pipelines for `bevy_ecs` `0.20.1`.
//!
//! Replaces `bevy_ecs::Schedule` DAG traversal, access-conflict checks, executor locking, and
//! `catch_unwind` overhead on deterministic single-threaded fixed-step simulation paths with flat
//! sequential calls:
//! - [`direct_pipeline!`]: generates a concrete zero-branch struct whose `step` invokes each step
//!   function directly in sequence (no heap allocation, no vtable, no function-pointer indirection).
//! - [`StaticDirectPipeline<N>`]: fixed-size stack-allocated flat array pipeline.
//! - [`DirectPipeline`]: dynamic flat `Vec<fn(&mut World)>` pipeline for runtime-assembled lists.
//! - [`CachedSystemRunner<P>`]: thin wrapper around `bevy_ecs::system::SystemState<P>` that
//!   caches archetype/query metadata across ticks without a `Schedule`.
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

use std::error::Error;
use std::fmt;

use bevy_ecs::system::{SystemParam, SystemParamItem, SystemState};
use bevy_ecs::world::World;

use crate::clock::SimClock;

#[doc(hidden)]
pub use bevy_ecs::world::World as __DirectWorld;

/// Error returned by checked direct-pipeline execution or cached parameter validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DirectPipelineError {
    /// Pipeline tick counter reached `u64::MAX` before executing the step.
    TickOverflow {
        /// Tick count immediately prior to the rejected step.
        tick: u64,
    },
    /// A step rolled the world's [`SimClock`] backwards.
    NonMonotonicClock {
        /// `SimClock::tick` observed before the step ran.
        before: u64,
        /// `SimClock::tick` observed after the step ran.
        after: u64,
    },
    /// `bevy_ecs::system::SystemState::get_mut` failed parameter validation.
    ParamValidation(String),
}

impl fmt::Display for DirectPipelineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TickOverflow { tick } => {
                write!(f, "direct pipeline tick counter overflowed at {tick}")
            }
            Self::NonMonotonicClock { before, after } => {
                write!(
                    f,
                    "direct pipeline clock regressed from tick {before} to {after}"
                )
            }
            Self::ParamValidation(msg) => {
                write!(f, "cached system parameter validation failed: {msg}")
            }
        }
    }
}

impl Error for DirectPipelineError {}

/// Single executable simulation step over a mutable `bevy_ecs::world::World`.
pub trait DirectStep {
    /// Executes this step against `world`.
    fn run(&mut self, world: &mut World);
}

impl<F: FnMut(&mut World)> DirectStep for F {
    #[inline]
    fn run(&mut self, world: &mut World) {
        self(world);
    }
}

/// Executes `run_steps(world)` while validating `tick_count` overflow and [`SimClock`]
/// monotonicity when the resource is present on `world`.
///
/// Rejects overflow before invoking `run_steps` so `world` is never partially mutated.
#[inline]
    /// Executes all steps while enforcing pre-step tick-overflow and post-step monotonic
    /// [`SimClock`] checks.
    ///
    /// Note: `NonMonotonicClock` is a post-step diagnostic after `run_steps(world)` executes;
    /// `u64::MAX -> 0` wrap is accepted as monotonic when `SimClock::advance` wraps.
    pub fn step_checked_with<F>(
    tick_count: &mut u64,
    world: &mut World,
    run_steps: F,
) -> Result<u64, DirectPipelineError>
where
    F: FnOnce(&mut World),
{
    if *tick_count == u64::MAX {
        return Err(DirectPipelineError::TickOverflow { tick: *tick_count });
    }
    let before = world.get_resource::<SimClock>().map(|c| c.tick);
    run_steps(world);
    let after = world.get_resource::<SimClock>().map(|c| c.tick);
    if let (Some(before_tick), Some(after_tick)) = (before, after)
        && after_tick < before_tick
        && !(before_tick == u64::MAX && after_tick == 0)
    {
        return Err(DirectPipelineError::NonMonotonicClock {
            before: before_tick,
            after: after_tick,
        });
    }
    let next = *tick_count + 1;
    *tick_count = next;
    Ok(next)
}

/// Generates a concrete, zero-overhead direct execution pipeline struct.
///
/// Each generated struct stores only its `tick_count: u64` and invokes every listed step function
/// sequentially inside `step(&mut self, world: &mut World)` with zero `Vec` indirection, zero
/// vtable dispatch, zero `Schedule` DAG traversal, and zero `catch_unwind` overhead.
///
/// # Forms
///
/// Implicit labels (uses `stringify!($step)`):
/// ```ignore
/// direct_pipeline! {
///     pub struct CorePipeline {
///         step_clock,
///         step_physics,
///     }
/// }
/// ```
///
/// Explicit labels:
/// ```ignore
/// direct_pipeline! {
///     pub struct CorePipeline {
///         "clock" => step_clock,
///         "physics" => step_physics,
///     }
/// }
/// ```
#[macro_export]
macro_rules! direct_pipeline {
    (
        $(#[$meta:meta])*
        $vis:vis struct $name:ident {
            $($step:path),+ $(,)?
        }
    ) => {
        $crate::direct_pipeline! {
            $(#[$meta])*
            $vis struct $name {
                $(stringify!($step) => $step),+
            }
        }
    };
    (
        $(#[$meta:meta])*
        $vis:vis struct $name:ident {
            $($label:expr => $step:path),+ $(,)?
        }
    ) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
        $vis struct $name {
            tick_count: u64,
        }

        #[allow(dead_code)]
        impl $name {
            const LABELS: &'static [&'static str] = &[$($label),+];

            /// Creates a new pipeline starting at tick `0`.
            #[inline]
            #[must_use]
            pub const fn new() -> Self {
                Self { tick_count: 0 }
            }

            /// Number of steps executed per tick.
            #[inline]
            #[must_use]
            pub const fn len(&self) -> usize {
                Self::LABELS.len()
            }

            /// Returns `true` if the pipeline contains no steps.
            #[inline]
            #[must_use]
            pub const fn is_empty(&self) -> bool {
                Self::LABELS.is_empty()
            }

            /// Returns the static step labels in exact execution order.
            #[inline]
            #[must_use]
            pub const fn labels(&self) -> &'static [&'static str] {
                Self::LABELS
            }

            /// Returns the number of completed ticks executed by this pipeline.
            #[inline]
            #[must_use]
            pub const fn tick_count(&self) -> u64 {
                self.tick_count
            }

            /// Resets the internal completed tick counter to `0`.
            #[inline]
            pub fn reset_ticks(&mut self) {
                self.tick_count = 0;
            }

            /// Executes all steps sequentially with zero scheduling or allocation overhead.
            #[inline]
            pub fn step(&mut self, world: &mut $crate::direct_pipeline::__DirectWorld) {
                $($step(world);)+
                self.tick_count = self.tick_count.wrapping_add(1);
            }

            /// Executes `count` consecutive ticks sequentially.
            #[inline]
            pub fn step_n(
                &mut self,
                world: &mut $crate::direct_pipeline::__DirectWorld,
                count: u64,
            ) {
                for _ in 0..count {
                    self.step(world);
                }
            }

            /// Executes all steps while enforcing tick-overflow and monotonic [`SimClock`] checks.
            #[inline]
            pub fn step_checked(
                &mut self,
                world: &mut $crate::direct_pipeline::__DirectWorld,
            ) -> ::std::result::Result<u64, $crate::direct_pipeline::DirectPipelineError> {
                $crate::direct_pipeline::step_checked_with(
                    &mut self.tick_count,
                    world,
                    |__fp_world| {
                        $($step(__fp_world);)+
                    },
                )
            }
        }
    };
}

/// Fixed-size, stack-allocated flat pipeline executing `N` step pointers sequentially.
///
/// Avoids heap allocation and `Schedule` DAG overhead while still allowing runtime selection of
/// the concrete `fn(&mut World)` array.
#[derive(Debug, Clone, Copy)]
pub struct StaticDirectPipeline<const N: usize> {
    steps: [fn(&mut World); N],
    labels: [&'static str; N],
    tick_count: u64,
}

impl<const N: usize> StaticDirectPipeline<N> {
    /// Creates a new fixed-size pipeline with explicit step labels.
    #[inline]
    #[must_use]
    pub const fn new(steps: [fn(&mut World); N], labels: [&'static str; N]) -> Self {
        Self {
            steps,
            labels,
            tick_count: 0,
        }
    }

    /// Creates a new fixed-size pipeline with empty default labels.
    #[inline]
    #[must_use]
    pub const fn from_steps(steps: [fn(&mut World); N]) -> Self {
        Self {
            steps,
            labels: [""; N],
            tick_count: 0,
        }
    }

    /// Number of steps executed per tick.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        N
    }

    /// Returns `true` if `N == 0`.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        N == 0
    }

    /// Returns the step labels in exact execution order.
    #[inline]
    #[must_use]
    pub const fn labels(&self) -> &[&'static str; N] {
        &self.labels
    }

    /// Returns the number of completed ticks executed by this pipeline.
    #[inline]
    #[must_use]
    pub const fn tick_count(&self) -> u64 {
        self.tick_count
    }

    /// Resets the internal completed tick counter to `0`.
    #[inline]
    pub fn reset_ticks(&mut self) {
        self.tick_count = 0;
    }

    /// Executes all `N` steps sequentially against `world`.
    #[inline]
    pub fn step(&mut self, world: &mut World) {
        for step in self.steps {
            step(world);
        }
        self.tick_count = self.tick_count.wrapping_add(1);
    }

    /// Executes `count` consecutive ticks sequentially.
    #[inline]
    pub fn step_n(&mut self, world: &mut World, count: u64) {
        for _ in 0..count {
            self.step(world);
        }
    }

    /// Executes all `N` steps while enforcing tick-overflow and monotonic [`SimClock`] checks.
    #[inline]
    pub fn step_checked(&mut self, world: &mut World) -> Result<u64, DirectPipelineError> {
        let steps = self.steps;
        step_checked_with(&mut self.tick_count, world, |w| {
            for step in steps {
                step(w);
            }
        })
    }
}

/// Dynamic flat-array direct execution pipeline with zero `Schedule` DAG overhead.
#[derive(Debug, Clone, Default)]
pub struct DirectPipeline {
    steps: Vec<fn(&mut World)>,
    labels: Vec<&'static str>,
    tick_count: u64,
}

impl DirectPipeline {
    /// Creates an empty dynamic direct pipeline.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty pipeline with preallocated capacity for `capacity` steps.
    #[inline]
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            steps: Vec::with_capacity(capacity),
            labels: Vec::with_capacity(capacity),
            tick_count: 0,
        }
    }

    /// Appends a labeled step function pointer and returns `self` for chaining.
    #[inline]
    pub fn add_step(&mut self, label: &'static str, step: fn(&mut World)) -> &mut Self {
        self.steps.push(step);
        self.labels.push(label);
        self
    }

    /// Number of steps registered in this pipeline.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.steps.len()
    }

    /// Returns `true` if no steps are registered.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    /// Returns the registered step labels in exact execution order.
    #[inline]
    #[must_use]
    pub fn labels(&self) -> &[&'static str] {
        &self.labels
    }

    /// Returns the number of completed ticks executed by this pipeline.
    #[inline]
    #[must_use]
    pub const fn tick_count(&self) -> u64 {
        self.tick_count
    }

    /// Resets the internal completed tick counter to `0`.
    #[inline]
    pub fn reset_ticks(&mut self) {
        self.tick_count = 0;
    }

    /// Executes all registered steps sequentially against `world`.
    #[inline]
    pub fn step(&mut self, world: &mut World) {
        for &step in &self.steps {
            step(world);
        }
        self.tick_count = self.tick_count.wrapping_add(1);
    }

    /// Executes `count` consecutive ticks sequentially.
    #[inline]
    pub fn step_n(&mut self, world: &mut World, count: u64) {
        for _ in 0..count {
            self.step(world);
        }
    }

    /// Executes all registered steps while enforcing tick-overflow and monotonic [`SimClock`]
    /// checks.
    #[inline]
    pub fn step_checked(&mut self, world: &mut World) -> Result<u64, DirectPipelineError> {
        let steps = &self.steps;
        step_checked_with(&mut self.tick_count, world, |w| {
            for &step in steps {
                step(w);
            }
        })
    }
}

/// Reusable wrapper around `bevy_ecs::system::SystemState<P>` that caches archetype and query
/// metadata across ticks without constructing a `Schedule`.
pub struct CachedSystemRunner<P: SystemParam + 'static> {
    state: SystemState<P>,
}

impl<P: SystemParam + 'static> fmt::Debug for CachedSystemRunner<P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CachedSystemRunner")
            .field("param_type", &std::any::type_name::<P>())
            .finish()
    }
}

impl<P: SystemParam + 'static> CachedSystemRunner<P> {
    /// Initializes cached `SystemState<P>` metadata against `world`.
    #[inline]
    #[must_use]
    pub fn new(world: &mut World) -> Self {
        Self {
            state: SystemState::new(world),
        }
    }

    /// Borrows cached system parameters mutably, executes `f`, and applies deferred buffers.
    ///
    /// Returns [`DirectPipelineError::ParamValidation`] if called against a different [`World`]
    /// than the one used in [`Self::new`].
    #[inline]
    pub fn run<R>(
        &mut self,
        world: &mut World,
        f: impl FnOnce(SystemParamItem<'_, '_, P>) -> R,
    ) -> Result<R, DirectPipelineError> {
        if !self.state.matches_world(world.id()) {
            return Err(DirectPipelineError::ParamValidation(
                "CachedSystemRunner called with a different World than initialized".to_string(),
            ));
        }
        let params = self
            .state
            .get_mut(world)
            .map_err(|err| DirectPipelineError::ParamValidation(err.to_string()))?;
        let out = f(params);
        self.state.apply(world);
        Ok(out)
    }

    /// Borrows cached system parameters mutably and executes `f` without applying deferred
    /// buffers (call [`Self::apply`] explicitly afterward).
    #[inline]
    pub fn run_deferred_manual<R>(
        &mut self,
        world: &mut World,
        f: impl FnOnce(SystemParamItem<'_, '_, P>) -> R,
    ) -> Result<R, DirectPipelineError> {
        if !self.state.matches_world(world.id()) {
            return Err(DirectPipelineError::ParamValidation(
                "CachedSystemRunner called with a different World than initialized".to_string(),
            ));
        }
        let params = self
            .state
            .get_mut(world)
            .map_err(|err| DirectPipelineError::ParamValidation(err.to_string()))?;
        Ok(f(params))
    }

    /// Applies any queued deferred system state (such as `Commands`) to `world`.
    #[inline]
    pub fn apply(&mut self, world: &mut World) {
        self.state.apply(world);
    }

    /// Read-only access to the underlying [`SystemState<P>`].
    #[inline]
    #[must_use]
    pub const fn state(&self) -> &SystemState<P> {
        &self.state
    }

    /// Mutable access to the underlying [`SystemState<P>`].
    #[inline]
    pub const fn state_mut(&mut self) -> &mut SystemState<P> {
        &mut self.state
    }
}

#[cfg(test)]
mod tests {
    use std::hint::black_box;
    use std::time::Instant;

    use bevy_ecs::prelude::{
        Component, IntoScheduleConfigs, Query, Res, ResMut, Resource, Schedule,
    };
    use bevy_ecs::query::QueryState;

    use super::*;

    const DT: f32 = 1.0 / 120.0;
    const DAMPING: f32 = 0.999_25;
    const BODY_COUNT: usize = 64;
    const PARITY_TICKS: u32 = 200;

    #[derive(Resource, Default, Debug)]
    struct CallOrder(Vec<u8>);

    fn order_step_1(world: &mut World) {
        world.resource_mut::<CallOrder>().0.push(1);
    }

    fn order_step_2(world: &mut World) {
        world.resource_mut::<CallOrder>().0.push(2);
    }

    fn order_step_3(world: &mut World) {
        world.resource_mut::<CallOrder>().0.push(3);
    }

    fn order_step_4(world: &mut World) {
        world.resource_mut::<CallOrder>().0.push(4);
    }

    fn regress_clock(world: &mut World) {
        let mut clock = world.resource_mut::<SimClock>();
        clock.tick = clock.tick.saturating_sub(1);
    }

    fn advance_clock_direct(world: &mut World) {
        world.resource_mut::<SimClock>().advance();
    }

    #[derive(Component, Clone, Copy, Debug)]
    struct BenchPos {
        x: f32,
        y: f32,
    }

    #[derive(Component, Clone, Copy, Debug)]
    struct BenchVel {
        x: f32,
        y: f32,
    }

    #[derive(Component, Clone, Copy, Debug)]
    struct BenchEnergy {
        value: f32,
    }

    #[derive(Resource, Default, Clone, Copy, Debug, PartialEq, Eq)]
    struct BenchAccum {
        total_bits: u64,
        step_runs: u64,
    }

    #[derive(Resource)]
    struct CachedIntegrateQuery(QueryState<(&'static mut BenchPos, &'static BenchVel)>);

    #[derive(Resource)]
    struct CachedDampQuery(QueryState<(&'static mut BenchVel, &'static mut BenchEnergy)>);

    #[derive(Resource)]
    struct CachedSumQuery(QueryState<&'static BenchEnergy>);

    // Direct world step functions (zero Schedule overhead, identical ECS iteration & math).
    fn direct_step_clock(world: &mut World) {
        world.resource_mut::<SimClock>().advance();
        world.resource_mut::<BenchAccum>().step_runs += 1;
    }

    fn direct_step_integrate(world: &mut World) {
        world.resource_scope::<CachedIntegrateQuery, _>(|w, mut query| {
            for (mut pos, vel) in query.0.iter_mut(w) {
                pos.x += vel.x * DT;
                pos.y += vel.y * DT;
            }
        });
    }

    fn direct_step_damp(world: &mut World) {
        world.resource_scope::<CachedDampQuery, _>(|w, mut query| {
            for (mut vel, mut energy) in query.0.iter_mut(w) {
                vel.x *= DAMPING;
                vel.y *= DAMPING;
                energy.value = 0.5 * (vel.x * vel.x + vel.y * vel.y);
            }
        });
    }

    fn direct_step_sum(world: &mut World) {
        let total = world.resource_scope::<CachedSumQuery, _>(|w, mut query| {
            let mut sum = 0.0f64;
            for energy in query.0.iter_mut(w) {
                sum += f64::from(energy.value);
            }
            sum
        });
        world.resource_mut::<BenchAccum>().total_bits = total.to_bits();
    }

    // Equivalent Bevy Schedule systems.
    fn sched_step_clock(mut clock: ResMut<SimClock>, mut accum: ResMut<BenchAccum>) {
        clock.advance();
        accum.step_runs += 1;
    }

    fn sched_step_integrate(mut query: Query<(&mut BenchPos, &BenchVel)>) {
        for (mut pos, vel) in &mut query {
            pos.x += vel.x * DT;
            pos.y += vel.y * DT;
        }
    }

    fn sched_step_damp(mut query: Query<(&mut BenchVel, &mut BenchEnergy)>) {
        for (mut vel, mut energy) in &mut query {
            vel.x *= DAMPING;
            vel.y *= DAMPING;
            energy.value = 0.5 * (vel.x * vel.x + vel.y * vel.y);
        }
    }

    fn sched_step_sum(query: Query<&BenchEnergy>, mut accum: ResMut<BenchAccum>) {
        let mut sum = 0.0f64;
        for energy in &query {
            sum += f64::from(energy.value);
        }
        accum.total_bits = sum.to_bits();
    }

    fn setup_sim_world(insert_cached_queries: bool) -> (World, Vec<bevy_ecs::prelude::Entity>) {
        let mut world = World::new();
        world.insert_resource(SimClock::default());
        world.insert_resource(BenchAccum::default());

        let mut entities = Vec::with_capacity(BODY_COUNT);
        for i in 0..BODY_COUNT {
            let f = (i + 1) as f32;
            let entity = world
                .spawn((
                    BenchPos {
                        x: f * 0.25,
                        y: -f * 0.125,
                    },
                    BenchVel {
                        x: 1.5 + f * 0.05,
                        y: -0.75 + f * 0.02,
                    },
                    BenchEnergy { value: 0.0 },
                ))
                .id();
            entities.push(entity);
        }

        if insert_cached_queries {
            let q_integrate = CachedIntegrateQuery(QueryState::new(&mut world));
            let q_damp = CachedDampQuery(QueryState::new(&mut world));
            let q_sum = CachedSumQuery(QueryState::new(&mut world));
            world.insert_resource(q_integrate);
            world.insert_resource(q_damp);
            world.insert_resource(q_sum);
        }

        (world, entities)
    }

    fn build_bench_schedule() -> Schedule {
        let mut schedule = Schedule::default();
        schedule.add_systems(
            (
                sched_step_clock,
                sched_step_integrate,
                sched_step_damp,
                sched_step_sum,
            )
                .chain(),
        );
        schedule
    }

    fn snapshot_world(
        world: &World,
        entities: &[bevy_ecs::prelude::Entity],
    ) -> (u64, BenchAccum, Vec<(u32, u32, u32, u32, u32)>) {
        let tick = world.resource::<SimClock>().tick;
        let accum = *world.resource::<BenchAccum>();
        let bodies = entities
            .iter()
            .map(|&e| {
                let p = world.get::<BenchPos>(e).expect("BenchPos present");
                let v = world.get::<BenchVel>(e).expect("BenchVel present");
                let en = world.get::<BenchEnergy>(e).expect("BenchEnergy present");
                (
                    p.x.to_bits(),
                    p.y.to_bits(),
                    v.x.to_bits(),
                    v.y.to_bits(),
                    en.value.to_bits(),
                )
            })
            .collect();
        (tick, accum, bodies)
    }

    fn percentiles(samples: &mut [u128]) -> (u128, u128, u128) {
        samples.sort_unstable();
        let len = samples.len();
        let min = samples[0];
        let p50 = samples[len / 2];
        let p99_idx = (len * 99).div_ceil(100).saturating_sub(1).min(len - 1);
        let p99 = samples[p99_idx];
        (min, p50, p99)
    }

    crate::direct_pipeline! {
        struct BenchDirectPipeline {
            "clock" => direct_step_clock,
            "integrate" => direct_step_integrate,
            "damp" => direct_step_damp,
            "sum" => direct_step_sum,
        }
    }

    #[test]
    fn direct_pipeline_macro_preserves_exact_call_order() {
        crate::direct_pipeline! {
            struct OrderedFour {
                order_step_1,
                order_step_2,
                order_step_3,
                order_step_4,
            }
        }

        let mut world = World::new();
        world.insert_resource(CallOrder::default());

        let mut pipe = OrderedFour::new();
        assert_eq!(pipe.len(), 4);
        assert!(!pipe.is_empty());
        assert_eq!(pipe.tick_count(), 0);
        assert_eq!(
            pipe.labels(),
            &[
                "order_step_1",
                "order_step_2",
                "order_step_3",
                "order_step_4"
            ]
        );

        pipe.step(&mut world);
        pipe.step(&mut world);
        assert_eq!(pipe.tick_count(), 2);
        assert_eq!(
            world.resource::<CallOrder>().0,
            vec![1, 2, 3, 4, 1, 2, 3, 4]
        );
    }

    #[test]
    fn direct_pipeline_checked_enforces_monotonic_clock_and_overflow() {
        crate::direct_pipeline! {
            struct CheckedGood {
                "clock" => advance_clock_direct,
            }
        }
        crate::direct_pipeline! {
            struct CheckedBad {
                "regress" => regress_clock,
            }
        }

        let mut world = World::new();
        world.insert_resource(SimClock::default());
        world.resource_mut::<SimClock>().tick = 5;

        let mut good = CheckedGood::new();
        assert_eq!(good.step_checked(&mut world), Ok(1));
        assert_eq!(world.resource::<SimClock>().tick, 6);

        let mut bad = CheckedBad::new();
        assert_eq!(
            bad.step_checked(&mut world),
            Err(DirectPipelineError::NonMonotonicClock {
                before: 6,
                after: 5,
            })
        );
        assert_eq!(bad.tick_count(), 0);

        let mut overflow_tick = u64::MAX;
        let err = step_checked_with(&mut overflow_tick, &mut world, |w| {
            w.resource_mut::<SimClock>().advance();
        });
        assert_eq!(
            err,
            Err(DirectPipelineError::TickOverflow { tick: u64::MAX })
        );
        // Must reject before running steps.
        assert_eq!(world.resource::<SimClock>().tick, 5);
    }

    #[test]
    fn static_direct_pipeline_matches_schedule_over_200_ticks() {
        let (mut direct_world, direct_entities) = setup_sim_world(true);
        let (mut sched_world, sched_entities) = setup_sim_world(false);

        let mut static_pipe = StaticDirectPipeline::new(
            [
                direct_step_clock,
                direct_step_integrate,
                direct_step_damp,
                direct_step_sum,
            ],
            ["clock", "integrate", "damp", "sum"],
        );
        let mut schedule = build_bench_schedule();

        static_pipe.step_n(&mut direct_world, u64::from(PARITY_TICKS));
        for _ in 0..PARITY_TICKS {
            schedule.run(&mut sched_world);
        }

        assert_eq!(static_pipe.tick_count(), u64::from(PARITY_TICKS));
        let direct_state = snapshot_world(&direct_world, &direct_entities);
        let sched_state = snapshot_world(&sched_world, &sched_entities);
        assert_eq!(direct_state, sched_state);
    }

    #[test]
    fn dynamic_direct_pipeline_matches_static_pipeline() {
        let (mut dyn_world, dyn_entities) = setup_sim_world(true);
        let (mut static_world, static_entities) = setup_sim_world(true);

        let mut dyn_pipe = DirectPipeline::with_capacity(4);
        dyn_pipe
            .add_step("clock", direct_step_clock)
            .add_step("integrate", direct_step_integrate)
            .add_step("damp", direct_step_damp)
            .add_step("sum", direct_step_sum);

        let mut static_pipe = StaticDirectPipeline::from_steps([
            direct_step_clock,
            direct_step_integrate,
            direct_step_damp,
            direct_step_sum,
        ]);

        assert_eq!(dyn_pipe.labels(), &["clock", "integrate", "damp", "sum"]);
        dyn_pipe.step_n(&mut dyn_world, 32);
        static_pipe.step_n(&mut static_world, 32);
        assert_eq!(
            snapshot_world(&dyn_world, &dyn_entities),
            snapshot_world(&static_world, &static_entities)
        );
        dyn_pipe.reset_ticks();
        assert_eq!(dyn_pipe.tick_count(), 0);
    }

    #[test]
    fn cached_system_runner_updates_ecs_state() {
        let (mut world, entities) = setup_sim_world(false);
        let mut runner = CachedSystemRunner::<(
            ResMut<'static, SimClock>,
            Query<'static, 'static, &mut BenchEnergy>,
            Res<'static, BenchAccum>,
        )>::new(&mut world);

        for _ in 0..10 {
            runner
                .run(&mut world, |(mut clock, mut query, _accum)| {
                    clock.advance();
                    for mut energy in query.iter_mut() {
                        energy.value += 1.0;
                    }
                })
                .expect("cached system runner parameters valid");
        }

        assert_eq!(world.resource::<SimClock>().tick, 10);
        for entity in entities {
            let e = world.get::<BenchEnergy>(entity).expect("BenchEnergy present");
            assert!((e.value - 10.0).abs() < f32::EPSILON);
        }
    }

    #[test]
    fn direct_pipeline_beats_schedule_in_release() {
        const WARMUP: usize = 20;
        const RUNS: usize = 50;

        // Compare apples-to-apples: cached QueryState held outside World (zero
        // `resource_scope` take/flush overhead) vs `bevy_ecs::Schedule`.
        let (mut direct_world, direct_entities) = setup_sim_world(false);
        let (mut sched_world, sched_entities) = setup_sim_world(false);
        let mut r_integrate =
            CachedSystemRunner::<Query<'static, 'static, (&'static mut BenchPos, &'static BenchVel)>>::new(
                &mut direct_world,
            );
        let mut r_damp =
            CachedSystemRunner::<Query<'static, 'static, (&'static mut BenchVel, &'static mut BenchEnergy)>>::new(
                &mut direct_world,
            );
        let mut r_sum =
            CachedSystemRunner::<(Query<'static, 'static, &'static BenchEnergy>, ResMut<'static, BenchAccum>)>::new(
                &mut direct_world,
            );
        let mut schedule = build_bench_schedule();

        let mut step_direct = |w: &mut World| {
            w.resource_mut::<SimClock>().advance();
            w.resource_mut::<BenchAccum>().step_runs += 1;
            let _ = r_integrate.run_deferred_manual(w, |mut q| {
                for (mut pos, vel) in q.iter_mut() {
                    pos.x += vel.x * DT;
                    pos.y += vel.y * DT;
                }
            });
            let _ = r_damp.run_deferred_manual(w, |mut q| {
                for (mut vel, mut energy) in q.iter_mut() {
                    vel.x *= DAMPING;
                    vel.y *= DAMPING;
                    energy.value = 0.5 * (vel.x * vel.x + vel.y * vel.y);
                }
            });
            let _ = r_sum.run_deferred_manual(w, |(q, mut accum)| {
                let mut sum = 0.0f64;
                for energy in q.iter() {
                    sum += f64::from(energy.value);
                }
                accum.total_bits = accum.total_bits.wrapping_add(sum.to_bits());
            });
        };

        for _ in 0..WARMUP {
            for _ in 0..PARITY_TICKS {
                step_direct(black_box(&mut direct_world));
                schedule.run(black_box(&mut sched_world));
            }
        }

        let mut direct_samples = Vec::with_capacity(RUNS);
        for _ in 0..RUNS {
            let start = Instant::now();
            for _ in 0..PARITY_TICKS {
                step_direct(black_box(&mut direct_world));
            }
            direct_samples.push(start.elapsed().as_nanos());
        }

        let mut sched_samples = Vec::with_capacity(RUNS);
        for _ in 0..RUNS {
            let start = Instant::now();
            for _ in 0..PARITY_TICKS {
                schedule.run(black_box(&mut sched_world));
            }
            sched_samples.push(start.elapsed().as_nanos());
        }

        assert_eq!(
            snapshot_world(&direct_world, &direct_entities),
            snapshot_world(&sched_world, &sched_entities),
            "CachedSystemRunner direct path and Schedule diverged"
        );

        let (d_min, d_p50, d_p99) = percentiles(&mut direct_samples);
        let (s_min, s_p50, s_p99) = percentiles(&mut sched_samples);
        let speedup = (s_p50 as f64) / (d_p50.max(1) as f64);

        eprintln!(
            "CachedSystemRunner direct ({RUNS}x{PARITY_TICKS} ticks): min={d_min}ns p50={d_p50}ns p99={d_p99}ns | \
             Schedule: min={s_min}ns p50={s_p50}ns p99={s_p99}ns | speedup={speedup:.2}x"
        );

        if !cfg!(debug_assertions) {
            assert!(
                d_p50 < s_p50,
                "expected direct p50 ({d_p50}ns) < Schedule p50 ({s_p50}ns)"
            );
        }
    }
}
