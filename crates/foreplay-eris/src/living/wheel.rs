//! Routine-compiled macro-ticks and an O(1) hierarchical phase timing wheel.
//!
//! Replaces high-frequency `BinaryHeap` polling (~31.6 wakes/person/day) with:
//! 1. [`RoutineTemplate8`]: an exact 8-byte compiled 24-hour macro schedule
//!    (4-6 transitions/day).
//! 2. [`next_need_wake`]: closed-form analytic threshold crossing for linear
//!    need rates, skipping all intermediate idle wakes.
//! 3. [`PhaseWheel`]: an intrusive flat-arena timing wheel with O(1) amortized
//!    push/pop, zero steady-state allocations, a multi-day overflow buffer, and
//!    a `u64` bitset for immediate disruption interrupts.

use crate::living::life::{DAY, HOUR, Job};
use crate::living::rng::Rng;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::fmt;
use std::hint::black_box;
use std::time::Instant;

/// Seconds per 6-minute routine slot (`240` slots per 24-hour day).
pub const SLOT_SECS: f64 = 360.0;
/// Number of 6-minute slots in a full day.
pub const SLOTS_PER_DAY: u16 = 240;
/// Full day length in seconds as `f64`.
const DAY_F64: f64 = DAY as f64;
/// Hour length in seconds as `f64`.
const HOUR_F64: f64 = HOUR as f64;
/// Sentinel index for empty intrusive linked lists.
const NONE: u32 = u32::MAX;
/// Epsilon preventing zero-progress re-selection of the current transition.
const EPS_S: f64 = 1e-6;

/// Default fine wheel bucket count covering one full day (`DAY / 256 = 337.5 s`).
pub const DEFAULT_WHEEL_SLOTS: usize = 256;
/// Default fine wheel horizon in seconds.
pub const DEFAULT_WHEEL_SPAN_S: f64 = DAY_F64;

/// Citizen schedule archetype encoded in `RoutineTemplate8::kind_and_flags` bits `0..=2`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum CitizenKind {
    Worker = 0,
    NightWorker = 1,
    Child = 2,
    Retiree = 3,
    Unemployed = 4,
}

impl CitizenKind {
    #[inline]
    pub const fn from_bits(bits: u8) -> Self {
        match bits & 0x07 {
            0 => Self::Worker,
            1 => Self::NightWorker,
            2 => Self::Child,
            3 => Self::Retiree,
            _ => Self::Unemployed,
        }
    }
}

/// Bitflag marking a citizen whose routine is currently disrupted.
pub const FLAG_DISRUPTED: u8 = 1 << 3;
/// Bitflag marking a citizen with an active shift/school block.
pub const FLAG_HAS_SHIFT: u8 = 1 << 4;

/// Macro schedule transition kind returned by [`RoutineTemplate8::next_macro_transition_kind`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MacroTransition {
    Wake,
    ShiftStart,
    Lunch,
    Evening,
    Sleep,
    Disrupted,
}

/// Exact 8-byte compiled 24-hour macro schedule for a single citizen.
///
/// All slot fields encode time-of-day in 6-minute increments (`0..240`).
/// `shift_days_mask` mirrors [`Job::days`] (bit 0 = Monday, ..., bit 6 = Sunday).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct RoutineTemplate8 {
    pub wake_min_u8: u8,
    pub shift_start_u8: u8,
    pub shift_len_u8: u8,
    pub lunch_slot_u8: u8,
    pub evening_slot_u8: u8,
    pub sleep_slot_u8: u8,
    pub kind_and_flags: u8,
    pub shift_days_mask: u8,
}

const _: () = assert!(core::mem::size_of::<RoutineTemplate8>() == 8);

#[inline]
const fn hour_to_slot(hour: f64) -> u8 {
    let mut wrapped = hour;
    while wrapped < 0.0 {
        wrapped += 24.0;
    }
    while wrapped >= 24.0 {
        wrapped -= 24.0;
    }
    let slot = (wrapped * 10.0) as u16;
    if slot >= SLOTS_PER_DAY {
        (SLOTS_PER_DAY - 1) as u8
    } else {
        slot as u8
    }
}

#[inline]
const fn len_hours_to_slots(hours: f64) -> u8 {
    let clamped = if hours < 0.0 {
        0.0
    } else if hours > 24.0 {
        24.0
    } else {
        hours
    };
    (clamped * 10.0) as u8
}

#[inline(always)]
fn forward_delta_s(slot: u8, tod_s: f64, enabled: bool) -> f64 {
    let d = f64::from(slot) * SLOT_SECS - tod_s;
    let take = (d > EPS_S) & enabled;
    if take { d } else { f64::INFINITY }
}

#[inline(always)]
fn tomorrow_delta_s(slot: u8, tod_s: f64, enabled: bool) -> f64 {
    let d = f64::from(slot) * SLOT_SECS + DAY_F64 - tod_s;
    if enabled { d } else { f64::INFINITY }
}

impl RoutineTemplate8 {
    /// Builds a day-worker routine from fractional hours (`0.0..24.0`).
    #[inline]
    pub const fn worker(
        wake_h: f64,
        shift_start_h: f64,
        shift_len_h: f64,
        lunch_h: f64,
        evening_h: f64,
        sleep_h: f64,
        shift_days_mask: u8,
    ) -> Self {
        let mask = shift_days_mask & 0x7f;
        let flags = (CitizenKind::Worker as u8) | if mask != 0 { FLAG_HAS_SHIFT } else { 0 };
        Self {
            wake_min_u8: hour_to_slot(wake_h),
            shift_start_u8: hour_to_slot(shift_start_h),
            shift_len_u8: len_hours_to_slots(shift_len_h),
            lunch_slot_u8: hour_to_slot(lunch_h),
            evening_slot_u8: hour_to_slot(evening_h),
            sleep_slot_u8: hour_to_slot(sleep_h),
            kind_and_flags: flags,
            shift_days_mask: mask,
        }
    }

    /// Builds a night-shift worker routine from fractional hours (`0.0..24.0`).
    #[inline]
    pub const fn night_worker(
        wake_h: f64,
        shift_start_h: f64,
        shift_len_h: f64,
        lunch_h: f64,
        evening_h: f64,
        sleep_h: f64,
        shift_days_mask: u8,
    ) -> Self {
        let mask = shift_days_mask & 0x7f;
        let flags = (CitizenKind::NightWorker as u8) | if mask != 0 { FLAG_HAS_SHIFT } else { 0 };
        Self {
            wake_min_u8: hour_to_slot(wake_h),
            shift_start_u8: hour_to_slot(shift_start_h),
            shift_len_u8: len_hours_to_slots(shift_len_h),
            lunch_slot_u8: hour_to_slot(lunch_h),
            evening_slot_u8: hour_to_slot(evening_h),
            sleep_slot_u8: hour_to_slot(sleep_h),
            kind_and_flags: flags,
            shift_days_mask: mask,
        }
    }

    /// Builds a child/student weekday routine.
    #[inline]
    pub const fn child(
        wake_h: f64,
        school_start_h: f64,
        school_len_h: f64,
        lunch_h: f64,
        evening_h: f64,
        sleep_h: f64,
    ) -> Self {
        Self {
            wake_min_u8: hour_to_slot(wake_h),
            shift_start_u8: hour_to_slot(school_start_h),
            shift_len_u8: len_hours_to_slots(school_len_h),
            lunch_slot_u8: hour_to_slot(lunch_h),
            evening_slot_u8: hour_to_slot(evening_h),
            sleep_slot_u8: hour_to_slot(sleep_h),
            kind_and_flags: (CitizenKind::Child as u8) | FLAG_HAS_SHIFT,
            shift_days_mask: 0b001_1111,
        }
    }

    /// Builds a retiree routine with no scheduled shift.
    #[inline]
    pub const fn retiree(wake_h: f64, lunch_h: f64, evening_h: f64, sleep_h: f64) -> Self {
        Self {
            wake_min_u8: hour_to_slot(wake_h),
            shift_start_u8: 0,
            shift_len_u8: 0,
            lunch_slot_u8: hour_to_slot(lunch_h),
            evening_slot_u8: hour_to_slot(evening_h),
            sleep_slot_u8: hour_to_slot(sleep_h),
            kind_and_flags: CitizenKind::Retiree as u8,
            shift_days_mask: 0,
        }
    }

    /// Compiles a routine directly from an existing [`Job`].
    #[inline]
    pub const fn from_job(job: &Job) -> Self {
        let night = job.start >= 19 || job.start < 5;
        let wake_h = if night {
            ((job.start + 16) % 24) as f64
        } else {
            ((job.start + 23) % 24) as f64
        };
        let lunch_h = ((job.start + job.hours / 2) % 24) as f64;
        let evening_h = ((job.start + job.hours) % 24) as f64;
        let sleep_h = if night {
            ((job.start + job.hours + 2) % 24) as f64
        } else {
            ((job.start + 15) % 24) as f64
        };
        if night {
            Self::night_worker(
                wake_h,
                job.start as f64,
                job.hours as f64,
                lunch_h,
                evening_h,
                sleep_h,
                job.days,
            )
        } else {
            Self::worker(
                wake_h,
                job.start as f64,
                job.hours as f64,
                lunch_h,
                evening_h,
                sleep_h,
                job.days,
            )
        }
    }

    /// Compiles a routine from a [`Job`] with a 30-minute commute lead before
    /// shift start so macro wakes leave enough time to arrive on schedule
    /// without a redundant pre-shift morning micro-wake.
    #[inline]
    pub const fn from_job_with_lead(job: &Job) -> Self {
        let night = job.start >= 19 || job.start < 5;
        let shift_lead_h = job.start as f64 - 0.5;
        let wake_h = shift_lead_h;
        // When `job.start == 0`, the 30-minute lead wraps to 23:30 on the preceding weekday.
        let days = if job.start == 0 {
            (((job.days & 0x7f) >> 1) | ((job.days & 1) << 6)) & 0x7f
        } else {
            job.days & 0x7f
        };
        let lunch_h = ((job.start + job.hours / 2) % 24) as f64;
        let evening_h = ((job.start + job.hours) % 24) as f64;
        let sleep_h = if night {
            ((job.start + job.hours + 2) % 24) as f64
        } else {
            ((job.start + 15) % 24) as f64
        };
        if night {
            Self::night_worker(
                wake_h,
                shift_lead_h,
                job.hours as f64,
                lunch_h,
                evening_h,
                sleep_h,
                days,
            )
        } else {
            Self::worker(
                wake_h,
                shift_lead_h,
                job.hours as f64,
                lunch_h,
                evening_h,
                sleep_h,
                days,
            )
        }
    }

    #[inline]
    pub const fn kind(self) -> CitizenKind {
        CitizenKind::from_bits(self.kind_and_flags)
    }

    #[inline]
    pub const fn is_disrupted(self) -> bool {
        (self.kind_and_flags & FLAG_DISRUPTED) != 0
    }

    #[inline]
    pub const fn has_shift(self) -> bool {
        (self.kind_and_flags & FLAG_HAS_SHIFT) != 0
    }

    #[inline]
    pub const fn with_disrupted(mut self, disrupted: bool) -> Self {
        if disrupted {
            self.kind_and_flags |= FLAG_DISRUPTED;
        } else {
            self.kind_and_flags &= !FLAG_DISRUPTED;
        }
        self
    }

    #[inline(always)]
    pub const fn works_on_day(self, weekday: u8) -> bool {
        ((self.shift_days_mask >> (weekday % 7)) & 1) != 0
    }

    /// Returns the next scheduled macro transition timestamp strictly after
    /// `now_s` (or `now_s` immediately when `disrupted` is set).
    ///
    /// Evaluates wake, shift start, lunch, evening, and sleep in O(1)
    /// branchless arithmetic over today and tomorrow.
    #[inline]
    pub fn next_macro_transition(self, now_s: f64, disrupted: bool) -> f64 {
        if disrupted || self.is_disrupted() {
            return now_s;
        }
        let day_f = (now_s / DAY_F64).floor();
        let tod_s = now_s - day_f * DAY_F64;
        let today = (day_f.max(0.0) as u64) % 7;
        let prev_day = (today + 6) % 7;
        let next_day = (today + 1) % 7;

        let has_shift = self.has_shift();
        let works_prev = has_shift & (((self.shift_days_mask >> prev_day) & 1) != 0);
        let works_today = has_shift & (((self.shift_days_mask >> today) & 1) != 0);
        let works_next = has_shift & (((self.shift_days_mask >> next_day) & 1) != 0);

        // Overnight shifts carry lunch into the following calendar day.
        let overnight_lunch = self.lunch_slot_u8 < self.shift_start_u8;
        let lunch_today = !has_shift | if overnight_lunch { works_prev } else { works_today };
        let lunch_next = !has_shift | if overnight_lunch { works_today } else { works_next };

        let d_wake = forward_delta_s(self.wake_min_u8, tod_s, true);
        let d_shift = forward_delta_s(self.shift_start_u8, tod_s, works_today);
        let d_lunch = forward_delta_s(self.lunch_slot_u8, tod_s, lunch_today);
        let d_eve = forward_delta_s(self.evening_slot_u8, tod_s, true);
        let d_sleep = forward_delta_s(self.sleep_slot_u8, tod_s, true);

        let n_wake = tomorrow_delta_s(self.wake_min_u8, tod_s, true);
        let n_shift = tomorrow_delta_s(self.shift_start_u8, tod_s, works_next);
        let n_lunch = tomorrow_delta_s(self.lunch_slot_u8, tod_s, lunch_next);
        let n_eve = tomorrow_delta_s(self.evening_slot_u8, tod_s, true);
        let n_sleep = tomorrow_delta_s(self.sleep_slot_u8, tod_s, true);

        let today_min = d_wake.min(d_shift).min(d_lunch).min(d_eve).min(d_sleep);
        let next_min = n_wake.min(n_shift).min(n_lunch).min(n_eve).min(n_sleep);
        now_s + today_min.min(next_min)
    }

    /// Returns `(next_time_s, kind)` for the next macro transition.
    pub fn next_macro_transition_kind(self, now_s: f64, disrupted: bool) -> (f64, MacroTransition) {
        if disrupted || self.is_disrupted() {
            return (now_s, MacroTransition::Disrupted);
        }
        let day_f = (now_s / DAY_F64).floor();
        let tod_s = now_s - day_f * DAY_F64;
        let today = (day_f.max(0.0) as u64) % 7;
        let prev_day = (today + 6) % 7;
        let next_day = (today + 1) % 7;

        let has_shift = self.has_shift();
        let works_prev = has_shift & (((self.shift_days_mask >> prev_day) & 1) != 0);
        let works_today = has_shift & (((self.shift_days_mask >> today) & 1) != 0);
        let works_next = has_shift & (((self.shift_days_mask >> next_day) & 1) != 0);
        let overnight_lunch = self.lunch_slot_u8 < self.shift_start_u8;
        let lunch_today = !has_shift | if overnight_lunch { works_prev } else { works_today };
        let lunch_next = !has_shift | if overnight_lunch { works_today } else { works_next };

        let candidates = [
            (forward_delta_s(self.wake_min_u8, tod_s, true), MacroTransition::Wake),
            (forward_delta_s(self.shift_start_u8, tod_s, works_today), MacroTransition::ShiftStart),
            (forward_delta_s(self.lunch_slot_u8, tod_s, lunch_today), MacroTransition::Lunch),
            (forward_delta_s(self.evening_slot_u8, tod_s, true), MacroTransition::Evening),
            (forward_delta_s(self.sleep_slot_u8, tod_s, true), MacroTransition::Sleep),
            (tomorrow_delta_s(self.wake_min_u8, tod_s, true), MacroTransition::Wake),
            (tomorrow_delta_s(self.shift_start_u8, tod_s, works_next), MacroTransition::ShiftStart),
            (tomorrow_delta_s(self.lunch_slot_u8, tod_s, lunch_next), MacroTransition::Lunch),
            (tomorrow_delta_s(self.evening_slot_u8, tod_s, true), MacroTransition::Evening),
            (tomorrow_delta_s(self.sleep_slot_u8, tod_s, true), MacroTransition::Sleep),
        ];
        let mut best_d = f64::INFINITY;
        let mut best_k = MacroTransition::Wake;
        for (d, k) in candidates {
            if d < best_d {
                best_d = d;
                best_k = k;
            }
        }
        (now_s + best_d, best_k)
    }

    /// True if `tod_s` falls within the citizen's scheduled sleep window.
    #[inline]
    pub fn is_sleep_time(self, now_s: f64) -> bool {
        let day_f = (now_s / DAY_F64).floor();
        let slot = ((now_s - day_f * DAY_F64) / SLOT_SECS) as u8;
        if self.sleep_slot_u8 < self.wake_min_u8 {
            slot >= self.sleep_slot_u8 && slot < self.wake_min_u8
        } else {
            slot >= self.sleep_slot_u8 || slot < self.wake_min_u8
        }
    }

    /// Next scheduled morning/post-shift wake timestamp strictly after `now_s`.
    #[inline]
    pub fn next_wake_transition(self, now_s: f64) -> f64 {
        let day_f = (now_s / DAY_F64).floor();
        let tod_s = now_s - day_f * DAY_F64;
        let today = forward_delta_s(self.wake_min_u8, tod_s, true);
        let tomorrow = tomorrow_delta_s(self.wake_min_u8, tod_s, true);
        now_s + today.min(tomorrow)
    }
}

/// Exact closed-form upward crossing time for a single linear need.
///
/// Returns `now_s` if `val >= crit`, or `f64::INFINITY` if `rate <= 0.0`.
#[inline(always)]
pub fn need_crossing_time(now_s: f64, val: f64, rate: f64, crit: f64) -> f64 {
    if val >= crit {
        return now_s;
    }
    if rate <= 0.0 {
        return f64::INFINITY;
    }
    let dt = (crit - val) / rate;
    if dt.is_finite() { now_s + dt } else { f64::INFINITY }
}

/// Analytic earliest threshold crossing across hunger, tired, and lonely.
///
/// Computes `min(now + (crit - val) / rate)` for all rising needs, skipping
/// every intermediate idle wake without polling.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn next_need_wake(
    now_s: f64,
    hunger: f64,
    hunger_rate: f64,
    hunger_crit: f64,
    tired: f64,
    tired_rate: f64,
    tired_crit: f64,
    lonely: f64,
    lonely_rate: f64,
    lonely_crit: f64,
) -> f64 {
    let t_h = need_crossing_time(now_s, hunger, hunger_rate, hunger_crit);
    let t_t = need_crossing_time(now_s, tired, tired_rate, tired_crit);
    let t_l = need_crossing_time(now_s, lonely, lonely_rate, lonely_crit);
    t_h.min(t_t).min(t_l)
}

/// Combined analytic wake timestamp:
/// `min(macro_transition, need_crit, earliest_appointment)`.
#[inline]
pub fn next_analytic_wake(
    now_s: f64,
    routine: RoutineTemplate8,
    disrupted: bool,
    need_crit_s: f64,
    earliest_appointment_s: f64,
) -> f64 {
    if disrupted || routine.is_disrupted() {
        return now_s;
    }
    let macro_s = routine.next_macro_transition(now_s, false);
    macro_s.min(need_crit_s).min(earliest_appointment_s).max(now_s)
}

/// Live wake entry drained from [`PhaseWheel`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DueWake {
    pub agent_id: u32,
    pub at_s: f64,
}

#[derive(Clone, Copy, Debug)]
struct WheelNode {
    agent: u32,
    stamp: u32,
    next: u32,
    target_tick: u64,
    at_s: f64,
}

/// O(1) hierarchical phase timing wheel backed by an intrusive flat arena.
///
/// - Fine ring of `slots` buckets covering `span_s` (default: 256 buckets over
///   1 day, i.e., `337.5 s` resolution).
/// - Lazy stamp invalidation mirrors `World::alarms` so re-scheduling an agent
///   is O(1) with no removal scan.
/// - Multi-day wakes land in `overflow` and are promoted lazily only when
///   `min_overflow_tick` enters the active wheel window.
/// - `disrupted` bitset flags immediate interrupts that bypass sleep-ahead.
#[derive(Clone, Debug)]
pub struct PhaseWheel {
    slots: usize,
    mask: usize,
    pow2: bool,
    span_s: f64,
    tick_s: f64,
    inv_tick_s: f64,
    current_tick: u64,
    now_s: f64,
    heads: Vec<u32>,
    nodes: Vec<WheelNode>,
    free_head: u32,
    stamps: Vec<u32>,
    disrupted: Vec<u64>,
    overflow: Vec<WheelNode>,
    min_overflow_tick: u64,
    live_pushes: u64,
    live_pops: u64,
    stale_skips: u64,
}

impl PhaseWheel {
    /// Creates a wheel with 256 buckets covering 1 full day, pre-sized for `agents`.
    pub fn new(agents: usize) -> Self {
        Self::with_config(agents, DEFAULT_WHEEL_SLOTS, DEFAULT_WHEEL_SPAN_S)
    }

    /// Creates a wheel with custom `slots` and horizon `span_s`, pre-sized for `agents`.
    pub fn with_config(agents: usize, slots: usize, span_s: f64) -> Self {
        assert!(slots >= 1, "PhaseWheel requires at least 1 slot");
        assert!(span_s > 0.0 && span_s.is_finite(), "PhaseWheel span_s must be positive and finite");
        let tick_s = span_s / slots as f64;
        let inv_tick_s = slots as f64 / span_s;
        let pow2 = slots.is_power_of_two();
        let node_cap = agents.saturating_add(agents / 4).max(64);
        let words = agents.div_ceil(64);
        Self {
            slots,
            mask: slots.wrapping_sub(1),
            pow2,
            span_s,
            tick_s,
            inv_tick_s,
            current_tick: 0,
            now_s: 0.0,
            heads: vec![NONE; slots],
            nodes: Vec::with_capacity(node_cap),
            free_head: NONE,
            stamps: vec![0; agents],
            disrupted: vec![0; words],
            overflow: Vec::with_capacity(agents / 4),
            min_overflow_tick: u64::MAX,
            live_pushes: 0,
            live_pops: 0,
            stale_skips: 0,
        }
    }

    #[inline]
    pub fn slots(&self) -> usize {
        self.slots
    }

    #[inline]
    pub fn span_s(&self) -> f64 {
        self.span_s
    }

    #[inline]
    pub fn tick_s(&self) -> f64 {
        self.tick_s
    }

    #[inline]
    pub fn current_tick(&self) -> u64 {
        self.current_tick
    }

    #[inline]
    pub fn current_bucket_end_s(&self) -> f64 {
        ((self.current_tick + 1) as f64) * self.tick_s
    }

    #[inline]
    pub fn now_s(&self) -> f64 {
        self.now_s
    }

    #[inline]
    pub fn overflow_len(&self) -> usize {
        self.overflow.len()
    }

    #[inline]
    pub fn node_capacity(&self) -> usize {
        self.nodes.capacity()
    }

    #[inline]
    pub fn stats(&self) -> (u64, u64, u64) {
        (self.live_pushes, self.live_pops, self.stale_skips)
    }

    #[inline(always)]
    pub fn tick_of(&self, at_s: f64) -> u64 {
        if at_s <= 0.0 {
            0
        } else {
            (at_s * self.inv_tick_s).floor() as u64
        }
    }

    #[inline(always)]
    pub fn slot_of_tick(&self, tick: u64) -> usize {
        if self.pow2 {
            (tick as usize) & self.mask
        } else {
            (tick % self.slots as u64) as usize
        }
    }

    #[inline(always)]
    pub fn slot_of(&self, at_s: f64) -> usize {
        self.slot_of_tick(self.tick_of(at_s))
    }

    #[inline]
    fn ensure_agent(&mut self, agent_id: u32) {
        let idx = agent_id as usize;
        if idx >= self.stamps.len() {
            self.stamps.resize(idx + 1, 0);
            let need_words = (idx + 1).div_ceil(64);
            if need_words > self.disrupted.len() {
                self.disrupted.resize(need_words, 0);
            }
        }
    }

    #[inline]
    fn alloc_node(&mut self, node: WheelNode) -> u32 {
        let idx = self.free_head;
        if idx != NONE {
            self.free_head = self.nodes[idx as usize].next;
            self.nodes[idx as usize] = node;
            idx
        } else {
            let new_idx = self.nodes.len() as u32;
            self.nodes.push(node);
            new_idx
        }
    }

    #[inline]
    fn free_node(&mut self, idx: u32) {
        self.nodes[idx as usize].next = self.free_head;
        self.free_head = idx;
    }

    /// Schedules `agent_id` to wake at `at_s` in O(1) amortized time.
    ///
    /// Cancels any previous wake for `agent_id` via stamp bump. Entries at or
    /// before `current_tick` land in the current bucket for immediate drainage;
    /// entries beyond `span_s` go into `overflow`.
    #[inline]
    pub fn push_wake(&mut self, agent_id: u32, at_s: f64) {
        self.ensure_agent(agent_id);
        let idx = agent_id as usize;
        let stamp = self.stamps[idx].wrapping_add(1);
        self.stamps[idx] = stamp;

        let clamped_s = if at_s.is_finite() {
            at_s.max(self.now_s)
        } else {
            return;
        };
        let raw_tick = self.tick_of(clamped_s);
        let target_tick = raw_tick.max(self.current_tick);
        let node = WheelNode {
            agent: agent_id,
            stamp,
            next: NONE,
            target_tick,
            at_s: clamped_s,
        };
        self.live_pushes += 1;
        if target_tick - self.current_tick < self.slots as u64 {
            let slot = self.slot_of_tick(target_tick);
            let head = self.heads[slot];
            let mut n = node;
            n.next = head;
            let ni = self.alloc_node(n);
            self.heads[slot] = ni;
        } else {
            if target_tick < self.min_overflow_tick {
                self.min_overflow_tick = target_tick;
            }
            self.overflow.push(node);
        }
    }

    /// Marks `agent_id` disrupted in the bitset and schedules an immediate wake.
    #[inline]
    pub fn disrupt(&mut self, agent_id: u32, at_s: f64) {
        self.ensure_agent(agent_id);
        let idx = agent_id as usize;
        self.disrupted[idx >> 6] |= 1u64 << (idx & 63);
        self.push_wake(agent_id, at_s);
    }

    /// Returns whether `agent_id` currently has its disruption bit set.
    #[inline]
    pub fn is_disrupted(&self, agent_id: u32) -> bool {
        let idx = agent_id as usize;
        let word = idx >> 6;
        if word >= self.disrupted.len() {
            false
        } else {
            (self.disrupted[word] & (1u64 << (idx & 63))) != 0
        }
    }

    /// Clears the disruption bit for `agent_id`.
    #[inline]
    pub fn clear_disrupted(&mut self, agent_id: u32) {
        let idx = agent_id as usize;
        let word = idx >> 6;
        if word < self.disrupted.len() {
            self.disrupted[word] &= !(1u64 << (idx & 63));
        }
    }

    /// Atomically reads and clears the disruption bit for `agent_id`.
    #[inline]
    pub fn take_disrupted(&mut self, agent_id: u32) -> bool {
        let idx = agent_id as usize;
        let word = idx >> 6;
        if word >= self.disrupted.len() {
            return false;
        }
        let bit = 1u64 << (idx & 63);
        let was = (self.disrupted[word] & bit) != 0;
        self.disrupted[word] &= !bit;
        was
    }

    /// Drains all live wakes from `slot` into `out`, recycling arena nodes.
    /// Zero heap allocations once `out` and arena are warmed up.
    #[inline]
    pub fn drain_bucket(&mut self, slot: usize, out: &mut Vec<DueWake>) -> usize {
        let mut idx = self.heads[slot];
        if idx == NONE {
            return 0;
        }
        self.heads[slot] = NONE;
        let mut emitted = 0usize;
        while idx != NONE {
            let node = self.nodes[idx as usize];
            let next = node.next;
            self.free_node(idx);
            idx = next;
            if self.stamps[node.agent as usize] == node.stamp {
                out.push(DueWake {
                    agent_id: node.agent,
                    at_s: node.at_s,
                });
                emitted += 1;
            } else {
                self.stale_skips += 1;
            }
        }
        self.live_pops += emitted as u64;
        emitted
    }

    /// Drains live wakes from `slot` with `at_s <= target_s` into `out`, retaining
    /// strictly later entries in place with zero allocation or node churn.
    #[inline]
    fn drain_bucket_due(&mut self, slot: usize, target_s: f64, out: &mut Vec<DueWake>) -> usize {
        let mut idx = self.heads[slot];
        if idx == NONE {
            return 0;
        }
        self.heads[slot] = NONE;
        let mut keep_head = NONE;
        let mut emitted = 0usize;
        while idx != NONE {
            let node = self.nodes[idx as usize];
            let next = node.next;
            if self.stamps[node.agent as usize] != node.stamp {
                self.free_node(idx);
                self.stale_skips += 1;
            } else if node.at_s <= target_s {
                self.free_node(idx);
                out.push(DueWake {
                    agent_id: node.agent,
                    at_s: node.at_s,
                });
                emitted += 1;
            } else {
                self.nodes[idx as usize].next = keep_head;
                keep_head = idx;
            }
            idx = next;
        }
        self.heads[slot] = keep_head;
        self.live_pops += emitted as u64;
        emitted
    }

    /// Promotes overflow entries that have entered `[current_tick, horizon)`.
    /// Entries at or before `(target_tick, target_s)` are emitted directly into `out`;
    /// entries in `target_tick` with `at_s > target_s` are retained in that bucket.
    fn promote_overflow(&mut self, target_tick: u64, target_s: f64, out: &mut Vec<DueWake>) -> usize {
        let horizon = target_tick.saturating_add(self.slots as u64);
        if self.min_overflow_tick >= horizon {
            return 0;
        }
        let mut emitted = 0usize;
        let mut next_min = u64::MAX;
        let mut i = 0usize;
        while i < self.overflow.len() {
            let entry = self.overflow[i];
            if entry.target_tick < horizon {
                self.overflow.swap_remove(i);
                if self.stamps[entry.agent as usize] != entry.stamp {
                    self.stale_skips += 1;
                    continue;
                }
                if entry.target_tick <= target_tick && entry.at_s <= target_s {
                    out.push(DueWake {
                        agent_id: entry.agent,
                        at_s: entry.at_s,
                    });
                    emitted += 1;
                } else {
                    let slot = self.slot_of_tick(entry.target_tick);
                    let mut n = entry;
                    n.next = self.heads[slot];
                    let ni = self.alloc_node(n);
                    self.heads[slot] = ni;
                }
            } else {
                if entry.target_tick < next_min {
                    next_min = entry.target_tick;
                }
                i += 1;
            }
        }
        self.min_overflow_tick = next_min;
        self.live_pops += emitted as u64;
        emitted
    }

    /// Advances the wheel to `now_s`, draining wakes with `at_s <= now_s` into `out`,
    /// retaining future wakes in the target bucket, and lazily promoting overflow entries.
    pub fn advance_to(&mut self, now_s: f64, out: &mut Vec<DueWake>) -> usize {
        let target_s = now_s.max(self.now_s);
        let target_tick = self.tick_of(target_s);
        let old_tick = self.current_tick;
        let mut emitted = 0usize;
        let span = target_tick.saturating_sub(old_tick);
        if span >= self.slots as u64 {
            for slot in 0..self.slots {
                emitted += self.drain_bucket(slot, out);
            }
        } else {
            for t in old_tick..target_tick {
                let slot = self.slot_of_tick(t);
                emitted += self.drain_bucket(slot, out);
            }
            let slot = self.slot_of_tick(target_tick);
            emitted += self.drain_bucket_due(slot, target_s, out);
        }
        self.current_tick = target_tick;
        self.now_s = target_s;
        // Promote after draining so entries at `target_tick + slots - 1` cannot
        // collide with buckets in `old_tick..=target_tick` and fire a day early.
        emitted += self.promote_overflow(target_tick, target_s, out);
        emitted
    }

    /// Drains every live wake from all ring buckets and `overflow` into `out`,
    /// preserving exact `at_s` timestamps and resetting `overflow` state.
    pub fn drain_all_live(&mut self, out: &mut Vec<DueWake>) -> usize {
        let mut emitted = 0usize;
        for slot in 0..self.slots {
            emitted += self.drain_bucket(slot, out);
        }
        let mut overflow_emitted = 0usize;
        for entry in self.overflow.drain(..) {
            if self.stamps[entry.agent as usize] == entry.stamp {
                out.push(DueWake {
                    agent_id: entry.agent,
                    at_s: entry.at_s,
                });
                overflow_emitted += 1;
            } else {
                self.stale_skips += 1;
            }
        }
        self.min_overflow_tick = u64::MAX;
        self.live_pops += overflow_emitted as u64;
        emitted + overflow_emitted
    }
}

/// Pass/fail gate for Moonshot #2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum M2Verdict {
    Pass,
    Kill,
}

impl M2Verdict {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Kill => "KILL",
        }
    }
}

impl fmt::Display for M2Verdict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Comparative benchmark report for Moonshot #2.
#[derive(Clone, Debug)]
pub struct M2Report {
    pub agents: usize,
    pub days: usize,
    pub heap_ms: f64,
    pub wheel_ms: f64,
    pub speedup: f64,
    pub heap_wakes: u64,
    pub wheel_wakes: u64,
    pub heap_wakes_per_person_day: f64,
    pub wheel_wakes_per_person_day: f64,
    pub wake_reduction_ratio: f64,
    pub missed_critical_events: u64,
    pub missed_disruptions: u64,
    pub verdict: M2Verdict,
}

impl fmt::Display for M2Report {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "M2 [{verdict}] agents={} days={} heap={:.2}ms ({:.2} w/p/d) wheel={:.2}ms ({:.2} w/p/d) speedup={:.2}x reduction={:.2}x missed_crit={} missed_disrupt={}",
            self.agents,
            self.days,
            self.heap_ms,
            self.heap_wakes_per_person_day,
            self.wheel_ms,
            self.wheel_wakes_per_person_day,
            self.speedup,
            self.wake_reduction_ratio,
            self.missed_critical_events,
            self.missed_disruptions,
            verdict = self.verdict,
        )
    }
}

#[derive(Clone, Copy)]
struct SimCitizen {
    routine: RoutineTemplate8,
    hunger: f64,
    tired: f64,
    lonely: f64,
    lonely_rate: f64,
    felt_s: f64,
    asleep: bool,
    appointment_s: f64,
}

const HUNGER_AWAKE_RATE: f64 = 1.0 / (17.0 * HOUR_F64);
const HUNGER_ASLEEP_RATE: f64 = 1.0 / (40.0 * HOUR_F64);
const TIRED_AWAKE_RATE: f64 = 1.0 / (18.0 * HOUR_F64);
const TIRED_ASLEEP_RATE: f64 = -1.0 / (8.5 * HOUR_F64);
const HUNGER_CRIT: f64 = 0.80;
const TIRED_CRIT: f64 = 0.85;
const LONELY_CRIT: f64 = 0.85;
const BASELINE_MEAN_INTERVAL_S: f64 = DAY_F64 / 31.6;

#[inline(always)]
fn advance_needs(c: &mut SimCitizen, now_s: f64) {
    let dt = (now_s - c.felt_s).max(0.0);
    if dt == 0.0 {
        return;
    }
    c.felt_s = now_s;
    let (hr, tr) = if c.asleep {
        (HUNGER_ASLEEP_RATE, TIRED_ASLEEP_RATE)
    } else {
        (HUNGER_AWAKE_RATE, TIRED_AWAKE_RATE)
    };
    c.hunger = (c.hunger + dt * hr).clamp(0.0, 1.5);
    c.tired = (c.tired + dt * tr).clamp(0.0, 1.3);
    c.lonely = (c.lonely + dt * c.lonely_rate).clamp(0.0, 1.0);
}

#[inline(always)]
fn apply_routine_and_needs(c: &mut SimCitizen, now_s: f64, disrupted: bool) {
    if disrupted {
        c.asleep = false;
        c.lonely = (c.lonely - 0.10).max(0.0);
        return;
    }
    if c.appointment_s <= now_s + 1.0 {
        c.appointment_s = f64::INFINITY;
        c.lonely = (c.lonely - 0.35).max(0.0);
    }
    let day_f = (now_s / DAY_F64).floor();
    let slot = ((now_s - day_f * DAY_F64) / SLOT_SECS).round() as u8 % SLOTS_PER_DAY as u8;
    let r = c.routine;
    if slot == r.wake_min_u8 {
        c.asleep = false;
    } else if slot == r.sleep_slot_u8 {
        c.asleep = true;
    } else if slot == r.lunch_slot_u8 {
        c.asleep = false;
        c.hunger = (c.hunger - 0.65).max(0.05);
    } else if slot == r.evening_slot_u8 {
        c.asleep = false;
        c.hunger = (c.hunger - 0.35).max(0.05);
        c.lonely = (c.lonely - 0.45).max(0.05);
    } else if slot == r.shift_start_u8 && r.has_shift() {
        c.asleep = false;
    }

    // Critical need crossings always resolve immediately so rates stay bounded.
    if c.hunger >= HUNGER_CRIT - 1e-6 {
        c.hunger = 0.05;
    }
    if c.tired >= TIRED_CRIT - 1e-6 {
        c.asleep = true;
        c.tired = (c.tired - 0.30).max(0.0);
    }
    if c.lonely >= LONELY_CRIT - 1e-6 {
        c.lonely = 0.15;
    }
}

/// Benchmarks baseline `BinaryHeap` polling (~31.6 wakes/p/d) against
/// `PhaseWheel` + `RoutineTemplate8` + `next_need_wake` on an identical population.
pub fn bench_m2(agents: usize, days: usize) -> M2Report {
    if agents == 0 || days == 0 {
        return M2Report {
            agents,
            days,
            heap_ms: 0.0,
            wheel_ms: 0.0,
            speedup: 1.0,
            heap_wakes: 0,
            wheel_wakes: 0,
            heap_wakes_per_person_day: 0.0,
            wheel_wakes_per_person_day: 0.0,
            wake_reduction_ratio: 1.0,
            missed_critical_events: 0,
            missed_disruptions: 0,
            verdict: M2Verdict::Pass,
        };
    }

    let end_s = days as f64 * DAY_F64;
    let mut rng = Rng::new(0x4D32_0000_0000_0001u64.wrapping_add(agents as u64 ^ ((days as u64) << 16)));
    let mut init_citizens = Vec::with_capacity(agents);
    for i in 0..agents {
        let roll = i % 20;
        let routine = if roll < 13 {
            let start = 6.0 + (i % 4) as f64;
            let days_mask = if i % 2 == 0 { 0b001_1111 } else { 0b111_1100 };
            RoutineTemplate8::worker(
                start - 1.0,
                start,
                8.5,
                start + 4.0,
                start + 10.0,
                (start + 15.0).min(23.5),
                days_mask,
            )
        } else if roll < 15 {
            RoutineTemplate8::night_worker(14.0, 22.0, 8.0, 2.0, 6.0, 7.5, 0b011_1110)
        } else if roll < 17 {
            RoutineTemplate8::child(7.0, 8.0, 7.0, 12.0, 17.0, 21.5)
        } else {
            RoutineTemplate8::retiree(7.5, 12.5, 18.0, 22.0)
        };
        let social = f64::from(rng.bell());
        let appt = if i % 10 == 0 {
            let d = 1 + rng.below(days + 2);
            d as f64 * DAY_F64 + rng.range(9.0, 19.0) as f64 * HOUR_F64
        } else {
            f64::INFINITY
        };
        init_citizens.push(SimCitizen {
            routine,
            hunger: f64::from(rng.unit() * 0.45),
            tired: f64::from(rng.unit() * 0.45),
            lonely: f64::from(rng.unit() * 0.45),
            lonely_rate: (0.4 + social) / (55.0 * HOUR_F64),
            felt_s: 0.0,
            asleep: routine.is_sleep_time(0.0),
            appointment_s: appt,
        });
    }

    // 5% disruption interrupts per citizen-day, sorted chronologically.
    let total_disruptions = ((agents * days) as f64 * 0.05).round() as usize;
    let mut disruptions: Vec<(f64, u32)> = Vec::with_capacity(total_disruptions);
    for _ in 0..total_disruptions {
        let t = f64::from(rng.unit()) * (end_s - 60.0).max(1.0);
        let id = rng.below(agents) as u32;
        disruptions.push((t, id));
    }
    disruptions.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    // (a) Baseline: BinaryHeap polling at ~31.6 wakes/person/day.
    let mut heap_citizens = init_citizens.clone();
    let mut heap_stamps = vec![0u32; agents];
    let mut heap_disrupted = vec![false; agents];
    let mut heap: BinaryHeap<Reverse<(u64, u32, u32)>> = BinaryHeap::with_capacity(agents + 64);
    let mut heap_rng = Rng::new(0xBEEF_0001);
    for i in 0..agents {
        let jitter = (0.5 + f64::from(heap_rng.unit())) * BASELINE_MEAN_INTERVAL_S;
        heap_stamps[i] = 1;
        heap.push(Reverse((jitter as u64, 1, i as u32)));
    }

    let mut d_idx = 0usize;
    let mut heap_wakes = 0u64;
    let t0 = Instant::now();
    while let Some(Reverse((at_u, stamp, id))) = heap.pop() {
        let at_s = at_u as f64;
        if at_s >= end_s {
            break;
        }
        while d_idx < disruptions.len() && disruptions[d_idx].0 <= at_s {
            let (dt, did) = disruptions[d_idx];
            d_idx += 1;
            let di = did as usize;
            heap_disrupted[di] = true;
            let ns = heap_stamps[di].wrapping_add(1);
            heap_stamps[di] = ns;
            heap.push(Reverse((dt as u64, ns, did)));
        }
        let idx = id as usize;
        if heap_stamps[idx] != stamp {
            continue;
        }
        heap_wakes += 1;
        let c = &mut heap_citizens[idx];
        advance_needs(c, at_s);
        let was_disrupted = heap_disrupted[idx];
        heap_disrupted[idx] = false;
        apply_routine_and_needs(c, at_s, was_disrupted);
        let interval = (0.5 + f64::from(heap_rng.unit())) * BASELINE_MEAN_INTERVAL_S;
        let next_s = (at_s + interval).min(end_s + 1.0);
        let ns = heap_stamps[idx].wrapping_add(1);
        heap_stamps[idx] = ns;
        heap.push(Reverse((next_s as u64, ns, id)));
    }
    let heap_ms = t0.elapsed().as_secs_f64() * 1000.0;
    black_box(&heap_citizens);

    // (b) PhaseWheel + RoutineTemplate8 + next_need_wake.
    let mut wheel_citizens = init_citizens;
    let mut wheel = PhaseWheel::new(agents);
    let mut due: Vec<DueWake> = Vec::with_capacity(agents / 8 + 64);
    for (i, c) in wheel_citizens.iter().enumerate() {
        let (hr, tr) = if c.asleep {
            (HUNGER_ASLEEP_RATE, TIRED_ASLEEP_RATE)
        } else {
            (HUNGER_AWAKE_RATE, TIRED_AWAKE_RATE)
        };
        let need_t = next_need_wake(
            0.0,
            c.hunger,
            hr,
            HUNGER_CRIT,
            c.tired,
            tr,
            TIRED_CRIT,
            c.lonely,
            c.lonely_rate,
            LONELY_CRIT,
        );
        let wake_t = next_analytic_wake(0.0, c.routine, false, need_t, c.appointment_s);
        wheel.push_wake(i as u32, wake_t);
    }

    let mut wheel_wakes = 0u64;
    let mut missed_critical_events = 0u64;
    let mut disruptions_handled = 0u64;
    let mut wd_idx = 0usize;
    let total_ticks = (end_s / wheel.tick_s()).ceil() as u64;
    let tick_s = wheel.tick_s();
    let t1 = Instant::now();
    for tick in 0..total_ticks {
        let tick_end_s = ((tick + 1) as f64 * tick_s).min(end_s);
        while wd_idx < disruptions.len() && disruptions[wd_idx].0 < tick_end_s {
            let (dt, did) = disruptions[wd_idx];
            wd_idx += 1;
            if wheel.is_disrupted(did) {
                // Flush the earlier disruption for this citizen before replacing its stamp.
                wheel.clear_disrupted(did);
                disruptions_handled += 1;
                wheel_wakes += 1;
                let id = did as usize;
                let c = &mut wheel_citizens[id];
                let now_s = dt.max(c.felt_s);
                advance_needs(c, now_s);
                apply_routine_and_needs(c, now_s, true);
            }
            wheel.disrupt(did, dt);
        }
        let drain_at = (tick as f64 + 0.5) * tick_s;
        due.clear();
        wheel.advance_to(drain_at.min(end_s), &mut due);
        while !due.is_empty() {
            let mut i = 0usize;
            while i < due.len() {
                let ev = due[i];
                i += 1;
                if ev.at_s >= end_s {
                    continue;
                }
                wheel_wakes += 1;
                let id = ev.agent_id as usize;
                let c = &mut wheel_citizens[id];
                let now_s = ev.at_s.max(c.felt_s);
                advance_needs(c, now_s);
                let was_disrupted = wheel.take_disrupted(ev.agent_id);
                if was_disrupted {
                    disruptions_handled += 1;
                }
                apply_routine_and_needs(c, now_s, was_disrupted);
                let (hr, tr) = if c.asleep {
                    (HUNGER_ASLEEP_RATE, TIRED_ASLEEP_RATE)
                } else {
                    (HUNGER_AWAKE_RATE, TIRED_AWAKE_RATE)
                };
                let need_t = next_need_wake(
                    now_s,
                    c.hunger,
                    hr,
                    HUNGER_CRIT,
                    c.tired,
                    tr,
                    TIRED_CRIT,
                    c.lonely,
                    c.lonely_rate,
                    LONELY_CRIT,
                );
                let next_t = next_analytic_wake(now_s, c.routine, false, need_t, c.appointment_s);
                wheel.push_wake(ev.agent_id, next_t);
            }
            due.clear();
            let slot = wheel.slot_of_tick(tick);
            wheel.drain_bucket(slot, &mut due);
        }
    }
    let wheel_ms = t1.elapsed().as_secs_f64() * 1000.0;
    black_box(&wheel_citizens);

    // Final invariant audit: no citizen may have crossed any critical threshold unserviced.
    for c in &mut wheel_citizens {
        let now_s = end_s.max(c.felt_s);
        advance_needs(c, now_s);
        if c.hunger > HUNGER_CRIT + 1e-4
            || c.tired > TIRED_CRIT + 1e-4
            || c.lonely > LONELY_CRIT + 1e-4
        {
            missed_critical_events += 1;
        }
    }
    let missed_disruptions = (disruptions.len() as u64).saturating_sub(disruptions_handled);

    let person_days = (agents * days) as f64;
    let heap_wakes_per_person_day = heap_wakes as f64 / person_days;
    let wheel_wakes_per_person_day = wheel_wakes as f64 / person_days;
    let speedup = if wheel_ms > 0.0 {
        heap_ms / wheel_ms
    } else {
        f64::INFINITY
    };
    let wake_reduction_ratio = if wheel_wakes > 0 {
        heap_wakes as f64 / wheel_wakes as f64
    } else {
        f64::INFINITY
    };
    let verdict = if wheel_wakes_per_person_day <= 8.0
        && speedup >= 4.0
        && missed_critical_events == 0
        && missed_disruptions == 0
    {
        M2Verdict::Pass
    } else {
        M2Verdict::Kill
    };

    M2Report {
        agents,
        days,
        heap_ms,
        wheel_ms,
        speedup,
        heap_wakes,
        wheel_wakes,
        heap_wakes_per_person_day,
        wheel_wakes_per_person_day,
        wake_reduction_ratio,
        missed_critical_events,
        missed_disruptions,
        verdict,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routine_template8_is_exact_8_bytes() {
        assert_eq!(core::mem::size_of::<RoutineTemplate8>(), 8);
        assert_eq!(core::mem::align_of::<RoutineTemplate8>(), 1);
    }

    #[test]
    fn routine_macro_transitions_yield_4_to_6_per_day_including_night_shift() {
        let day_worker = RoutineTemplate8::worker(7.0, 8.0, 9.0, 12.0, 18.0, 23.0, 0b001_1111);
        let mut t = 0.0;
        let mut count_workday = 0usize;
        while t < DAY_F64 {
            let nt = day_worker.next_macro_transition(t, false);
            assert!(nt > t, "transition must advance strictly");
            if nt < DAY_F64 {
                count_workday += 1;
            }
            t = nt;
        }
        assert_eq!(count_workday, 5); // wake, shift, lunch, evening, sleep

        // Saturday has no shift/lunch for Mon-Fri worker -> wake, evening, sleep.
        let sat_start = 5.0 * DAY_F64;
        let mut st = sat_start;
        let mut count_weekend = 0usize;
        while st < sat_start + DAY_F64 {
            let nt = day_worker.next_macro_transition(st, false);
            assert!(nt > st);
            if nt < sat_start + DAY_F64 {
                count_weekend += 1;
            }
            st = nt;
        }
        assert_eq!(count_weekend, 3); // wake, evening, sleep

        // Night worker Friday 22:00 shift carries lunch into Saturday 02:00.
        let night = RoutineTemplate8::night_worker(14.0, 22.0, 8.0, 2.0, 6.0, 7.5, 1 << 4);
        let fri_23 = 4.0 * DAY_F64 + 23.0 * HOUR_F64;
        let (next_t, kind) = night.next_macro_transition_kind(fri_23, false);
        assert_eq!(kind, MacroTransition::Lunch);
        assert!((next_t - (5.0 * DAY_F64 + 2.0 * HOUR_F64)).abs() < 1e-3);

        // Disrupted flag immediately returns now_s.
        assert_eq!(day_worker.next_macro_transition(1234.0, true), 1234.0);
        assert_eq!(
            day_worker.with_disrupted(true).next_macro_transition(1234.0, false),
            1234.0
        );
    }

    #[test]
    fn analytic_need_wake_matches_polling_and_never_fires_late() {
        let now_s = 10_000.0;
        let hunger = 0.22;
        let hunger_rate = 1.0 / (17.0 * HOUR_F64);
        let hunger_crit = 0.80;
        let tired = 0.55;
        let tired_rate = 1.0 / (18.0 * HOUR_F64);
        let tired_crit = 0.85;
        let lonely = 0.30;
        let lonely_rate = 0.9 / (55.0 * HOUR_F64);
        let lonely_crit = 0.85;

        let analytic = next_need_wake(
            now_s,
            hunger,
            hunger_rate,
            hunger_crit,
            tired,
            tired_rate,
            tired_crit,
            lonely,
            lonely_rate,
            lonely_crit,
        );

        // Step-by-step 1-second polling reference.
        let mut polled = f64::INFINITY;
        for s in 1..=200_000u64 {
            let dt = s as f64;
            if hunger + hunger_rate * dt >= hunger_crit
                || tired + tired_rate * dt >= tired_crit
                || lonely + lonely_rate * dt >= lonely_crit
            {
                polled = now_s + dt;
                break;
            }
        }
        assert!(analytic <= polled, "analytic {analytic} fired after polled {polled}");
        assert!(
            (polled - analytic) <= 1.0 + 1e-6,
            "analytic {analytic} diverged from polled {polled}"
        );

        // Already-crossed need wakes immediately; negative/zero rates return INFINITY.
        assert_eq!(need_crossing_time(500.0, 0.9, 0.0, 0.8), 500.0);
        assert!(need_crossing_time(500.0, 0.5, -0.01, 0.8).is_infinite());
        assert!(need_crossing_time(500.0, 0.5, 0.0, 0.8).is_infinite());

        // Combined wake picks earliest of macro, need, appointment.
        let routine = RoutineTemplate8::retiree(7.0, 12.0, 18.0, 22.0);
        assert_eq!(
            next_analytic_wake(0.0, routine, false, 1500.0, 900.0),
            900.0
        );
        assert_eq!(
            next_analytic_wake(0.0, routine, false, 1200.0, 9000.0),
            1200.0
        );
        assert_eq!(
            next_analytic_wake(0.0, routine, true, 1200.0, 9000.0),
            0.0
        );
    }

    #[test]
    fn disruption_interrupt_overrides_sleep_ahead_immediately() {
        let mut wheel = PhaseWheel::new(16);
        let mut out = Vec::new();
        // Put agent 3 to sleep for 8 hours.
        wheel.push_wake(3, 8.0 * HOUR_F64);
        // Advance 10 minutes and fire an immediate disruption.
        let interrupt_at = 600.0;
        wheel.advance_to(interrupt_at, &mut out);
        assert!(out.is_empty(), "sleeping agent must not wake early");

        wheel.disrupt(3, interrupt_at);
        assert!(wheel.is_disrupted(3));

        wheel.advance_to(interrupt_at + 1.0, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].agent_id, 3);
        assert_eq!(out[0].at_s, interrupt_at);
        assert!(wheel.take_disrupted(3));
        assert!(!wheel.is_disrupted(3));

        // Original 8-hour wake must be invalidated as stale.
        out.clear();
        wheel.advance_to(9.0 * HOUR_F64, &mut out);
        assert!(out.is_empty(), "stale sleep wake must be skipped");
    }

    #[test]
    fn wheel_wraparound_overflow_and_zero_alloc_steady_state() {
        let mut wheel = PhaseWheel::new(64);
        let mut out = Vec::with_capacity(64);

        // Schedule across midnight and multi-day overflow.
        wheel.push_wake(0, DAY_F64 + 60.0);
        wheel.push_wake(1, 3.0 * DAY_F64 + 400.0);
        wheel.push_wake(2, 120.0);
        assert_eq!(wheel.overflow_len(), 2);

        // Advance through day 0 -> only agent 2 fires.
        wheel.advance_to(DAY_F64 - 1.0, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].agent_id, 2);

        // Cross midnight -> agent 0 fires from promoted overflow.
        out.clear();
        wheel.advance_to(DAY_F64 + 120.0, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].agent_id, 0);
        assert_eq!(wheel.overflow_len(), 1);

        // Warm up steady-state churn across 4 full days and assert arena never grows.
        for i in 0..64u32 {
            wheel.push_wake(i, DAY_F64 + 200.0 + (i as f64) * 500.0);
        }
        let cap_after_warmup = wheel.node_capacity();
        for tick in wheel.current_tick()..wheel.current_tick() + 4 * 256 {
            let now_s = (tick as f64 + 0.5) * wheel.tick_s();
            out.clear();
            wheel.advance_to(now_s, &mut out);
            for ev in &out {
                wheel.push_wake(ev.agent_id, now_s + 4.0 * HOUR_F64);
            }
        }
        assert_eq!(
            wheel.node_capacity(),
            cap_after_warmup,
            "steady-state wheel churn must not grow arena capacity"
        );
    }

    #[test]
    fn advance_to_retains_future_wakes_in_same_bucket() {
        let mut wheel = PhaseWheel::new(8);
        let mut out = Vec::new();
        wheel.push_wake(0, 300.0);
        wheel.push_wake(1, DAY_F64 + 300.0);
        wheel.push_wake(2, 300.0);

        // Advance inside bucket 0 (default tick_s = 337.5s): future wakes stay pending.
        wheel.advance_to(1.0, &mut out);
        assert!(out.is_empty(), "expected 300s wakes to stay queued at t=1s, got {out:?}");

        // Disrupting agent 2 before 300s fires immediately and cancels its stale 300s wake.
        wheel.disrupt(2, 50.0);
        wheel.advance_to(50.0, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].agent_id, 2);
        assert_eq!(out[0].at_s, 50.0);

        out.clear();
        wheel.advance_to(299.9, &mut out);
        assert!(out.is_empty(), "expected agent 0 to wait until 300s, got {out:?}");

        wheel.advance_to(300.0, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].agent_id, 0);
        assert_eq!(out[0].at_s, 300.0);

        // Overflow promotion into target_tick must also retain wakes strictly later than target_s.
        out.clear();
        wheel.advance_to(DAY_F64 + 1.0, &mut out);
        assert!(out.is_empty(), "expected overflow wake at DAY+300s to stay queued at DAY+1s, got {out:?}");

        wheel.advance_to(DAY_F64 + 300.0, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].agent_id, 1);
        assert_eq!(out[0].at_s, DAY_F64 + 300.0);
    }

    #[test]
    fn bench_m2_smoke_invariants() {
        let rep = bench_m2(500, 3);
        assert_eq!(rep.missed_critical_events, 0);
        assert_eq!(rep.missed_disruptions, 0);
        assert!(rep.wheel_wakes_per_person_day <= 8.0);
        assert!(rep.wake_reduction_ratio >= 3.0);
    }
}
