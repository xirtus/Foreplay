// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Moonshot 1 — **Time-Crystal Quarters** (`10M` people in `< 0.5 s/day`).
//!
//! Unwatched quarters integrate conserved daily flows in `O(1)` (`i128` cash,
//! `u128` food — zero saturation loss) and split windows only at sorted rare
//! discrete events inside `(day, target_day]`, so `step_days(30)` matches
//! `30 × step_days(1)` exactly.

/// Rare discrete event replayed atop closed-form daily flows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RareEventKind {
    Birth,
    Death,
    MajorCrash,
    Shortage { units: u32 },
    MigrationIn { people: u32 },
    MigrationOut { people: u32 },
}

/// Scheduled discrete event inside a [`TimeCrystalQuarter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RareEvent {
    pub day: u32,
    pub kind: RareEventKind,
}

/// Pre-indexed, stably day-sorted rare-event stream for zero-allocation
/// window queries (`O(log N)` binary search, zero per-window heap traffic).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EventSchedule {
    events: Vec<RareEvent>,
}

impl EventSchedule {
    /// Builds a schedule by cloning and stably sorting `events` by day.
    #[must_use]
    pub fn from_events(events: &[RareEvent]) -> Self {
        Self::from_vec(events.to_vec())
    }

    /// Builds a schedule from an owned `Vec<RareEvent>`, stably sorted by day.
    #[must_use]
    pub fn from_vec(mut events: Vec<RareEvent>) -> Self {
        events.sort_by_key(|ev| ev.day);
        Self { events }
    }

    /// Number of scheduled events.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.events.len()
    }

    /// Returns `true` when the schedule contains no events.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }

    /// Returns the underlying stably day-sorted slice of events.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[RareEvent] {
        &self.events
    }

    /// Returns all events with `after_day < ev.day && ev.day <= through_day`
    /// in `O(log N)` time with zero heap allocations.
    ///
    /// Returns `&[]` when `after_day >= through_day`.
    #[inline]
    #[must_use]
    pub fn in_window(&self, after_day: u32, through_day: u32) -> &[RareEvent] {
        if after_day >= through_day {
            return &[];
        }
        let start = self.events.partition_point(|ev| ev.day <= after_day);
        let len = self.events[start..].partition_point(|ev| ev.day <= through_day);
        &self.events[start..start + len]
    }
}

/// Market adjustment window (in simulated days) used by [`TimeCrystalCity::fast_forward_elastic`].
pub const ELASTIC_EPOCH_DAYS: u32 = 7;

/// Compact `O(1)` quarter state (`80 B` exact on 64-bit, `align 16`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimeCrystalQuarter {
    pub town: u16,
    pub population: u32,
    pub day: u32,
    pub food_stock: u32,
    pub daily_food_produced: u32,
    pub daily_wages_cents: i64,
    pub daily_rent_cents: i64,
    pub households_cents: i64,
    pub merchants_cents: i64,
    pub incidents: u32,
    pub shortages: u32,
    initial_total_cents: i128,
}

const _: () = assert!(std::mem::size_of::<TimeCrystalQuarter>() == 80);

impl TimeCrystalQuarter {
    #[must_use]
    pub const fn new(
        town: u16,
        population: u32,
        food_stock: u32,
        daily_food_produced: u32,
        daily_wages_cents: i64,
        daily_rent_cents: i64,
        households_cents: i64,
        merchants_cents: i64,
    ) -> Self {
        Self {
            town,
            population,
            day: 0,
            food_stock,
            daily_food_produced,
            daily_wages_cents,
            daily_rent_cents,
            households_cents,
            merchants_cents,
            incidents: 0,
            shortages: 0,
            initial_total_cents: households_cents as i128 + merchants_cents as i128,
        }
    }

    /// Exact zero-sum conservation drift in `i128` (must always be `0`).
    #[must_use]
    pub const fn delta_cents(&self) -> i128 {
        (self.households_cents as i128 + self.merchants_cents as i128) - self.initial_total_cents
    }

    fn advance_segment(&mut self, days: u32) {
        self.advance_segment_with_rates(
            days,
            i128::from(self.daily_wages_cents),
            i128::from(self.daily_rent_cents),
        );
    }

    fn advance_segment_with_rates(
        &mut self,
        days: u32,
        effective_wages_cents: i128,
        effective_rent_cents: i128,
    ) {
        if days == 0 {
            return;
        }
        let d = i128::from(days);
        let net_to_households = effective_wages_cents
            .saturating_sub(effective_rent_cents)
            .saturating_mul(d);
        if net_to_households >= 0 {
            let max_send = i128::from(self.merchants_cents.max(0));
            let max_recv = i128::from(i64::MAX.saturating_sub(self.households_cents).max(0));
            let pay = net_to_households.min(max_send).min(max_recv) as i64;
            self.merchants_cents -= pay;
            self.households_cents += pay;
        } else {
            let owed = net_to_households.saturating_neg();
            let max_send = i128::from(self.households_cents.max(0));
            let max_recv = i128::from(i64::MAX.saturating_sub(self.merchants_cents).max(0));
            let pay = owed.min(max_send).min(max_recv) as i64;
            self.households_cents -= pay;
            self.merchants_cents += pay;
        }

        // Exact `u128` food balance — never loses deficits to `u32` saturation.
        let daily_eaten = u128::from(self.population / 5);
        let daily_produced = u128::from(self.daily_food_produced);
        let produced = daily_produced * u128::from(days);
        let eaten = daily_eaten * u128::from(days);
        let avail = u128::from(self.food_stock) + produced;
        if avail >= eaten {
            self.food_stock = (avail - eaten).min(u128::from(u32::MAX)) as u32;
        } else {
            let net_deficit = daily_eaten - daily_produced;
            let non_starving_days = u128::from(self.food_stock) / net_deficit;
            let deficit_days = u128::from(days).saturating_sub(non_starving_days);
            let add_shortages = deficit_days.min(u128::from(u32::MAX)) as u32;
            self.food_stock = 0;
            self.shortages = self.shortages.saturating_add(add_shortages);
        }
        self.day = self.day.saturating_add(days);
    }

    fn apply_event(&mut self, kind: RareEventKind) {
        match kind {
            RareEventKind::Birth => self.population = self.population.saturating_add(1),
            RareEventKind::Death => self.population = self.population.saturating_sub(1),
            RareEventKind::MajorCrash => self.incidents = self.incidents.saturating_add(1),
            RareEventKind::Shortage { units } => {
                self.food_stock = self.food_stock.saturating_sub(units);
                self.shortages = self.shortages.saturating_add(1);
            }
            RareEventKind::MigrationIn { people } => {
                self.population = self.population.saturating_add(people);
            }
            RareEventKind::MigrationOut { people } => {
                self.population = self.population.saturating_sub(people);
            }
        }
    }

    /// Integrates `days` in `O(1)` when no rare events fall inside the window,
    /// or splits exactly at sorted event days so `fast_forward(N) == N × fast_forward(1)`.
    pub fn fast_forward(&mut self, days: u32, events: &[RareEvent]) {
        let target_day = self.day.saturating_add(days);
        if target_day == self.day {
            return;
        }
        // Fast path: zero events inside `(self.day, target_day]`.
        let mut active: Option<Vec<RareEvent>> = None;
        for &ev in events {
            if ev.day > self.day && ev.day <= target_day {
                active.get_or_insert_with(Vec::new).push(ev);
            }
        }
        let Some(mut in_window) = active else {
            self.advance_segment(target_day - self.day);
            return;
        };
        in_window.sort_by_key(|e| e.day);
        for ev in in_window {
            let step = ev.day.saturating_sub(self.day);
            self.advance_segment(step);
            self.apply_event(ev.kind);
        }
        let tail = target_day.saturating_sub(self.day);
        self.advance_segment(tail);
    }

    #[inline]
    fn fast_forward_sorted_slice(&mut self, target_day: u32, in_window: &[RareEvent]) {
        if in_window.is_empty() {
            self.advance_segment(target_day - self.day);
            return;
        }
        for ev in in_window {
            let step = ev.day.saturating_sub(self.day);
            self.advance_segment(step);
            self.apply_event(ev.kind);
        }
        let tail = target_day.saturating_sub(self.day);
        self.advance_segment(tail);
    }

    /// Zero-allocation variant of [`Self::fast_forward`] over a pre-indexed
    /// [`EventSchedule`] (`O(log N + K)` where `K` is events in `(day, target_day]`).
    ///
    /// Matches `fast_forward(days, raw_unsorted_events)` bit-for-bit across all
    /// edge cases (including duplicate same-day events and day saturation).
    #[inline]
    pub fn fast_forward_scheduled(&mut self, days: u32, schedule: &EventSchedule) {
        let target_day = self.day.saturating_add(days);
        if target_day == self.day {
            return;
        }
        let in_window = schedule.in_window(self.day, target_day);
        self.fast_forward_sorted_slice(target_day, in_window);
    }

    /// Steps `days` in [`ELASTIC_EPOCH_DAYS`]-day market adjustment windows where
    /// food scarcity dampens effective rent drain (raising merchant cash pressure)
    /// and food surplus boosts effective household wages, strictly conserving total
    /// cash (`delta_cents() == 0`).
    pub fn fast_forward_elastic(
        &mut self,
        days: u32,
        scarcity_rent_relief_bps: u16,
        surplus_wage_bonus_bps: u16,
    ) {
        let target_day = self.day.saturating_add(days);
        let mut remaining = target_day - self.day;
        if remaining == 0 {
            return;
        }
        let max_relief_bps = i128::from(scarcity_rent_relief_bps.min(10_000));
        let max_bonus_bps = i128::from(surplus_wage_bonus_bps.min(10_000));
        if max_relief_bps == 0 && max_bonus_bps == 0 {
            self.advance_segment(remaining);
            return;
        }

        let daily_eaten = u128::from(self.population / 5);
        let daily_produced = u128::from(self.daily_food_produced);
        let weekly_need = daily_eaten * u128::from(ELASTIC_EPOCH_DAYS);
        let base_wages = i128::from(self.daily_wages_cents);
        let base_rent = i128::from(self.daily_rent_cents);
        let nonneg_wages = i128::from(self.daily_wages_cents.max(0));
        let nonneg_rent = i128::from(self.daily_rent_cents.max(0));

        while remaining > 0 {
            // Steady-state full scarcity: `food_stock` remains 0 for all remaining epochs.
            if daily_eaten > 0 && self.food_stock == 0 && daily_produced <= daily_eaten {
                let rent_relief = (nonneg_rent * max_relief_bps) / 10_000;
                self.advance_segment_with_rates(remaining, base_wages, base_rent - rent_relief);
                return;
            }
            // Steady-state full surplus: reserve cushion stays >= 2x weekly need for all remaining epochs.
            if daily_produced > daily_eaten && u128::from(self.food_stock) >= weekly_need * 2 {
                let wage_bonus = (nonneg_wages * max_bonus_bps) / 10_000;
                self.advance_segment_with_rates(remaining, base_wages + wage_bonus, base_rent);
                return;
            }

            let step = remaining.min(ELASTIC_EPOCH_DAYS);
            let step_u128 = u128::from(step);
            let projected_stock = (u128::from(self.food_stock) + daily_produced * step_u128)
                .saturating_sub(daily_eaten * step_u128);

            let mut effective_wages = base_wages;
            let mut effective_rent = base_rent;

            if daily_eaten > 0 && projected_stock < weekly_need {
                let severity_bps =
                    (((weekly_need - projected_stock) * 10_000) / weekly_need).min(10_000) as i128;
                let eff_relief_bps = (max_relief_bps * severity_bps) / 10_000;
                let rent_relief = (nonneg_rent * eff_relief_bps) / 10_000;
                effective_rent -= rent_relief;
            } else if daily_produced > daily_eaten && projected_stock > weekly_need {
                let surplus_strength_bps = if weekly_need == 0 {
                    10_000_i128
                } else {
                    (((projected_stock - weekly_need) * 10_000) / weekly_need).min(10_000) as i128
                };
                let eff_bonus_bps = (max_bonus_bps * surplus_strength_bps) / 10_000;
                let wage_bonus = (nonneg_wages * eff_bonus_bps) / 10_000;
                effective_wages += wage_bonus;
            }

            self.advance_segment_with_rates(step, effective_wages, effective_rent);
            remaining -= step;
        }
    }
}

/// Collection of `TimeCrystalQuarter`s representing a metropolis of millions.
#[derive(Clone, Debug, Default)]
pub struct TimeCrystalCity {
    pub quarters: Vec<TimeCrystalQuarter>,
}

impl TimeCrystalCity {
    #[must_use]
    pub fn metropolis(quarter_count: usize, pop_per_quarter: u32) -> Self {
        let quarters = (0..quarter_count)
            .map(|i| {
                let prod = (pop_per_quarter / 5).saturating_add(20);
                TimeCrystalQuarter::new(
                    (i % u16::MAX as usize) as u16,
                    pop_per_quarter,
                    pop_per_quarter.saturating_mul(2),
                    prod,
                    i64::from(pop_per_quarter).saturating_mul(120),
                    i64::from(pop_per_quarter).saturating_mul(95),
                    i64::from(pop_per_quarter).saturating_mul(5_000),
                    i64::from(pop_per_quarter).saturating_mul(25_000),
                )
            })
            .collect();
        Self { quarters }
    }

    #[must_use]
    pub fn total_population(&self) -> u64 {
        self.quarters.iter().map(|q| u64::from(q.population)).sum()
    }

    #[must_use]
    pub fn total_delta_cents(&self) -> i128 {
        self.quarters.iter().map(TimeCrystalQuarter::delta_cents).sum()
    }

    /// Fast-forwards the entire metropolis by `days` with sparse `events`.
    pub fn step_days(&mut self, days: u32, events: &[RareEvent]) {
        for q in &mut self.quarters {
            q.fast_forward(days, events);
        }
    }

    /// Fast-forwards the entire metropolis by `days` over a pre-indexed
    /// [`EventSchedule`] with zero heap allocations and zero sorting.
    ///
    /// When every quarter starts on the same day, the window slice is resolved
    /// once via binary search and shared across all quarters.
    pub fn step_days_scheduled(&mut self, days: u32, schedule: &EventSchedule) {
        if days == 0 {
            return;
        }
        let Some(first) = self.quarters.first() else {
            return;
        };
        let common_day = first.day;
        if self.quarters.iter().all(|q| q.day == common_day) {
            let target_day = common_day.saturating_add(days);
            if target_day == common_day {
                return;
            }
            let in_window = schedule.in_window(common_day, target_day);
            for q in &mut self.quarters {
                q.fast_forward_sorted_slice(target_day, in_window);
            }
        } else {
            for q in &mut self.quarters {
                q.fast_forward_scheduled(days, schedule);
            }
        }
    }

    /// Steps the entire metropolis in [`ELASTIC_EPOCH_DAYS`]-day elastic market
    /// adjustment windows where food shortages dampen effective rent drain
    /// (raising merchant cash pressure) and food surpluses boost household wages,
    /// strictly conserving total cash (`total_delta_cents() == 0`).
    pub fn fast_forward_elastic(
        &mut self,
        days: u32,
        scarcity_rent_relief_bps: u16,
        surplus_wage_bonus_bps: u16,
    ) {
        if days == 0 {
            return;
        }
        for q in &mut self.quarters {
            q.fast_forward_elastic(days, scarcity_rent_relief_bps, surplus_wage_bonus_bps);
        }
    }
}
